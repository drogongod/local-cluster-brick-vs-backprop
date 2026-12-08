"""2-chunk (A/B) trainer -- the simplest real test of chunked streaming + a genuinely working
backward pass, with ZERO probe-weakness risk: the whole model is split into exactly two chunks,
A and B. B always contains the real final layer, norm, and lm_head, so its loss is always the
true, correct full-model loss -- no local-probe substitute needed here at all.

Mechanism (generalizes this project's own sovereign_train chunk-recompute-for-backward
technique to a bounded 2-chunk boundary instead of walking the full depth):
  1. Forward A with no_grad, cache its output (the input B will receive), move A off the GPU.
  2. Forward B on a FRESH requires_grad_(True) leaf built from that cached output, compute the
     REAL final cross-entropy loss (B reaches lm_head), backward() -- this updates B's LoRA
     params AND populates the leaf's .grad (the upstream gradient for A). Move B off the GPU.
  3. Re-run A's forward WITH GRAD enabled (not no_grad this time), call
     .backward(upstream_grad) using the gradient captured in step 2 as the external gradient at
     A's output boundary. Updates A's LoRA params. Nothing further upstream of A exists, so this
     is where it stops -- the whole point of chunked/windowed backprop.

Verified before trusting any GPU result: see verify_gradient_equivalence.py in this same
directory -- compares this chunked procedure's loss and every LoRA gradient against a plain,
non-chunked, single-pass reference on identical weights. Exact match (0.000e+00 difference).

Point MODEL_DIR at any local checkpoint directory containing a HuggingFace-format config.json +
.safetensors weights for a model using the common `model.layers.{i}.*` naming convention.
Point DATA_FILES at your own JSONL file(s), each line a JSON object with "instruction" and
"response" string fields.
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_config import read_model_dims, compute_chunk_specs, WeightKeyTemplate
from chunk_model import Chunk, load_chunk_weights, build_causal_mask

MODEL_DIR = Path(r"PATH/TO/YOUR/MODEL/CHECKPOINT")  # needs config.json + model.safetensors
CONFIG_JSON = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "model.safetensors"

DATA_FILES = [
    Path(r"PATH/TO/YOUR/TRAINING_DATA.jsonl"),  # one or more files, each line: {"instruction":..., "response":...}
]
SYSTEM_PROMPT = "You are a helpful assistant."
SEED = 0
LR = 1e-4
GRAD_CLIP = 1.0
LORA_R = 80
LORA_ALPHA = 160.0
LORA_DROPOUT = 0.0  # MUST be 0 -- the chunk-recompute-for-backward technique requires chunk A's
# second (regrad) forward pass to be numerically IDENTICAL to its first (cached) pass. Dropout
# is stochastic between calls, which would silently make the upstream gradient correspond to a
# different path than the one that actually produced the cached activation fed into chunk B.
N_SANITY_STEPS = 60


def load_rows():
    rows = []
    for path in DATA_FILES:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    user = d.get("instruction")
                    target = d.get("response")
                    if not (isinstance(user, str) and user.strip() and isinstance(target, str) and target.strip()):
                        raise ValueError()
                except Exception:
                    continue
                rows.append({"system": SYSTEM_PROMPT, "user": user, "target": target})
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return rows


def encode_row(tok, row):
    """Standard chat-template encoding with a teacher-forced target: prompt tokens masked to
    -100 in labels, completion tokens (plus EOS) kept as real targets."""
    messages = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["user"]},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tok(row["target"], add_special_tokens=False)["input_ids"]
    eos_id = tok.eos_token_id
    completion = target_ids + ([eos_id] if eos_id is not None else [])
    input_ids = prefix_ids + completion
    labels = [-100] * len(prefix_ids) + completion
    return {"input_ids": input_ids, "labels": labels}


def build_two_chunk_model(dims, dtype=torch.bfloat16):
    """Split the whole model into exactly 2 chunks at the midpoint layer. Model-agnostic: the
    midpoint is computed from dims.num_hidden_layers, not hardcoded to any specific depth.
    Built on CPU -- moved to GPU one at a time by the caller, since both chunks' frozen weights
    together would not fit on most consumer GPUs simultaneously even in bf16."""
    layers_per_chunk = -(-dims.num_hidden_layers // 2)  # ceil division -> 2 chunks total
    specs = compute_chunk_specs(dims.num_hidden_layers, layers_per_chunk)
    assert len(specs) == 2, f"expected exactly 2 chunks, got {len(specs)} (layers_per_chunk={layers_per_chunk})"
    key_template = WeightKeyTemplate()

    chunk_a = Chunk(dims, specs[0], lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT)
    load_chunk_weights(chunk_a, WEIGHTS_PATH, key_template, dtype=dtype)

    chunk_b = Chunk(dims, specs[1], lora_r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT)
    load_chunk_weights(chunk_b, WEIGHTS_PATH, key_template, dtype=dtype)

    print(f"Chunk A: layers {specs[0].start_layer}-{specs[0].end_layer} (is_first={specs[0].is_first})", flush=True)
    print(f"Chunk B: layers {specs[1].start_layer}-{specs[1].end_layer} (is_last={specs[1].is_last})", flush=True)
    return chunk_a, chunk_b


def offload_to_cpu(chunk):
    chunk.to("cpu")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def train_step(chunk_a, chunk_b, opt_a, opt_b, tok, row, device, dtype):
    """One real forward+backward step across the A/B split. Returns the real scalar loss.

    Explicit CPU<->GPU offload between every chunk use (never both chunks GPU-resident at
    once) -- matching this project's sovereign_train's real, proven memory discipline.
    """
    encoding = encode_row(tok, row)
    input_ids = torch.tensor([encoding["input_ids"]], device=device)
    labels = torch.tensor([encoding["labels"]], device=device)
    seq_len = input_ids.shape[1]
    mask = build_causal_mask(seq_len, device, dtype)

    chunk_a.to(device)
    cos, sin = chunk_a.rotary_emb(seq_len, device)
    with torch.no_grad():
        embed_a = chunk_a.embed_tokens(input_ids)
        hidden_a_out = chunk_a(embed_a, mask, cos, sin)
    hidden_a_out = hidden_a_out.detach().clone()
    offload_to_cpu(chunk_a)

    chunk_b.to(device)
    h_in_b = hidden_a_out.requires_grad_(True)
    logits = chunk_b(h_in_b, mask, cos, sin, return_logits=True)
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    loss = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100
    )
    if not torch.isfinite(loss):
        offload_to_cpu(chunk_b)
        return float("nan")

    opt_b.zero_grad(set_to_none=True)
    loss.backward()
    b_params = chunk_b.lora_parameters()
    torch.nn.utils.clip_grad_norm_(b_params, GRAD_CLIP)
    opt_b.step()

    upstream_grad = h_in_b.grad.detach().clone()
    offload_to_cpu(chunk_b)
    if not torch.isfinite(upstream_grad).all():
        return float("nan")

    chunk_a.to(device)
    opt_a.zero_grad(set_to_none=True)
    embed_a_regrad = chunk_a.embed_tokens(input_ids)
    hidden_a_regrad = chunk_a(embed_a_regrad, mask, cos, sin)
    hidden_a_regrad.backward(upstream_grad)
    a_params = chunk_a.lora_parameters()
    torch.nn.utils.clip_grad_norm_(a_params, GRAD_CLIP)
    opt_a.step()
    offload_to_cpu(chunk_a)

    return loss.item()


def main():
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16  # frozen base only; LoRA A/B stay fp32
    dims = read_model_dims(CONFIG_JSON)
    print(f"Model dims: {dims.num_hidden_layers} layers, hidden={dims.hidden_size}, "
          f"heads={dims.num_attention_heads}/{dims.num_key_value_heads}kv", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    chunk_a, chunk_b = build_two_chunk_model(dims, dtype)
    opt_a = torch.optim.AdamW(chunk_a.lora_parameters(), lr=LR, weight_decay=0)
    opt_b = torch.optim.AdamW(chunk_b.lora_parameters(), lr=LR, weight_decay=0)

    rows = load_rows()
    print(f"Loaded {len(rows)} rows, running {N_SANITY_STEPS} sanity steps.", flush=True)

    losses = []
    t0 = time.time()
    for i, row in enumerate(rows[:N_SANITY_STEPS]):
        loss = train_step(chunk_a, chunk_b, opt_a, opt_b, tok, row, device, dtype)
        losses.append(loss)
        print(f"[{(time.time()-t0)/60:.1f} min] step={i+1} loss={loss:.4f}", flush=True)

    print(f"\nFirst 5 losses: {losses[:5]}")
    print(f"Last 5 losses: {losses[-5:]}")


if __name__ == "__main__":
    main()
