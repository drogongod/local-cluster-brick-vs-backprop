"""Model-agnostic chunk module: reuses this project's own proven chunked block architecture
(correct RMSNorm placement from the start, config-driven dimensions), adds a minimal standard
LoRA wrapper on q/k/v/gate/up (rank 80 by default) since this is a bespoke nn.Module stack, not
a HF PreTrainedModel, so peft's get_peft_model can't wrap it directly -- this is the standard
LoRA math, nothing novel: out = base(x) + (alpha/r) * B(A(x)).
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import safe_open

from model_config import ModelDims, ChunkSpec, WeightKeyTemplate


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        position = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(position, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q, k, cos, sin):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class LoRALinear(nn.Module):
    """Wraps a frozen base nn.Linear with a standard low-rank LoRA path. Base weight never gets
    a gradient (requires_grad_(False) applied by the caller after weight loading); only A/B are
    trainable."""
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)  # B=0 at init -> LoRA path starts as a true no-op

    def forward(self, x):
        base_out = self.base(x)
        # Explicit dtype bridge: base may be a lower-precision frozen weight (e.g. bf16), LoRA
        # A/B stay fp32 for stable small gradients. Upcast into the LoRA path, downcast the
        # result back to the base's dtype before adding -- same boundary-casting pattern PEFT's
        # own quantized-base LoRA layers use, not novel.
        lora_out = self.lora_B(self.lora_A(self.dropout(x).float()))
        return base_out + self.scale * lora_out.to(base_out.dtype)

    def lora_parameters(self):
        return [self.lora_A.weight, self.lora_B.weight]


class ChunkAttention(nn.Module):
    def __init__(self, dims: ModelDims, lora_r: int, lora_alpha: float, lora_dropout: float):
        super().__init__()
        H, nh, nkv = dims.hidden_size, dims.num_attention_heads, dims.num_key_value_heads
        self.nh, self.nkv, self.head_dim = nh, nkv, H // nh
        self.q_proj = LoRALinear(nn.Linear(H, nh * self.head_dim, bias=True), lora_r, lora_alpha, lora_dropout)
        self.k_proj = LoRALinear(nn.Linear(H, nkv * self.head_dim, bias=True), lora_r, lora_alpha, lora_dropout)
        self.v_proj = LoRALinear(nn.Linear(H, nkv * self.head_dim, bias=True), lora_r, lora_alpha, lora_dropout)
        self.o_proj = nn.Linear(H, H, bias=False)  # not LoRA-adapted, matches the validated freeze-o_proj/down_proj split

    def forward(self, x, mask, cos, sin):
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.nh, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.nkv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.nkv, self.head_dim).transpose(1, 2)
        q, k = apply_rotary(q, k, cos.to(q.dtype), sin.to(k.dtype))
        if self.nkv < self.nh:
            rep = self.nh // self.nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn + mask.to(attn.dtype)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)

    def lora_parameters(self):
        return self.q_proj.lora_parameters() + self.k_proj.lora_parameters() + self.v_proj.lora_parameters()


class ChunkMLP(nn.Module):
    def __init__(self, dims: ModelDims, lora_r: int, lora_alpha: float, lora_dropout: float):
        super().__init__()
        H, I = dims.hidden_size, dims.intermediate_size
        self.gate_proj = LoRALinear(nn.Linear(H, I, bias=False), lora_r, lora_alpha, lora_dropout)
        self.up_proj = LoRALinear(nn.Linear(H, I, bias=False), lora_r, lora_alpha, lora_dropout)
        self.down_proj = nn.Linear(I, H, bias=False)  # not LoRA-adapted, matches the validated freeze-o_proj/down_proj split

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def lora_parameters(self):
        return self.gate_proj.lora_parameters() + self.up_proj.lora_parameters()


class ChunkBlock(nn.Module):
    """One transformer layer. RMSNorm placement matches the real model from the start -- not
    added after the fact."""
    def __init__(self, dims: ModelDims, lora_r: int, lora_alpha: float, lora_dropout: float):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(dims.hidden_size, eps=dims.rms_norm_eps)
        self.self_attn = ChunkAttention(dims, lora_r, lora_alpha, lora_dropout)
        self.post_attention_layernorm = nn.RMSNorm(dims.hidden_size, eps=dims.rms_norm_eps)
        self.mlp = ChunkMLP(dims, lora_r, lora_alpha, lora_dropout)

    def forward(self, x, mask, cos, sin):
        # RMSNorm's variance step squares its input -- numerically risky done directly in bf16,
        # and PyTorch's native nn.RMSNorm does not auto-upcast internally (unlike HF's own
        # Llama/Qwen RMSNorm, which explicitly computes in fp32 and casts back). Doing that
        # explicitly here, deliberately, before any blowup forces the fix -- see DESIGN.md's
        # "normalize from the start" requirement.
        residual = x
        x = self.input_layernorm(x.float()).to(x.dtype)
        x = self.self_attn(x, mask, cos, sin)
        x = residual + x
        residual = x
        x = self.post_attention_layernorm(x.float()).to(x.dtype)
        x = self.mlp(x)
        return residual + x

    def lora_parameters(self):
        return self.self_attn.lora_parameters() + self.mlp.lora_parameters()


class Chunk(nn.Module):
    """One chunk = a contiguous span of layers, optionally with embed_tokens (if first) or
    final norm + lm_head (if last). Model-agnostic: dims come from a ModelDims read from the
    model's own config.json, not hardcoded."""
    def __init__(self, dims: ModelDims, spec: ChunkSpec, lora_r: int = 80, lora_alpha: float = 160.0,
                 lora_dropout: float = 0.05):
        super().__init__()
        self.dims = dims
        self.spec = spec
        n_layers = spec.end_layer - spec.start_layer + 1
        if spec.is_first:
            self.embed_tokens = nn.Embedding(dims.vocab_size, dims.hidden_size)
        self.layers = nn.ModuleList([ChunkBlock(dims, lora_r, lora_alpha, lora_dropout) for _ in range(n_layers)])
        if spec.is_last:
            self.norm = nn.RMSNorm(dims.hidden_size, eps=dims.rms_norm_eps)
            self.lm_head = nn.Linear(dims.hidden_size, dims.vocab_size, bias=False)
        self.rotary_emb = RotaryEmbedding(dims.hidden_size // dims.num_attention_heads,
                                           dims.max_position_embeddings, dims.rope_theta)

    def forward(self, x, mask, cos, sin, return_logits: bool = False):
        for layer in self.layers:
            x = layer(x, mask, cos, sin)
        if self.spec.is_last and return_logits:
            x = self.lm_head(self.norm(x.float()).to(x.dtype))
        return x

    def lora_parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.lora_parameters())
        return params


def load_chunk_weights(chunk: Chunk, weights_path, key_template: WeightKeyTemplate, dtype=torch.bfloat16):
    """Loads real weights for this chunk's layer span (+ embed/norm/lm_head if first/last) from a
    safetensors file, freezes the base weights, and casts to dtype. LoRA A/B stay fp32-trainable
    (standard practice; frozen base can be lower precision)."""
    with safe_open(str(weights_path), framework="pt") as f:
        def get(key):
            return f.get_tensor(key)

        if chunk.spec.is_first:
            chunk.embed_tokens.weight.data.copy_(get(key_template.embed_tokens).to(torch.float32))

        for i, layer in enumerate(chunk.layers):
            actual_layer = chunk.spec.start_layer + i
            keys = key_template.layer_keys(actual_layer)
            layer.input_layernorm.weight.data.copy_(get(keys["input_layernorm.weight"]).to(torch.float32))
            layer.post_attention_layernorm.weight.data.copy_(get(keys["post_attention_layernorm.weight"]).to(torch.float32))
            layer.self_attn.q_proj.base.weight.data.copy_(get(keys["self_attn.q_proj.weight"]).to(torch.float32))
            layer.self_attn.q_proj.base.bias.data.copy_(get(keys["self_attn.q_proj.bias"]).to(torch.float32))
            layer.self_attn.k_proj.base.weight.data.copy_(get(keys["self_attn.k_proj.weight"]).to(torch.float32))
            layer.self_attn.k_proj.base.bias.data.copy_(get(keys["self_attn.k_proj.bias"]).to(torch.float32))
            layer.self_attn.v_proj.base.weight.data.copy_(get(keys["self_attn.v_proj.weight"]).to(torch.float32))
            layer.self_attn.v_proj.base.bias.data.copy_(get(keys["self_attn.v_proj.bias"]).to(torch.float32))
            layer.self_attn.o_proj.weight.data.copy_(get(keys["self_attn.o_proj.weight"]).to(torch.float32))
            layer.mlp.gate_proj.base.weight.data.copy_(get(keys["mlp.gate_proj.weight"]).to(torch.float32))
            layer.mlp.up_proj.base.weight.data.copy_(get(keys["mlp.up_proj.weight"]).to(torch.float32))
            layer.mlp.down_proj.weight.data.copy_(get(keys["mlp.down_proj.weight"]).to(torch.float32))

        if chunk.spec.is_last:
            chunk.norm.weight.data.copy_(get(key_template.final_norm).to(torch.float32))
            chunk.lm_head.weight.data.copy_(get(key_template.lm_head).to(torch.float32))

    # Freeze every base weight; only LoRA A/B (already separate nn.Linear modules, untouched
    # above) stay trainable.
    for name, param in chunk.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            param.requires_grad_(False)

    # Frozen base -> dtype (bf16 by default): a 2-chunk split means ~3.8B params/chunk, which
    # at fp32 (4 bytes/param) alone is ~15.2GB -- essentially this GPU's entire budget for one
    # chunk's weights, before any activations/gradients. sovereign_train_v7.py's "FP32
    # mandatory" rule was established for ITS 4-way split (~7.6GB/chunk fp32, which fits); it
    # does not transfer unchanged to a coarser 2-way split. LoRA A/B stay fp32 regardless (the
    # part that actually needs gradient precision), with the dtype bridge handled explicitly in
    # LoRALinear.forward -- this is not a silent fp16-overflow risk, just the frozen, never-
    # updated base stored smaller.
    for name, module in chunk.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding, nn.RMSNorm)) and not any(
            p.requires_grad for p in module.parameters(recurse=False)
        ):
            module.to(dtype)
    return chunk


def build_causal_mask(seq_len: int, device, dtype):
    min_value = torch.finfo(dtype).min
    return torch.triu(torch.full((seq_len, seq_len), min_value, device=device, dtype=dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
