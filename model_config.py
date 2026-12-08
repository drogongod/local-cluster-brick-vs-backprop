"""Model-agnostic config reader: reads a HF-style config.json and computes chunk boundaries.
Works on any model using the standard model.layers.{i}.* naming convention (Llama, Qwen, Mistral,
and most current open causal-LM architectures) -- not hardcoded to this project's specific Qwen2
checkpoint. The key template is overridable for architectures that differ.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelDims:
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    rms_norm_eps: float
    vocab_size: int
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool


def _read_rope_theta(cfg: dict) -> float:
    """rope_theta moved from a flat top-level key (older HF configs) to a nested
    rope_parameters.rope_theta dict (newer configs, confirmed present in this project's actual
    checkpoint). Checking only the old location silently produced a WRONG default (10000.0 vs
    the real 1000000.0) rather than erroring -- caught by cross-checking read_model_dims'
    output against the real config.json directly before any GPU test. Fail loudly if truly
    absent from both, rather than silently guessing a value that would corrupt RoPE encoding."""
    if "rope_theta" in cfg:
        return cfg["rope_theta"]
    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return rope_params["rope_theta"]
    raise KeyError(
        "rope_theta not found as a flat key or under rope_parameters.rope_theta -- "
        "this config uses an unrecognized schema; add its real location here rather than "
        "falling back to a guessed default."
    )


def read_model_dims(config_json_path) -> ModelDims:
    with open(config_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return ModelDims(
        num_hidden_layers=cfg["num_hidden_layers"],
        hidden_size=cfg["hidden_size"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
        intermediate_size=cfg["intermediate_size"],
        rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
        vocab_size=cfg["vocab_size"],
        rope_theta=_read_rope_theta(cfg),
        max_position_embeddings=cfg.get("max_position_embeddings", 4096),
        tie_word_embeddings=cfg.get("tie_word_embeddings", False),
    )


@dataclass
class ChunkSpec:
    index: int
    start_layer: int
    end_layer: int  # inclusive
    is_first: bool
    is_last: bool


def compute_chunk_specs(num_hidden_layers: int, layers_per_chunk: int) -> list[ChunkSpec]:
    """Split [0, num_hidden_layers) into consecutive chunks of layers_per_chunk layers each
    (last chunk may be smaller). Not hardcoded to any specific layer count."""
    n_chunks = math.ceil(num_hidden_layers / layers_per_chunk)
    specs = []
    for c in range(n_chunks):
        start = c * layers_per_chunk
        end = min(start + layers_per_chunk, num_hidden_layers) - 1
        specs.append(ChunkSpec(index=c, start_layer=start, end_layer=end,
                                is_first=(c == 0), is_last=(c == n_chunks - 1)))
    return specs


@dataclass
class WeightKeyTemplate:
    """Overridable per architecture; defaults to the Llama/Qwen/Mistral convention."""
    embed_tokens: str = "model.embed_tokens.weight"
    layer_prefix: str = "model.layers.{layer}"
    final_norm: str = "model.norm.weight"
    lm_head: str = "lm_head.weight"

    def layer_keys(self, layer: int) -> dict:
        p = self.layer_prefix.format(layer=layer)
        return {
            "input_layernorm.weight": f"{p}.input_layernorm.weight",
            "self_attn.q_proj.weight": f"{p}.self_attn.q_proj.weight",
            "self_attn.q_proj.bias": f"{p}.self_attn.q_proj.bias",
            "self_attn.k_proj.weight": f"{p}.self_attn.k_proj.weight",
            "self_attn.k_proj.bias": f"{p}.self_attn.k_proj.bias",
            "self_attn.v_proj.weight": f"{p}.self_attn.v_proj.weight",
            "self_attn.v_proj.bias": f"{p}.self_attn.v_proj.bias",
            "self_attn.o_proj.weight": f"{p}.self_attn.o_proj.weight",
            "post_attention_layernorm.weight": f"{p}.post_attention_layernorm.weight",
            "mlp.gate_proj.weight": f"{p}.mlp.gate_proj.weight",
            "mlp.up_proj.weight": f"{p}.mlp.up_proj.weight",
            "mlp.down_proj.weight": f"{p}.mlp.down_proj.weight",
        }
