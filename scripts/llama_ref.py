#!/usr/bin/env python3
"""PyTorch reference for the toy Llama: Hugging Face LlamaForCausalLM with the toy config.

The shapes come from the "toy" entry of planning/llm_configs.json (d_model 320, 2 layers,
5 heads x 64, FFN 960, vocab 3,200, tied embeddings). Weights are Hugging Face's own random
init under a fixed seed, in float32, with eager attention so the softmax is the plain
torch.softmax (which subtracts the row max). Nothing here is quantized: this is the float
reference the int8 golden model and the simulator are checked against.

    from llama_ref import load_toy_config, build_model, prefill, decode
    cfg = load_toy_config()
    model = build_model(cfg, seed=0)
    logits = prefill(model, tokens)                  # [T, vocab]
    logits_kv, cache = decode(model, tokens, prompt_len=1)   # same, one token at a time

Needs torch and transformers (requirements-ref.txt); the simulator itself does not.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "planning" / "llm_configs.json"


def load_toy_config(name: str = "toy", path: Path = CONFIGS, max_positions: int | None = None,
                    init_std: float = 0.02) -> LlamaConfig:
    entry = json.loads(Path(path).read_text())[name]
    if max_positions is None:
        lengths = entry.get("decode_contexts", []) + entry.get("prefill_lengths", [])
        max_positions = max(lengths + [2048])
    return LlamaConfig(
        vocab_size=entry["vocab"],
        hidden_size=entry["d_model"],
        intermediate_size=entry["ffn"],
        num_hidden_layers=entry["layers"],
        num_attention_heads=entry["q_heads"],
        num_key_value_heads=entry["kv_heads"],
        head_dim=entry["head_dim"],
        tie_word_embeddings=entry.get("tied_embeddings", True),
        max_position_embeddings=max_positions,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        initializer_range=init_std,
        attn_implementation="eager",
        torch_dtype="float32",
    )


def build_model(cfg: LlamaConfig, seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg).to(torch.float32).eval()
    model.config._attn_implementation = "eager"
    return model


def random_tokens(vocab: int, n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, vocab, size=n, dtype=np.int64)


@torch.no_grad()
def prefill(model: LlamaForCausalLM, tokens) -> np.ndarray:
    ids = torch.as_tensor(np.asarray(tokens), dtype=torch.long)[None]
    return model(input_ids=ids, use_cache=False).logits[0].float().numpy()


@torch.no_grad()
def decode(model: LlamaForCausalLM, tokens, prompt_len: int = 1):
    ids = torch.as_tensor(np.asarray(tokens), dtype=torch.long)[None]
    T = ids.shape[1]
    prompt_len = max(1, min(prompt_len, T))
    try:
        cache = DynamicCache(config=model.config)
    except TypeError:   # transformers < 5 takes no config
        cache = DynamicCache()
    # transformers >= 5.x names the argument `cache`; older releases call it `past_key_values`
    key = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    out = model(input_ids=ids[:, :prompt_len], use_cache=True, **{key: cache})
    chunks = [out.logits[0]]
    for t in range(prompt_len, T):
        out = model(input_ids=ids[:, t:t + 1], position_ids=torch.tensor([[t]]), use_cache=True,
                    **{key: cache})
        chunks.append(out.logits[0])
    return torch.cat(chunks).float().numpy(), cache


def cache_kv(cache: DynamicCache, layer: int):
    if hasattr(cache, "layers"):
        k, v = cache.layers[layer].keys, cache.layers[layer].values
    else:  # older transformers
        k, v = cache.key_cache[layer], cache.value_cache[layer]
    return k[0].float().numpy(), v[0].float().numpy()


def state_dict_numpy(model: LlamaForCausalLM) -> dict[str, np.ndarray]:
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    if model.config.tie_word_embeddings:
        sd.pop("lm_head.weight", None)
    return sd
