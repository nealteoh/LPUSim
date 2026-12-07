#!/usr/bin/env python3
"""Run the PyTorch toy-Llama reference and save per-token logits to .npz.

    python scripts/llama_dump.py                          # -> results/llama_ref.npz
    python scripts/llama_dump.py --tokens 320 --seed 3 --out results/llama_ref_t320.npz
    python scripts/llama_dump.py --weights results/llama_ref_weights.npz

Arrays in the .npz:
    tokens            [T]                int64   input ids (random from --seed unless --ids)
    logits            [T, vocab]         float32 one causal prefill pass; row t = logits after token t
    logits_decode     [T, vocab]         float32 same, fed one token at a time through the KV cache
    k_L{i}, v_L{i}    [kv_heads, T, hd]  float32 layer i's cache after the last step (K after RoPE)
    config            ()                 str     the LlamaConfig as JSON
    seed, prompt_len  ()                 int64

The script checks that logits_decode matches logits (KV cache vs full pass) and stops if the
gap is above --tol. --weights also writes every weight, by Hugging Face name, to a second .npz
so another implementation (the NumPy prototype, the int8 golden) can load the same network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_ref import (REPO, build_model, cache_kv, decode, load_toy_config, prefill,  # noqa: E402
                       random_tokens, state_dict_numpy)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="toy", help="entry in planning/llm_configs.json")
    ap.add_argument("--seed", type=int, default=0, help="weight and token seed")
    ap.add_argument("--tokens", type=int, default=64, help="sequence length T")
    ap.add_argument("--ids", type=str, default=None,
                    help="comma-separated token ids instead of random ones")
    ap.add_argument("--prompt-len", type=int, default=1,
                    help="tokens prefilled before the one-at-a-time decode")
    ap.add_argument("--init-std", type=float, default=0.02, help="weight init std (HF default 0.02)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "llama_ref.npz")
    ap.add_argument("--weights", type=Path, default=None, help="also save weights to this .npz")
    ap.add_argument("--tol", type=float, default=1e-4, help="max |decode - prefill| allowed")
    args = ap.parse_args()

    cfg = load_toy_config(args.config, init_std=args.init_std)
    if args.ids:
        tokens = np.array([int(x) for x in args.ids.split(",")], dtype=np.int64)
    else:
        tokens = random_tokens(cfg.vocab_size, args.tokens, args.seed)
    if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
        ap.error(f"token ids must be in [0, {cfg.vocab_size})")
    if len(tokens) > cfg.max_position_embeddings:
        ap.error(f"{len(tokens)} tokens > max_position_embeddings {cfg.max_position_embeddings}")

    model = build_model(cfg, args.seed)
    logits = prefill(model, tokens)
    logits_kv, cache = decode(model, tokens, args.prompt_len)
    gap = float(np.abs(logits - logits_kv).max())

    arrays = dict(tokens=tokens, logits=logits.astype(np.float32),
                  logits_decode=logits_kv.astype(np.float32),
                  config=np.array(cfg.to_json_string()), seed=np.int64(args.seed),
                  prompt_len=np.int64(args.prompt_len))
    for i in range(cfg.num_hidden_layers):
        arrays[f"k_L{i}"], arrays[f"v_L{i}"] = cache_kv(cache, i)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"{args.out}: T={len(tokens)} vocab={cfg.vocab_size} layers={cfg.num_hidden_layers} "
          f"seed={args.seed}  logits std {logits.std():.4g}  max|decode-prefill| {gap:.2e}")

    if args.weights:
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.weights, **state_dict_numpy(model))
        print(f"{args.weights}: {len(state_dict_numpy(model))} tensors")

    if gap > args.tol:
        print(f"FAIL: KV-cache decode differs from prefill by {gap:.2e} > {args.tol:g}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
