#!/usr/bin/env python3
"""Check the simulator against the PyTorch reference on the same weights and the same prompt.

    python3 scripts/llama_ref_check.py --bin build/llama        (or: make ref-check)

For each --init-std this
  1. builds the Hugging Face toy Llama (scripts/llama_ref.py) and runs a 64-token prefill in float32;
  2. exports its weights and prompt to results/llama_ref_weights.bin;
  3. runs src/main_llama.cpp on that file (`llama --ref`): the weights are quantized to int8 per
     matrix, the int8 model is compiled, scheduled and simulated cycle by cycle, and its logits must
     match the C++ integer reference bit for bit;
  4. compares logits per token with PyTorch: cosine similarity and whether the top-1 token is the
     same. Two C++ results are compared: the simulator's int32 logits (int8 weights and
     activations), and a float32 run of the same int8 weights (so the gap between the two columns
     is activation quantization, and the fp32 column alone is weight quantization plus any
     difference in the model definition).
  5. runs PyTorch again with its weights rounded to the same int8 grid and compares that with the
     C++ fp32 run. Both now have identical weights and float activations, so anything left is a
     difference in how the model is defined (RoPE, RMSNorm, attention, SwiGLU), not quantization.
Writes results/llama_ref_check.csv. Needs torch and transformers; the rest of `make` does not.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_ref import REPO, build_model, load_toy_config, prefill, random_tokens, state_dict_numpy  # noqa: E402

T = 64   # the simulator's toy is a fixed 64-token prefill (kT in src/llama_model.h)


def export(path, cfg, sd, tokens):
    """The layout src/llama_model.cpp load_ref() reads."""
    with open(path, "wb") as f:
        f.write(b"LPUREF1\n")
        f.write(struct.pack("<3i", cfg.vocab_size, cfg.num_hidden_layers, len(tokens)))
        f.write(np.asarray(tokens, dtype="<i4").tobytes())
        f.write(sd["model.embed_tokens.weight"].astype("<f4").tobytes())
        for l in range(cfg.num_hidden_layers):
            p = f"model.layers.{l}."
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                f.write(sd[p + name + ".weight"].astype("<f4").tobytes())


def compare(ours, ref):
    """Mean per-token cosine, and the share of tokens whose top-1 matches."""
    a, b = ours.astype(np.float64), ref.astype(np.float64)
    cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return float(cos.mean()), float(cos.min()), float((a.argmax(1) == b.argmax(1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(REPO / "build" / "llama"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--latency", default=str(REPO / "planning" / "instruction-timing-table.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-std", type=float, nargs="+", default=[0.02, 0.08],
                    help="weight init std: 0.02 is the Hugging Face default (attention is almost uniform); "
                         "a larger value gives peaked attention, which is what exercises the softmax")
    ap.add_argument("--softmax", default="sxm", choices=["sxm", "mxm", "none"])
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    wpath, lpath = os.path.join(a.results, "llama_ref_weights.bin"), os.path.join(a.results, "llama_ref_logits.bin")
    rows, ok = [], True
    for std in a.init_std:
        cfg = load_toy_config(init_std=std)
        if cfg.vocab_size % 320 or cfg.hidden_size != 320 or cfg.intermediate_size != 960 or cfg.head_dim != 64 \
                or cfg.num_attention_heads != 5 or cfg.num_key_value_heads != 5 or not cfg.tie_word_embeddings:
            sys.exit("error: the toy config no longer matches the shapes compiled into src/llama_model.h")
        model = build_model(cfg, a.seed)
        tokens = random_tokens(cfg.vocab_size, T, a.seed)
        ref = prefill(model, tokens)
        # how peaked the reference's attention is: mean over layers, heads and queries of the largest weight
        import torch
        with torch.no_grad():
            att = model(input_ids=torch.as_tensor(tokens)[None], output_attentions=True).attentions
        peak = float(np.mean([x[0, :, 8:, :].max(-1).values.mean().item() for x in att]))
        export(wpath, cfg, state_dict_numpy(model), tokens)
        with torch.no_grad():   # the same per-matrix int8 rounding as quant() in src/llama_model.cpp
            for name, w in model.state_dict().items():
                if w.dim() == 2 and name != "lm_head.weight":
                    s = w.abs().max() / 127.0
                    w.copy_(torch.round(w / s) * s)
        ref_q = prefill(model, tokens)
        p = subprocess.run([a.bin, "--latency", a.latency, "--ref", wpath, "--logits-out", lpath, "--softmax", a.softmax],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        m = re.search(r"tokens: (\d+) cycles", p.stdout)
        exact = p.returncode == 0 and "BIT-EXACT" in p.stdout
        if not m:
            sys.exit("error: llama --ref failed:\n" + "\n".join(p.stdout.splitlines()[-6:]))
        raw = np.fromfile(lpath, dtype="<i4")
        n = T * cfg.vocab_size
        sim = raw[:n].reshape(T, -1)
        fp = raw[n:].view("<f4").reshape(T, -1)
        cs, cs_min, ts = compare(sim, ref)
        cf, cf_min, tf = compare(fp, ref)
        cq, cq_min, tq = compare(fp, ref_q)
        rows.append([std, a.seed, cfg.vocab_size, cfg.num_hidden_layers, a.softmax, int(m.group(1)), int(exact), f"{peak:.3f}",
                     f"{cs:.4f}", f"{cs_min:.4f}", f"{ts:.3f}", f"{cf:.4f}", f"{cf_min:.4f}", f"{tf:.3f}",
                     f"{cq:.6f}", f"{cq_min:.6f}", f"{tq:.3f}"])
        ok = ok and exact
        print(f"init std {std}: {int(m.group(1)):,} cycles, {'bit-exact' if exact else 'MISMATCH vs the integer reference'}; "
              f"mean largest attention weight {peak:.2f}; vs PyTorch: simulator cosine {cs:.4f} (min {cs_min:.4f}), "
              f"top-1 {ts:.3f}; fp32 with int8 weights cosine {cf:.4f}, top-1 {tf:.3f}; "
              f"same weights in PyTorch vs C++ fp32: cosine {cq:.6f} (min {cq_min:.6f}), top-1 {tq:.3f}")
    with open(os.path.join(a.results, "llama_ref_check.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("init_std,seed,vocab,layers,softmax,cycles,bit_exact,ref_mean_peak_attention,sim_cosine,sim_cosine_min,"
                   "sim_top1,fp32_cosine,fp32_cosine_min,fp32_top1,same_weights_cosine,same_weights_cosine_min,"
                   "same_weights_top1".split(","))
        w.writerows(rows)
    for p in (wpath, lpath):
        os.remove(p)
    print("wrote results/llama_ref_check.csv")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
