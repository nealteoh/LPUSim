#!/usr/bin/env python3
"""Real SmolLM-135M weights on the simulated LPU: does the chip produce SmolLM's real next token?

    python3 scripts/smollm_real.py [--weights-dir weights] [--layers 30] [--gen 8]   (or: make smollm-real)

Needs weights/model.safetensors, config.json and tokenizer.json from huggingface.co/HuggingFaceTB/SmolLM-135M
(weights/ is git-ignored) and numpy; tokenizing needs the `tokenizers` package (pip install tokenizers).
For each prompt:
  * fp32 reference: SmolLM's forward pass in numpy on the original weights (RMSNorm eps 1e-5, RoPE theta
    10000, GQA, SiLU, tied head), its next token and a greedy continuation;
  * the chip: `smollm --weights` decodes the prompt's last token at position C = len - 1 with the KV cache of
    the earlier tokens (bit-exact against the integer golden model, on-chip argmax), then the golden model
    continues greedily on the host (--gen);
  * agreement: chip token == fp32 token, the chip's token's rank in the fp32 logits, cosine of the logits.
Writes results/smollm_real.csv and results/smollm_real.md. Cycle counts do not depend on the weights.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smollm_export import read_safetensors  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = [
    "The capital of France is",
    "The chemical symbol for gold is",
    "def fibonacci(n):",
    "Once upon a time, there was a little",
    "1, 2, 3, 4, 5,",
    "The largest planet in our solar system is",
]


class Ref:
    """SmolLM-135M in fp32 numpy, as transformers' LlamaForCausalLM computes it."""

    def __init__(self, path, layers):
        T = read_safetensors(path)
        f = lambda n: np.asarray(T[n], dtype=np.float32)
        self.E = f("model.embed_tokens.weight")
        self.L = []
        for l in range(layers):
            p = f"model.layers.{l}."
            self.L.append({k: f(p + n) for k, n in [
                ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"), ("v", "self_attn.v_proj.weight"),
                ("o", "self_attn.o_proj.weight"), ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"),
                ("down", "mlp.down_proj.weight"), ("g1", "input_layernorm.weight"), ("g2", "post_attention_layernorm.weight")]})
        self.gf = f("model.norm.weight")

    @staticmethod
    def norm(x, g):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * g

    def logits(self, ids):
        n = len(ids)
        x = self.E[ids].astype(np.float32)
        inv = 10000.0 ** (-np.arange(0, 64, 2, dtype=np.float32) / 64)
        ang = np.arange(n, dtype=np.float32)[:, None] * inv[None, :]
        cos, sin = np.cos(np.concatenate([ang, ang], 1)), np.sin(np.concatenate([ang, ang], 1))
        rope = lambda t: t * cos[:, None, :] + np.concatenate([-t[..., 32:], t[..., :32]], -1) * sin[:, None, :]
        mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), 1)
        for W in self.L:
            h = self.norm(x, W["g1"])
            q = rope((h @ W["q"].T).reshape(n, 9, 64))
            k = rope((h @ W["k"].T).reshape(n, 3, 64))
            v = (h @ W["v"].T).reshape(n, 3, 64)
            k, v = np.repeat(k, 3, axis=1), np.repeat(v, 3, axis=1)
            s = np.einsum("thd,fhd->htf", q, k) / 8.0 + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            p = s / s.sum(-1, keepdims=True)
            a = np.einsum("htf,fhd->thd", p, v).reshape(n, 576)
            x = x + a @ W["o"].T
            h = self.norm(x, W["g2"])
            g = h @ W["gate"].T
            x = x + ((g / (1 + np.exp(-g))) * (h @ W["up"].T)) @ W["down"].T
        return self.norm(x[-1], self.gf) @ self.E.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=os.path.join(ROOT, "weights"))
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "smollm"))
    ap.add_argument("--latency", default=os.path.join(ROOT, "planning", "instruction-timing-table.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--ids", action="append", help="a prompt as token ids 'a,b,c' instead of text (no tokenizer needed)")
    a = ap.parse_args()
    model = os.path.join(a.weights_dir, "model.safetensors")
    exp = os.path.join(a.weights_dir, "smollm135m_int8.bin")
    if not os.path.exists(model):
        sys.exit(f"error: {model} not found. Download model.safetensors, config.json and tokenizer.json from "
                 "https://huggingface.co/HuggingFaceTB/SmolLM-135M into weights/")
    if not os.path.exists(exp) or os.path.getmtime(exp) < os.path.getmtime(model):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "smollm_export.py"), "--model", model, "--out", exp], check=True)

    tok = None
    if a.ids:
        prompts = [[int(t) for t in s.split(",")] for s in a.ids]
    else:
        try:
            from tokenizers import Tokenizer
        except ImportError:
            sys.exit("error: pip install tokenizers (or pass --ids)")
        tok = Tokenizer.from_file(os.path.join(a.weights_dir, "tokenizer.json"))
        prompts = [tok.encode(p).ids for p in PROMPTS]
    text = (lambda ids: tok.decode(ids)) if tok else (lambda ids: " ".join(map(str, ids)))

    os.makedirs(a.results, exist_ok=True)
    ref = Ref(model, a.layers)
    rows = []
    for ids in prompts:
        lf = ref.logits(ids)
        ref_tok = int(np.argmax(lf))
        seq = list(ids) + [ref_tok]
        for _ in range(a.gen):
            seq.append(int(np.argmax(ref.logits(seq))))
        dump = os.path.join(a.results, "smollm_real_logits.tmp")
        p = subprocess.run([a.bin, "--latency", a.latency, "--weights", exp, "--layers", str(a.layers), "--prompt", ",".join(map(str, ids)),
                            "--gen", str(a.gen), "--dump-logits", dump], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           cwd=os.path.join(ROOT, "src"))
        m = re.search(r"argmax: next token (\d+) \(golden (\d+)\)", p.stdout)
        cyc = re.search(r"decode token: (\d+) cycles", p.stdout)
        cont = re.search(r"golden continuation:([\d ]*)", p.stdout)
        if p.returncode != 0 or not m or not cyc or "BIT-EXACT" not in p.stdout:
            sys.exit("error: smollm failed:\n" + "\n".join(p.stdout.splitlines()[-8:]))
        chip = int(m.group(1))
        lc = np.fromfile(dump, dtype="<i4")[:49152].astype(np.float64)
        os.remove(dump)
        cos = float(lc @ lf / (np.linalg.norm(lc) * np.linalg.norm(lf)))
        rank = int((lf > lf[chip]).sum()) + 1
        top5 = set(np.argsort(-lf)[:5].tolist()) & set(np.argsort(-lc)[:5].tolist())
        chip_seq = list(ids) + [chip] + [int(t) for t in cont.group(1).split()]
        rows.append({"prompt": text(ids), "tokens": len(ids), "fp32_next": text([ref_tok]), "chip_next": text([chip]),
                     "match": chip == ref_tok, "chip_rank_in_fp32": rank, "top5_overlap": len(top5), "logit_cosine": round(cos, 4),
                     "cycles": int(cyc.group(1)), "fp32_continuation": text(seq[len(ids):]), "int8_continuation": text(chip_seq[len(ids):])})
        r = rows[-1]
        print(f"{r['prompt']!r}: fp32 -> {r['fp32_next']!r}, chip -> {r['chip_next']!r} ({'match' if r['match'] else 'differs'}, "
              f"rank {rank}, cosine {cos:.3f}) | fp32: {r['fp32_continuation']!r} | int8: {r['int8_continuation']!r}")

    with open(os.path.join(a.results, "smollm_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    md = ["# SmolLM-135M, real weights (generated by scripts/smollm_real.py; do not edit)", "",
          f"{a.layers} layers. The chip decodes each prompt's last token with the KV cache of the earlier tokens, bit-exact "
          "against the integer golden model, and picks the next token with its on-chip argmax. The fp32 reference is "
          "SmolLM's forward pass on the original weights. Weights are int8 per tensor and activations int8, with scale "
          "constants calibrated on the prompt itself. The continuations after the first token come from the golden model "
          "on the host.", "",
          f"Next token matches fp32 on {sum(r['match'] for r in rows)} of {len(rows)} prompts.", "",
          "| prompt | fp32 next | chip next | match | chip's rank in fp32 | top-5 overlap | logit cosine | cycles |",
          "|---|---|---|---|---:|---:|---:|---:|"]
    esc = lambda s: s.replace("|", "\\|").replace("\n", "\\n")
    for r in rows:
        md.append(f"| {esc(r['prompt'])} | {esc(r['fp32_next'])} | {esc(r['chip_next'])} | {'yes' if r['match'] else 'no'} | "
                  f"{r['chip_rank_in_fp32']} | {r['top5_overlap']}/5 | {r['logit_cosine']:.3f} | {r['cycles']:,} |")
    md += ["", "Greedy continuations (first token from the chip, the rest from the golden model):", ""]
    for r in rows:
        md.append(f"* {esc(r['prompt'])}  \n  fp32: {esc(r['fp32_continuation'])}  \n  int8: {esc(r['int8_continuation'])}")
    open(os.path.join(a.results, "smollm_real.md"), "w").write("\n".join(md) + "\n")
    print(f"next token matches fp32 on {sum(r['match'] for r in rows)} of {len(rows)} prompts -> results/smollm_real.md")


if __name__ == "__main__":
    main()
