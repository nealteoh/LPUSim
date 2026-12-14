#!/usr/bin/env python3
"""Export the real SmolLM-135M checkpoint to the int8 file `smollm --weights` reads.

    python3 scripts/smollm_export.py [--model weights/model.safetensors] [--out weights/smollm135m_int8.bin]

Needs only numpy: the safetensors file is read directly (BF16, F16 or F32 tensors). Quantization, per
tensor, symmetric: scale = max |w| / 127, q = round(w / scale). The two RMSNorm gains inside each layer
are folded into the matrices that read the norm (input_layernorm into Wq, Wk, Wv; post_attention_layernorm
into gate and up: W' = W diag(gain)), so the chip's norms stay scalar. The final norm's gain cannot be
folded, because the LM head is the input embedding too (tied), so it is stored as 576 fp32 values and
applied per lane by the final norm.

File layout (little endian): b"LPUSMOL1", int32 layers, then per layer the 7 matrices wq [576][576],
wk [192][576], wv [192][576], wo [576][576], gate [1536][576], up [1536][576], down [576][1536], each as
fp32 scale + int8 data in HF's [out][in] order; then the embedding (fp32 scale + int8 [49152][576]); then
the final norm gain (fp32 [576]).
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, KV, FF, VOCAB, LAYERS, HEADS, KVHEADS = 576, 192, 1536, 49152, 30, 9, 3


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        buf = raw[base + a:base + b]
        if t["dtype"] == "BF16":
            x = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] == "F16":
            x = buf.view(np.float16).astype(np.float32)
        elif t["dtype"] == "F32":
            x = buf.view(np.float32).astype(np.float32)
        else:
            sys.exit(f"error: {name}: dtype {t['dtype']} not supported")
        out[name] = x.reshape(t["shape"])
    return out


def check_config(path):
    if not os.path.exists(path):
        print(f"note: {path} not found, shapes are checked from the tensors only")
        return
    c = json.load(open(path))
    want = {"hidden_size": D, "intermediate_size": FF, "num_attention_heads": HEADS, "num_key_value_heads": KVHEADS,
            "num_hidden_layers": LAYERS, "vocab_size": VOCAB, "tie_word_embeddings": True}
    for k, v in want.items():
        if c.get(k) != v:
            sys.exit(f"error: config {k} = {c.get(k)}, the chip mapping expects {v}")
    if float(c.get("rope_theta", 10000.0)) != 10000.0:
        sys.exit(f"error: rope_theta {c.get('rope_theta')}, the golden model uses 10000")
    if c.get("hidden_act", "silu") != "silu":
        sys.exit(f"error: hidden_act {c.get('hidden_act')}, the chip implements SiLU")


def quant(w):
    s = float(np.abs(w).max()) / 127.0
    q = np.clip(np.rint(w / s), -127, 127).astype(np.int8)
    return s, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "weights", "model.safetensors"))
    ap.add_argument("--config", default=None, help="default: config.json next to the model")
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "smollm135m_int8.bin"))
    a = ap.parse_args()
    check_config(a.config or os.path.join(os.path.dirname(a.model), "config.json"))
    T = read_safetensors(a.model)
    get = lambda n: np.asarray(T[n], dtype=np.float32)
    layers = 0
    while f"model.layers.{layers}.self_attn.q_proj.weight" in T:
        layers += 1
    if layers != LAYERS:
        sys.exit(f"error: {layers} layers in the checkpoint, expected {LAYERS}")
    errs = []
    with open(a.out, "wb") as f:
        f.write(b"LPUSMOL1")
        f.write(struct.pack("<i", layers))
        for l in range(layers):
            p = f"model.layers.{l}."
            g1 = get(p + "input_layernorm.weight")
            g2 = get(p + "post_attention_layernorm.weight")
            mats = [
                ("q", get(p + "self_attn.q_proj.weight") * g1[None, :], (D, D)),
                ("k", get(p + "self_attn.k_proj.weight") * g1[None, :], (KV, D)),
                ("v", get(p + "self_attn.v_proj.weight") * g1[None, :], (KV, D)),
                ("o", get(p + "self_attn.o_proj.weight"), (D, D)),
                ("gate", get(p + "mlp.gate_proj.weight") * g2[None, :], (FF, D)),
                ("up", get(p + "mlp.up_proj.weight") * g2[None, :], (FF, D)),
                ("down", get(p + "mlp.down_proj.weight"), (D, FF)),
            ]
            for name, w, shape in mats:
                if w.shape != shape:
                    sys.exit(f"error: layer {l} {name}: shape {w.shape}, expected {shape}")
                s, q = quant(w)
                errs.append(float(np.linalg.norm(q * s - w) / np.linalg.norm(w)))
                f.write(struct.pack("<f", s))
                f.write(q.tobytes())
        e = get("model.embed_tokens.weight")
        if e.shape != (VOCAB, D):
            sys.exit(f"error: embedding shape {e.shape}")
        if "lm_head.weight" in T and not np.array_equal(get("lm_head.weight"), e):
            sys.exit("error: lm_head differs from the embedding (the mapping assumes tied weights)")
        s, q = quant(e)
        errs.append(float(np.linalg.norm(q * s - e) / np.linalg.norm(e)))
        f.write(struct.pack("<f", s))
        f.write(q.tobytes())
        f.write(get("model.norm.weight").astype("<f4").tobytes())
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB): {layers} layers, int8 per tensor; "
          f"relative weight error mean {np.mean(errs):.4f}, max {np.max(errs):.4f}")


if __name__ == "__main__":
    main()
