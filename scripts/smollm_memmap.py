#!/usr/bin/env python3
"""SmolLM-135M memory map on one LPU, and the largest context that really fits.

    python3 scripts/smollm_memmap.py --bin <build>/llama [--results results]

Writes results/smollm_memmap.md and results/smollm_memmap.csv.

What is exact and what is estimated:
  * Weights and KV cache are exact for the lowering in planning/llm-plan-kv-and-swap.md (the same
    tile counts scripts/llm_kv.py uses).
  * Activation buffers, constants and program text are estimates, because no SmolLM program exists
    yet. They are scaled from the toy Llama, whose MEM use is measured here by running it with
    LPU_MEMMAP=1 (every allocation logged by src/llama.cpp).
Every estimate is a named constant below, so a reader can change one and rerun.
"""
import argparse
import collections
import csv
import json
import math
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANES = 320
WORD = LANES                              # bytes per MEM word
SLICES, WORDS_PER_SLICE = 88, 8192
MEM = SLICES * WORDS_PER_SLICE * WORD     # 230.7 MB
TILE_WORDS = LANES                        # a 320 x 320 tile = 320 words (16 slices x 20 words)
TILE = TILE_WORDS * WORD
TILE_SLICES = 16
MB = 1e6

# ---- estimates (each is an assumption, labeled in the report) ---------------------------------------
PREFILL_CHUNK = 64          # prompt tokens per prefill pass; the toy's kT, the size its design is built for
WIDTH_FACTOR = 3.0          # SmolLM activation words per token per layer / the toy's (d 2 vectors vs 1,
                            # FFN 5 vs 3, q 3 vs 1); a round upper estimate, see the report
ROPE_COPIES = 2             # replicas of the cos and sin tables, as in the toy
TEXT_MB = 1.0               # program text; ResNet-50 needs 0.14 MB, toy Llama 8 layers less than 0.1 MB
MASK_WORDS = LANES          # one causal-mask word per offset inside the last K tile


def pad(x):
    return LANES * math.ceil(x / LANES)


def tiles(rows, cols):
    return (pad(rows) // LANES) * (pad(cols) // LANES)


def toy_measured(binary):
    """Toy Llama (2 layers, 64 tokens) MEM use by kind, from the LPU_MEMMAP log."""
    env = dict(os.environ, LPU_MEMMAP="1")
    p = subprocess.run([binary, "--layers", "2"], cwd=os.path.join(ROOT, "src"), env=env,
                       capture_output=True, text=True, check=True)
    by = collections.Counter()
    for line in p.stderr.splitlines():
        if line.startswith("memmap,"):
            head, kind, _side, words = line.rsplit(",", 3)
            by[kind] += int(words)
    if not by:
        raise SystemExit("no memmap lines: rebuild the simulator (src/llama.cpp logs them when LPU_MEMMAP is set)")
    layers, tokens = 2, 64
    return dict(by=by, layers=layers, tokens=tokens,
                act_per_token_layer=by["activation"] / (layers * tokens))


def weights(c):
    """[(matrix, real bytes for all layers, our tiles for all layers, why)] for the lowering in the plan."""
    d, L, dq, dkv, ffn, V = c["d_model"], c["layers"], c["q_heads"] * c["head_dim"], \
        c["kv_heads"] * c["head_dim"], c["ffn"], c["vocab"]
    qkv_cols = 2 * pad(dq) + 3 * pad(dkv)           # q, rot(q), k, rot(k), v, each padded to whole words
    o_rows = LANES * (c["q_heads"] // c["kv_heads"])  # q heads sharing a kv head stay in separate vectors
    return [
        ("QKV projection", L * d * (dq + 2 * dkv), L * tiles(d, qkv_cols),
         "RoPE: rotate_half(q) and rotate_half(k) are extra weight columns; each of q, k, v padded to whole words"),
        ("O projection", L * dq * d, L * tiles(o_rows, d),
         f"the {c['q_heads'] // c['kv_heads']} q heads that share a kv head sit in separate vectors, so Wo is split into "
         f"{c['q_heads'] // c['kv_heads']} chunks of 320 rows"),
        ("gate + up", L * 2 * ffn * d, L * tiles(d, 2 * ffn), f"d {d} -> {pad(d)}"),
        ("down", L * ffn * d, L * tiles(ffn, d), f"FFN {ffn} -> {pad(ffn)}, d {d} -> {pad(d)}"),
        ("LM head = embedding (tied)", V * d, tiles(d, V), f"vocab {V} -> {pad(V)}, d {d} -> {pad(d)}"),
        ("RMSNorm gains", (2 * L + 1) * d, 0, "folded into constants (a few words)"),
    ]


def memmap(c, T, toy, rope_copies_in_weights=True, reuse=True, pad_weights=True):
    """{item: bytes} for context T (prompt + generated tokens)."""
    L, dkv = c["layers"], c["kv_heads"] * c["head_dim"]
    w = weights(c)
    if pad_weights:
        wbytes = sum(t for _, _, t, _ in w) * TILE
        if not rope_copies_in_weights:
            wbytes -= L * tiles(c["d_model"], pad(c["q_heads"] * c["head_dim"]) + pad(dkv)) * TILE
    else:
        wbytes = sum(r for _, r, _, _ in w)
    kv_tiles = math.ceil(T / LANES)
    act_layer = toy["act_per_token_layer"] * WIDTH_FACTOR * PREFILL_CHUNK * WORD
    return collections.OrderedDict([
        ("weights", wbytes),
        ("KV cache: K tiles", L * kv_tiles * TILE),
        ("KV cache: V^T tiles", L * kv_tiles * TILE),
        ("V staging tile (one per layer)", L * TILE),
        ("activation buffers (prefill chunk)", act_layer * (1 if reuse else L)),
        ("RoPE cos/sin tables", 2 * ROPE_COPIES * T * WORD),
        ("masks, ones tile, embedding map", (MASK_WORDS + TILE_WORDS + PREFILL_CHUNK) * WORD),
        ("program text", TEXT_MB * MB),
    ])


def largest(c, toy, **kw):
    best = 0
    for T in range(1, 16385):
        if sum(memmap(c, T, toy, **kw).values()) <= MEM:
            best = T
    return best


def group_aligned_limit(c):
    """Context limit if every 320 x 320 tile (weights, K, V^T, staging) must sit in one of the fixed groups
    of 16 slices, as in both compilers today. Groups hold floor(8191 / 20) tiles (word 0 of each bank stays
    zero); the slices left over cannot hold a tile."""
    groups = SLICES // TILE_SLICES
    per_group = (WORDS_PER_SLICE - 1) // (TILE_WORDS // TILE_SLICES)
    cap = groups * per_group
    L = c["layers"]
    used = sum(t for _, _, t, _ in weights(c)) + L + 1   # weights, staging tiles, ones tile
    kv_steps = (cap - used) // (2 * L)                   # each 320-token step adds a K and a V^T tile per layer
    return dict(groups=groups, per_group=per_group, cap=cap, used=used, left_slices=SLICES - groups * TILE_SLICES,
                tokens=max(0, kv_steps) * LANES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="toy Llama binary (make build; <build>/llama)")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--configs", default=os.path.join(ROOT, "planning", "llm_configs.json"))
    a = ap.parse_args()
    c = json.load(open(a.configs))["smollm-135m"]
    toy = toy_measured(a.bin)
    L, dkv = c["layers"], c["kv_heads"] * c["head_dim"]
    w = weights(c)
    real = sum(r for _, r, _, _ in w)
    padded = sum(t for _, _, t, _ in w) * TILE

    scen = [
        ("as planned (padded tiles, RoPE weight copies, buffers reused, prefill in chunks of "
         f"{PREFILL_CHUNK})", {}),
        ("as planned, but buffers never reused (today's bump allocator)", dict(reuse=False)),
        ("RoPE copies dropped (rotate_half on the SXM)", dict(rope_copies_in_weights=False)),
        ("no weight padding at all (lower bound, not a real lowering)", dict(pad_weights=False)),
    ]
    limits = [(name, largest(c, toy, **kw)) for name, kw in scen]
    ga = group_aligned_limit(c)

    rows = []
    out = []
    o = out.append
    o("# SmolLM-135M memory map (generated by scripts/smollm_memmap.py; do not edit)")
    o("")
    o(f"MEM is {SLICES} slices x {WORDS_PER_SLICE:,} words x {WORD} B = {MEM / MB:.1f} MB, and it is the only memory "
      "on the chip. Weights and the KV cache are exact for the lowering in `planning/llm-plan-kv-and-swap.md`. "
      "Activation buffers, constants and program text are estimates scaled from the toy Llama, whose MEM use is "
      "measured below, because no SmolLM program exists yet. Every estimate is a named constant at the top of "
      "the script.")
    o("")
    o("## What the toy Llama uses (measured)")
    o("")
    by = toy["by"]
    o(f"2 layers, {toy['tokens']} tokens, `LPU_MEMMAP=1 llama --layers 2`:")
    o("")
    o("| kind | words | MB |")
    o("|---|---:|---:|")
    for k, label in (("weight_tile", "weight tiles"), ("activation", "activation buffers"),
                     ("constant", "constants (embedding table, masks, RoPE tables, maps)"),
                     ("runtime_tile", "run-time tiles (K, V^T, X^T)")):
        o(f"| {label} | {by[k]:,} | {by[k] * WORD / MB:.2f} |")
    nonw = by["activation"] + by["constant"] + by["runtime_tile"]
    o(f"| **everything but weights** | **{nonw:,}** | **{nonw * WORD / MB:.2f}** |")
    o("")
    o(f"The compiler allocates every buffer fresh and never frees one, so activation buffers grow by "
      f"{by['activation'] / toy['layers'] / toy['tokens']:.0f} words per token per layer. Copied to 30 layers that "
      "cannot fit (see the second scenario below), so SmolLM needs buffer reuse between layers.")
    o("")
    o("## Weights: 135 MB real, 185 MB as tiles")
    o("")
    o("| matrix (all layers) | real MB | tiles | as tiles MB | overhead | why |")
    o("|---|---:|---:|---:|---:|---|")
    for name, r, t, why in w:
        tb = t * TILE
        ov = f"+{100 * (tb / r - 1):.0f}%" if t else ""
        o(f"| {name} | {r / MB:.1f} | {t:,} | {tb / MB:.1f} | {ov} | {why} |")
        rows.append(dict(section="weights", item=name, real_bytes=r, bytes=tb))
    o(f"| **total** | **{real / MB:.1f}** | **{sum(t for _, _, t, _ in w):,}** | **{padded / MB:.1f}** | "
      f"**+{100 * (padded / real - 1):.0f}%** | |")
    o("")
    rope = L * tiles(c["d_model"], pad(c["q_heads"] * c["head_dim"]) + pad(dkv)) * TILE
    o(f"Of the {(padded - real) / MB:.1f} MB overhead, the RoPE weight copies are {rope / MB:.1f} MB. The rest is "
      "padding every dimension up to a multiple of 320.")
    o("")
    o("## Full memory map at the planned 2,048-token context")
    o("")
    m = memmap(c, 2048, toy)
    o("| item | MB | exact or estimate |")
    o("|---|---:|---|")
    how = {
        "weights": "exact",
        "KV cache: K tiles": f"exact: {math.ceil(2048 / LANES)} tiles of 320 tokens per layer, one word per token "
                             f"({dkv} of 320 lanes used)",
        "KV cache: V^T tiles": f"exact: {math.ceil(2048 / LANES)} tiles per layer",
        "V staging tile (one per layer)": "exact: holds the V rows of the tile being filled",
        "activation buffers (prefill chunk)": f"estimate: toy's {toy['act_per_token_layer']:.0f} words per token per "
                                              f"layer x {WIDTH_FACTOR:g} (wider tensors) x {PREFILL_CHUNK} tokens, "
                                              "one layer live",
        "RoPE cos/sin tables": f"estimate: one cos and one sin word per position, {ROPE_COPIES} copies each",
        "masks, ones tile, embedding map": "estimate",
        "program text": f"estimate: {TEXT_MB:g} MB budget",
    }
    for k, v in m.items():
        o(f"| {k} | {v / MB:.1f} | {how[k]} |")
        rows.append(dict(section="map_2048", item=k, real_bytes="", bytes=round(v)))
    tot = sum(m.values())
    o(f"| **total** | **{tot / MB:.1f}** | of {MEM / MB:.1f} MB: "
      f"{'fits' if tot <= MEM else f'does not fit, {(tot - MEM) / MB:.1f} MB over'} |")
    o("")
    kv_real = 2 * dkv * 2048 * L
    kv_ours = m["KV cache: K tiles"] + m["KV cache: V^T tiles"]
    o(f"The KV cache holds {kv_real / MB:.1f} MB of real data at 2,048 tokens but takes {kv_ours / MB:.1f} MB. "
      f"K words use {dkv} of 320 lanes, and tiles are allocated 320 tokens at a time.")
    o("")
    o("## Largest context that fits (prompt plus generated tokens)")
    o("")
    o("| scenario | largest context | 320-token KV tiles per layer |")
    o("|---|---:|---:|")
    for name, T in limits:
        o(f"| {name} | {T:,} | {math.ceil(T / LANES) if T else 0} |")
        rows.append(dict(section="largest_context", item=name, real_bytes="", bytes=T))
    o("")
    T0 = limits[0][1]
    nxt = LANES * (math.ceil(T0 / LANES) + 1)
    over = sum(memmap(c, nxt, toy).values()) - MEM
    est = sum(v for k, v in memmap(c, nxt, toy).items() if k.startswith(("activation", "RoPE", "masks", "program")))
    o(f"* **As planned, {T0:,} tokens fits, not 2,048.** KV tiles come 320 tokens at a time and each step costs "
      f"{2 * L * TILE / MB:.1f} MB over the 30 layers. The next step ({nxt:,} tokens) is {over / MB:.1f} MB over. "
      f"The estimated items total {est / MB:.1f} MB there, so this limit depends on them: measure them on the first "
      "SmolLM program before quoting it as final.")
    o("* **Without buffer reuse nothing useful fits.** Today's allocator would need every layer's prefill buffers "
      "at once.")
    o(f"* **Dropping the RoPE weight copies** frees {rope / MB:.1f} MB, so the full 2,048-token context fits with "
      "room to spare. This needs rotate_half on the SXM, which the toy already exercises.")
    o(f"* **Padding costs about {(limits[3][1] - limits[0][1]):,} tokens of context** compared with storing the "
      "weights at their real size.")
    o("")
    o("## A second limit: tiles live in fixed groups of 16 slices")
    o("")
    o(f"Both compilers put every 320 x 320 tile in one group of {TILE_SLICES} slices, 20 words per slice, so one LW "
      f"reads it at full rate. {SLICES} slices make {ga['groups']} groups of {ga['per_group']} tiles each, "
      f"{ga['cap']:,} tiles in all, and the {ga['left_slices']} slices left over cannot hold a tile. Weights, "
      f"staging tiles and the ones tile take {ga['used']:,} of them, which leaves room for "
      f"**{ga['tokens']:,} tokens** of KV cache. To reach the limits above, a tile must be allowed to take any 16 "
      "slices with free words. That changes only the allocator, not the hardware.")
    o("")
    o("The groups also matter for timing. Weights get their own slices today so activation streams never take "
      "the read port the next LW needs. With weights in 80 of 88 slices that separation is gone, and the first "
      "SmolLM program will show what it costs.")
    o("")

    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "smollm_memmap.md"), "w") as f:
        f.write("\n".join(out))
    with open(os.path.join(a.results, "smollm_memmap.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["section", "item", "real_bytes", "bytes"], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print("\n".join(out))


if __name__ == "__main__":
    main()
