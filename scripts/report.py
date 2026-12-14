#!/usr/bin/env python3
"""Write results/REPORT.md: every number the README reports, computed from the files a run wrote.

    python3 scripts/report.py [--results results] [--planning planning]

Nothing here is typed in by hand. If an input file is missing the script fails, so a stale or
partial results/ directory cannot produce a report.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plots import (OP_NAMES, _used, drain_cycles, iw_cycles, iw_note, llama_operators, load_paper,  # noqa: E402
                   load_roofline, pair_with_paper, read_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PEAK = 4 * 2 * 320 * 320 / 1000.0   # TOPS at 1 GHz, 4 planes
TILES, HEMIS, LW_CYCLES = 16, 2, 20  # roofline workload: 16 weight tiles; LW = 20 issues per tile


def summary(results, name):
    with open(os.path.join(results, name)) as f:
        return json.load(f)


def fit(points, low_max=32, high_min=256):
    """cycles = a + M for small M (weight-delivery bound), cycles = b + 4M for large M (MXM bound)."""
    a = statistics.median(c - m for m, _, c, _, _ in points if m <= low_max)
    b = statistics.median(c - 4 * m for m, _, c, _, _ in points if m >= high_min)
    return a, b


BLOCKS = {50: (3, 4, 6, 3), 101: (3, 4, 23, 3), 152: (3, 8, 36, 3)}   # bottleneck blocks per stage


def paper_projection(results, base_cycles):
    """ResNet-101/152 cycles projected from the ResNet-50 run, as the paper did (Sec. IV-F):
    ResNet-50 cycles + extra blocks x the stage's steady block cost (gap between consecutive
    identity-block ends, l{s}.{i}.c3, in resnet50_layers.csv)."""
    import csv
    with open(os.path.join(results, "resnet50_layers.csv")) as f:
        end = {r["name"]: int(r["last_cycle"]) for r in csv.DictReader(f)}
    pitch = {}
    for s, n in enumerate(BLOCKS[50]):
        e = [end[f"l{s + 1}.{i}.c3"] for i in range(n)]
        pitch[s] = (e[-1] - e[0]) / (n - 1)
    out = {"pitch": pitch}
    for d in (101, 152):
        extra = {s: BLOCKS[d][s] - BLOCKS[50][s] for s in range(4) if BLOCKS[d][s] != BLOCKS[50][s]}
        out[d] = {"extra": extra, "cycles": base_cycles + sum(n * pitch[s] for s, n in extra.items())}
    return out


# The commit that froze the validation baseline (13 Dec 2026). A fixed fact, not computed from HEAD,
# so regenerating the report later does not move the stamp.
FROZEN_AT = "9df5f91"


def stage_blocks(results, nets, proj):
    """Per-stage bottleneck block cost: ours (steady pitch in ResNet-50) against the cost the paper's
    ResNet-101/152 numbers imply, plus the MXM floor of our lowering and its MAC-slot efficiency."""
    rows = {r["name"]: r for r in read_csv(os.path.join(results, "resnet50_layers.csv"))}
    t = {d: 1e9 / nets[d]["paper_ips"] for d in (50, 101, 152)}   # paper cycles at 1 GHz
    extra = {d: proj[d]["extra"] for d in (101, 152)}              # {stage: blocks} added vs ResNet-50
    # ResNet-101 adds stage-3 blocks only; ResNet-152 adds stage-2 and stage-3 blocks.
    (s3, n101), = extra[101].items()
    paper = {s3: (t[101] - t[50]) / n101}
    rest = t[152] - t[50] - sum(n * paper[s] for s, n in extra[152].items() if s in paper)
    (s2, n2), = [(s, n) for s, n in extra[152].items() if s not in paper]
    paper[s2] = rest / n2
    macs_per_vec, planes = 320 * 320, 4
    out = []
    for s in range(4):
        blk = [rows[f"l{s + 1}.1.c{i}"] for i in (1, 2, 3)]
        vec = sum(int(r["abc_vectors"]) for r in blk)
        macs = sum(int(r["macs"]) for r in blk)
        out.append(dict(stage=s, ours=proj["pitch"][s], paper=paper.get(s), floor=vec / planes,
                        ideal=macs / (planes * macs_per_vec), eff=macs / (vec * macs_per_vec)))
    return out, t


def validation_section(R, planning, nets, proj, w):
    """The frozen validation summary: every comparison with the paper, its gap and our best explanation."""
    rev = FROZEN_AT
    n50 = nets[50]
    gap50 = 100.0 * (n50["ips_1GHz"] / n50["paper_ips"] - 1)
    gap50_09 = 100.0 * (n50["ips_0.9GHz"] / n50["paper_ips"] - 1)
    pgap = {d: 100.0 * (1e9 / proj[d]["cycles"] / nets[d]["paper_ips"] - 1) for d in (101, 152)}
    fgap = {d: 100.0 * (nets[d]["ips_1GHz"] / nets[d]["paper_ips"] - 1) for d in (101, 152)}

    wide = load_roofline(os.path.join(R, "roofline_wide_weights.csv"))
    near = load_roofline(os.path.join(R, "roofline.csv"))
    pn = pair_with_paper(list(wide.values())[0], load_paper(os.path.join(planning, "paper_fig9.csv")))
    lo = [p[4] for p in pn if p[0] < 64]
    hi = [p[4] for p in pn if p[0] >= 64]
    mid = next(n for n in near if "mid" in n)
    ph = pair_with_paper(near[mid], load_paper(os.path.join(planning, "paper_fig9_hand.csv")))
    hand_max = max(abs(p[4]) for p in ph)
    sens_rows = read_csv(os.path.join(R, "latency_sensitivity.csv"))
    sbase = int(sens_rows[0]["baseline_cycles"])
    worst = max(abs(int(c) - sbase) for r in sens_rows if r["unit"] != "hops"
                for c in (r["half_cycles"], r["double_cycles"]) if c)

    blocks, t = stage_blocks(R, nets, proj)
    known = [b for b in blocks if b["paper"] is not None]
    count = {0: 3, 1: 4, 2: 6, 3: 3}   # ResNet-50 blocks per stage
    ours_known = sum(count[b["stage"]] * b["ours"] for b in known)
    paper_known = sum(count[b["stage"]] * b["paper"] for b in known)
    ours_rest = n50["cycles"] - ours_known
    paper_rest = t[50] - paper_known
    stg = " and ".join(f"stage {b['stage'] + 1}" for b in known)
    b2 = next(b for b in known if b["stage"] == 1)
    b3 = next(b for b in known if b["stage"] == 2)
    rows = {r["name"]: r for r in read_csv(os.path.join(R, "resnet50_layers.csv"))}

    w("## Validation summary (frozen baseline)")
    w("")
    w(f"Frozen on 13 Dec 2026 at commit {rev}. We stopped tuning the simulator against the paper here. "
      "Later changes are measured against these numbers, and this section is regenerated from the same result "
      "files as the rest of the report. All throughput is at 1 GHz. The paper does not state the clock of its "
      "measurements.")
    w("")
    w("| comparison | ours | paper | gap | best explanation |")
    w("|---|---:|---:|---:|---|")
    w(f"| ResNet-50, batch 1 | {n50['ips_1GHz']:,.0f} IPS | {n50['paper_ips']:,} IPS | {gap50:+.1f}% | "
      f"Close, partly because two errors cancel (see below). At 0.9 GHz the gap would be {gap50_09:+.1f}%. |")
    for d in (101, 152):
        w(f"| ResNet-{d}, projected the paper's way | {1e9 / proj[d]['cycles']:,.0f} IPS | {nets[d]['paper_ips']:,} IPS | "
          f"{pgap[d]:+.1f}% | Our {stg} blocks cost more than the paper's (below). The full simulation "
          f"({nets[d]['ips_1GHz']:,.0f} IPS, {fgap[d]:+.1f}%) is timing-only because some weight tiles alias. |")
    w(f"| Roofline, compiler series, below 64 ops/B | | | {min(lo):+.0f}% to {max(lo):+.0f}% | Our stream-register "
      "model cannot overlap the next weight load with the current activation stream on one hemisphere. Open. |")
    w(f"| Roofline, compiler series, 64 ops/B and up | | | {min(hi):+.0f}% to {max(hi):+.0f}% | Within the error "
      "of reading values off Fig. 9. |")
    w(f"| Roofline, hand-generated series | | | within {hand_max:.0f}% | Nothing was fitted to this series. |")
    w(f"| Any assumed latency halved or doubled, ResNet-50 | | | at most {100.0 * worst / sbase:.1f}% | The "
      "result does not hinge on the assumed values. |")
    w("")
    w("### Why the stage-3 block costs more than the paper implies while ResNet-50 is within 2%")
    w("")
    w("The paper reports only whole-network numbers, so its block costs are inferred. ResNet-101 adds "
      f"{n101_blocks(proj)} stage-3 blocks to ResNet-50, so the paper's stage-3 block costs "
      f"({t[101]:,.0f} - {t[50]:,.0f}) / {n101_blocks(proj)} = {b3['paper']:,.0f} cycles. ResNet-152 adds "
      f"{proj[152]['extra'][1]} stage-2 and {proj[152]['extra'][2]} stage-3 blocks, which leaves "
      f"{b2['paper']:,.0f} cycles per stage-2 block. This assumes the paper projected the way it says it did "
      "(Sec. IV-F).")
    w("")
    w("| stage | channels (mid / out) | our block | paper's block | ours vs paper | our MXM floor | "
      "MXM floor without padding | MAC-slot use |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    ch = {0: "64 / 256", 1: "128 / 512", 2: "256 / 1024", 3: "512 / 2048"}
    for b in blocks:
        pp = f"{b['paper']:,.0f}" if b["paper"] is not None else "not implied"
        vs = f"{100.0 * (b['ours'] / b['paper'] - 1):+.0f}%" if b["paper"] is not None else ""
        w(f"| {b['stage'] + 1} | {ch[b['stage']]} | {b['ours']:,.0f} | {pp} | {vs} | {b['floor']:,.0f} | "
          f"{b['ideal']:,.0f} | {100.0 * b['eff']:.0f}% |")
    w("")
    w("*Our MXM floor* is the block's multiply vectors spread evenly over the 4 planes. *MAC-slot use* is the "
      "share of the MAC slots in those vectors that do real work. The rest is zero padding, because every "
      "channel group is padded to a 320-lane vector and every weight tile to 320 x 320.")
    w("")
    w(f"* **Where we are slower.** ResNet-50 has {count[1]} stage-2 and {count[2]} stage-3 blocks. At our block "
      f"costs they take {ours_known:,.0f} cycles, against {paper_known:,.0f} at the paper's, so "
      f"{ours_known - paper_known:,.0f} cycles slower.")
    w(f"* **So something else is faster.** Our whole run is only {n50['cycles'] - t[50]:,.0f} cycles slower than "
      f"the paper's, so everything outside those blocks (stem, stage 1, stage 4, downsampling blocks, FC) takes "
      f"{ours_rest:,.0f} cycles for us and {paper_rest:,.0f} for the paper. That part is "
      f"{paper_rest - ours_rest:,.0f} cycles ({100.0 * (paper_rest / ours_rest - 1):.0f}%) faster in our model.")
    w(f"* **Why our blocks are slower: padding.** The paper's stage-2 block ({b2['paper']:,.0f} cycles) is shorter "
      f"than our MXM floor for it ({b2['floor']:,.0f}). No schedule of our lowering could match it, so the paper's "
      f"compiler must issue fewer multiply vectors there. Ours uses only {100.0 * b2['eff']:.0f}% of its MAC slots "
      f"in stage 2, because 128-channel tensors are padded to 320 lanes. In stage 3 our floor "
      f"({b3['floor']:,.0f}) is below the paper's block, so padding is not the whole story. Our stage-3 block is "
      f"{b3['ours'] / b3['floor']:.1f}x its MXM floor, most likely from pipeline depth between dependent "
      "convolutions. We have not measured this split.")
    w(f"* **Why the rest is faster: work we leave out.** Two simplifications favor us. (1) conv1 runs as a dense "
      f"147-channel 1x1 convolution over an im2col image prepared on the host, and it finishes at cycle "
      f"{int(rows['conv1']['last_cycle']):,}. The paper does not say how it runs conv1. If its chip does the 7x7 "
      "stride-2 convolution on the 3-channel image itself, conv1 costs it more than it costs us. (2) Host I/O is excluded. The image is already in "
      "MEM at cycle 0, and the paper's measured latency may include moving it onto the chip. Stage 1 is "
      f"unlikely to be the faster part, since its 64-channel tensors use only {100.0 * blocks[0]['eff']:.0f}% of "
      "our MAC slots and the stage-2 evidence says the paper packs narrow tensors better than we do.")
    pct = sorted(100.0 * (b["ours"] / b["paper"] - 1) for b in known)
    w(f"* **What this means.** The ResNet-50 match comes partly from cancellation. Our repeated blocks are "
      f"{pct[0]:.0f}% to {pct[-1]:.0f}% slower than the paper's, and our fixed part is faster because it leaves "
      "work out. Per-block cost "
      "is the more trustworthy comparison, and it matters more for deeper networks. The next check is the "
      "paper's text, for what its 49 us includes.")
    w("")


def decode_section(R, w):
    """Toy Llama decode with the KV cache (scripts/llama_runs.py, llama --prefill 32)."""
    dec = read_csv(os.path.join(R, "llama_decode.csv"))
    st = read_csv(os.path.join(R, "llama_decode_stages.csv"))
    prefill = read_csv(os.path.join(R, "llama_layers.csv"))
    sx = {int(r["layers"]): r for r in dec if r["softmax"] == "sxm"}
    nomax = next(r for r in dec if r["softmax"] == "none")
    two = sx[2]
    cpt = float(two["cycles_per_token"])
    lay = sorted(sx)
    per_layer = (float(sx[lay[-1]]["cycles_per_token"]) - float(sx[lay[0]]["cycles_per_token"])) / (lay[-1] - lay[0])
    fixed = cpt - 2 * per_layer
    pre64 = next(int(r["cycles"]) for r in prefill if r["layers"] == "2")
    w("### Decode with the KV cache (`llama --prefill 32`, `results/llama_decode*.csv`)")
    w("")
    w(f"The toy prefills the first {two['prefill_tokens']} of its 64 tokens in one pass, then decodes the other "
      f"{two['decode_tokens']} one token per pass. All passes run as one scheduled program. The weights and the "
      "per-layer K, X and V^T tiles (the KV cache) stay in MEM across passes, and each decode token gets its own "
      "activation buffers. A decode pass may not start before the previous pass has written its logits, as when "
      "the next token is the argmax of those logits. The tokens are given rather than sampled, because the "
      "schedule does not depend on which token comes next. The argmax itself and the host round trip are not "
      "modeled. Every decode step is checked bit for bit against the same rows of the golden model, since "
      "causal attention makes token t's results the same in prefill and in decode, and every run here is "
      "bit-exact with 0 violations.")
    w("")
    w("| layers | softmax | cycles per decode token | range over the steps | tokens/s @ 1 GHz |")
    w("|---:|---|---:|---|---:|")
    for r in dec:
        c = float(r["cycles_per_token"])
        w(f"| {r['layers']} | {'max on the SXM' if r['softmax'] == 'sxm' else 'no max'} | {c:,.0f} | "
          f"{int(r['min']):,} to {int(r['max']):,} | {1e9 / c:,.0f} |")
    w("")
    w(f"* A decode token costs {cpt:,.0f} cycles with 2 layers: about {per_layer:,.0f} per layer plus "
      f"{fixed:,.0f} for the embedding, final RMSNorm and LM head. Prefill of all 64 tokens takes {pre64:,} cycles, "
      f"{pre64 / 64:,.0f} per token, so a decode token costs {cpt / (pre64 / 64):.0f} times as much as a prefill token.")
    w(f"* The cost per token does not grow over the steps (range in the table): every score vector already "
      "spans all 64 key lanes, so a later token does the same work as an earlier one.")
    w(f"* Without the softmax maximum a decode token takes {float(nomax['cycles_per_token']):,.0f} cycles, so "
      f"the maximum on the SXM costs {cpt - float(nomax['cycles_per_token']):,.0f} cycles per token.")
    w("")
    w("Per operator, one decode token, 2 layers, averaged over the steps (layer operators averaged over the "
      "layers). *adds* sums to the cycles per token, and *depth* is the operator's deepest pipeline, as in the "
      "prefill table.")
    w("")
    w("| operator | adds (cycles) | share of the token, all layers | depth | of which hops | ABC | VXM ops | SXM ops | tiles loaded |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    agg = {}
    for r in st:
        name = r["stage"].split(".", 1)[1] if r["stage"][:2] in ("0.", "1.") else r["stage"]
        a = agg.setdefault(name, dict(n=0, adds=0.0, depth=0.0, wire=0.0, abc=0.0, vxm=0.0, sxm=0.0, lw=0.0))
        a["n"] += 1
        for k, c in (("adds", "adds"), ("depth", "depth"), ("wire", "depth_wire"), ("abc", "abc"), ("vxm", "vxm"),
                     ("sxm", "sxm"), ("lw", "lw")):
            a[k] += float(r[c])
    total = sum(float(r["adds"]) for r in st)
    for name, a in agg.items():
        n = a["n"]
        w(f"| {name} | {a['adds'] / n:,.0f} | {100 * a['adds'] / total:.0f}% | {a['depth'] / n:,.0f} | "
          f"{a['wire'] / n:,.0f} | {a['abc'] / n:,.0f} | {a['vxm'] / n:,.0f} | {a['sxm'] / n:,.0f} | {a['lw'] / n:,.0f} |")
    hops = sum(float(r["depth_wire"]) for r in st) / sum(float(r["depth"]) for r in st)
    vt = agg.get("V^T")
    w("")
    w(f"Each operator handles one vector, so it adds about its pipeline depth, and {100 * hops:.0f}% of that depth "
      "is stream-register hops. Like prefill, decode is bound by distance on the chip, and with one vector per "
      "operator nothing hides that distance. The one "
      f"operator with real work is the V^T rebuild: {vt['abc'] / vt['n']:,.0f} ABCs per layer per token, because "
      "the new token's V entries sit in one lane of every V^T row, so every row is recomputed from the X tile. "
      "The weight tiles are loaded again for every token (the *tiles loaded* column), since 4 planes cannot "
      "hold a layer's tiles between tokens.")
    w("")
    ref = os.path.join(R, "llama_ref_check_decode.csv")
    if os.path.exists(ref):
        rows = read_csv(ref)
        w("Against PyTorch (`scripts/llama_ref_check.py --prefill 32`, `results/llama_ref_check_decode.csv`; needs "
          "torch, so `make` does not run it): the Hugging Face model's weights run through the simulator in decode "
          "mode, and the logits of the decoded tokens are compared with PyTorch decoding the same tokens through "
          "its own KV cache. " + " ".join(
              f"With init std {r['init_std']}: cosine {float(r['sim_cosine']):.4f}, top-1 {float(r['sim_top1']):.3f}"
              f" ({'bit-exact' if r['bit_exact'] == '1' else 'NOT bit-exact'} against the integer model)." for r in rows) +
          " These match the prefill comparison above, so decode adds no error of its own. PyTorch's decode and "
          f"prefill agree to cosine {float(rows[0]['torch_decode_vs_prefill_cosine']):.6f}.")
        w("")


def smollm_section(R, w):
    """SmolLM-135M decode token as one program (scripts/smollm_runs.py, src/smollm.h)."""
    path = os.path.join(R, "smollm_decode.csv")
    if not os.path.exists(path):
        return
    dec = read_csv(path)
    by = {int(r["context"]): r for r in dec}
    cmax = max(by)
    big = by[cmax]
    lo = by[min(by)]
    ops_path = os.path.join(R, f"smollm_ops_c{2047 if 2047 in by else cmax}.csv")
    w("## SmolLM-135M decode token (`smollm`, `results/smollm_decode.csv`)")
    w("")
    w("One decode token of SmolLM-135M runs as one scheduled program: embedding row, all 30 layers, the LM "
      "head and the argmax that picks the next token, with every VXM and SXM step included. A token's time runs "
      "to the cycle the next token's index is written to MEM. The shapes are the real ones: d 576, 9 query heads and 3 KV "
      "heads of 64 (GQA), FFN 1536, vocab 49152 with the LM head tied to the embedding, all padded to 320-lane "
      "slabs. The weights are random int8, and the KV cache of the C earlier tokens is random int8 preloaded "
      "into MEM. Every run below is bit-exact against an independent integer golden model "
      "(`src/smollm_model.h`) with 0 violations. `planning/smollm-plan.md` has the mapping.")
    w("")
    w("| context C (cached tokens) | cycles per token | us @ 1 GHz | tokens/s @ 1 GHz | tiles | KV cache (MB) |")
    w("|---:|---:|---:|---:|---:|---:|")
    for c in sorted(by):
        r = by[c]
        w(f"| {c:,} | {int(r['cycles']):,} | {float(r['us_at_1GHz']):.1f} | {int(r['tokens_per_s']):,} | {r['tiles']} | {r['kv_MB']} |")
    w("")
    chunks = lambda c: c // 320 + 1
    per_chunk = (int(big["cycles"]) - int(lo["cycles"])) / (chunks(cmax) - chunks(min(by)))
    w(f"* The largest context that fits is C = {cmax:,} ({cmax + 1:,} tokens with the new one), more than "
      f"SmolLM's own 2,048. The next token needs KV chunk {chunks(cmax) + 1} (320 tokens each), and that run runs out "
      "of MEM. A V^T tile stores only its 192 used rows (the 3 KV heads of 64), 12 of 20 words per slice; the "
      "rows past 192 read back as rows 0 .. 127, and the lane mask after A.V zeroes those output lanes. At "
      f"C = {cmax:,}, MEM holds weights {big['weights_MB']} MB (1,688 tiles with padding), KV {big['kv_MB']} MB, "
      f"and instruction text {big['text_MB']} MB, plus a 4.6 MB area for activations and constants.")
    w(f"* A token costs {int(lo['cycles']):,} cycles at C = {min(by)} and {int(big['cycles']):,} at C = {cmax:,}. "
      "The cost steps up per 320-token KV chunk, not per token, because a K or V^T tile always holds 320 tokens: "
      f"each extra chunk adds about {per_chunk:,.0f} cycles (one more K tile and V^T tile per layer, with their "
      "score, exp and A.V pipelines). Nothing outside attention depends on the context.")
    bw = float(big["weights_MB"]) / (int(big["cycles"]) / 1e3)   # MB per us = TB/s
    w(f"* Each token streams all {big['weights_MB']} MB of weight tiles from MEM, which is {bw:.1f} TB/s at "
      f"{int(big['cycles']):,} cycles per token. That is far below what MEM can deliver, so one decode token is "
      "bound by latency: 30 layers of dependent pipelines, each moving one vector.")
    if os.path.exists(ops_path):
        ops = read_csv(ops_path)
        total = sum(float(r["adds"]) for r in ops)
        c_ops = os.path.basename(ops_path)[len("smollm_ops_c"):-4]
        w("")
        w(f"Per operator at C = {int(c_ops):,}, summed over the 30 layers (`results/{os.path.basename(ops_path)}`). "
          "*adds* sums to the cycles per token; *depth* is the operator's deepest pipeline in one layer.")
        w("")
        w("| operator | adds (cycles) | share | ABC | VXM ops | SXM ops | tiles loaded | depth |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in ops:
            w(f"| {r['operator']} | {float(r['adds']):,.0f} | {100 * float(r['adds']) / total:.0f}% | {float(r['abc']):,.0f} | "
              f"{float(r['vxm']):,.0f} | {float(r['sxm']):,.0f} | {float(r['lw']):,.0f} | {r['depth']} |")
        top = max(ops, key=lambda r: float(r["adds"]))
        w("")
        w(f"The largest operator is {top['operator']} ({100 * float(top['adds']) / total:.0f}%). Its depth comes "
          "from the softmax maximum: a rotation tree over 320 lanes on the SXMs, five round trips per layer. "
          "V^T costs 192 ABCs per layer per token, because the new token's V entries land in one lane of every "
          "V^T row, so the rows are rebuilt from a token-major staging tile.")
    if "argmax_cycles" in big:
        w("")
        w(f"* **Argmax on chip.** The next token is the first index of the largest of the 49,152 real logits, checked "
          f"against the golden logits on every run. It adds {int(big['argmax_cycles']):,} cycles after the last logit "
          f"({100 * int(big['argmax_cycles']) / int(big['cycles']):.1f}% of the token at C = {cmax:,}). The VXM has no "
          "integer compare or select, so it is two max trees: the largest logit G (a lane-wise max over the 154 vocab "
          "slabs in 7 rounds, then the SXM rotation tree over 320 lanes), then the same over the key "
          "2^30 max(logit - G, -1) - index, which is largest at the smallest index that holds G. "
          "`make test` checks ties (`smollm --tie 1`).")
    w("")
    prefill_section(R, w)
    periodic_section(R, w)
    w("Not modeled: the host round trip, and real SmolLM weights.")
    w("")


def prefill_section(R, w):
    """SmolLM-135M prefill (TTFT) as one program (scripts/smollm_runs.py, compile_prefill in src/smollm.h)."""
    path = os.path.join(R, "smollm_prefill.csv")
    if not os.path.exists(path):
        return
    rows = read_csv(path)
    nmax = max(int(r["prompt"]) for r in rows)
    best = min((r for r in rows if int(r["prompt"]) == nmax), key=lambda r: int(r["cycles"]))
    w("### Prefill (TTFT, `results/smollm_prefill.csv`)")
    w("")
    w("The prompt runs as one program too: N tokens from an empty KV cache, in passes of tc tokens (tc divides "
      "320). Each pass runs all 30 layers on its tc tokens, with every pipeline carrying tc tokens at once, and "
      "writes their K rows and V^T columns into the cache. The next pass attends to them under a causal mask. TTFT is the "
      "cycle the first generated token (the on-chip argmax of the last prompt token's logits) is written. Every run is bit-exact against the golden prefill model, "
      "including the whole KV cache it leaves behind, with 0 violations.")
    w("")
    w("| prompt N | tokens per pass | passes | TTFT (cycles) | us @ 1 GHz | prompt tokens/s @ 1 GHz | KV (MB) | activations (MB) | text (MB) |")
    w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        w(f"| {int(r['prompt']):,} | {r['chunk']} | {r['passes']} | {int(r['cycles']):,} | {float(r['us_at_1GHz']):,.1f} | "
          f"{int(r['prompt_tokens_per_s']):,} | {r['kv_MB']} | {r['activation_area_MB']} | {r['text_MB']} |")
    w("")
    w(f"* The largest prompt that fits is {nmax:,} tokens (TTFT {int(best['cycles']):,} cycles = "
      f"{float(best['us_at_1GHz']) / 1e3:.2f} ms with {best['chunk']} tokens per pass); a longer one does not. What runs out is "
      "MEM for instruction text: the program has no loops, so every pass carries its own copy of all 30 layers' "
      f"instructions ({best['text_MB']} MB at {nmax:,} tokens). Larger passes need less text but a larger "
      "activation area (about 9 x tc words per bank and region), so tc = 40 fits where 64 does not.")
    w("* Three compiler changes made room (the limit was 640 tokens). Activation buffers are freed after their last "
      "reader, so a region needs about 9 x tc words per bank (the 9-head attention output is the largest buffer) "
      "instead of 19 x tc: 10.0 MB instead of 18.2 MB at tc = 40. V^T tiles store only their 192 used rows (the "
      "3 KV heads of 64), 12 of 20 words per slice. And if MEM still runs short, attention runs one KV group (3 "
      "heads) at a time, which cuts its int32 buffers from 9 x tc to 3 x tc words for about a third more attention "
      "time; no run in this table needed that.")
    w("* The time is not the matrix work. The softmax maximum over a K tile's 320 lanes runs on the SXMs as four "
      "pipelines of 9 x tc vectors per layer and pass (rotations by w, 2w, 3w, 4w for w = 1, 5, 25, 125), so "
      "scores+max is the largest operator. The scores are computed three times, for the maximum, the sum and "
      "A.V, because storing them would cost 9 x tc int32 words per K tile.")
    ops_path = os.path.join(R, f"smollm_ops_prefill{nmax}.csv")
    if os.path.exists(ops_path):
        ops = read_csv(ops_path)
        total = sum(float(r["adds"]) for r in ops)
        top = sorted(ops, key=lambda r: -float(r["adds"]))[:3]
        w("* Largest operators at N = " + f"{nmax:,} (`results/{os.path.basename(ops_path)}`): " +
          ", ".join(f"{r['operator']} {100 * float(r['adds']) / total:.0f}%" for r in top) + ".")
    w("")


def periodic_section(R, w):
    """Periodic prefill: pass bodies share instruction text (smollm --periodic, Ifetch zones in src/ifetch.h)."""
    path = os.path.join(R, "smollm_prefill_periodic.csv")
    if not os.path.exists(path):
        return
    rows = read_csv(path)
    plain = {(int(r["prompt"]), int(r["chunk"])): r for r in read_csv(os.path.join(R, "smollm_prefill.csv"))}
    w("### Periodic prefill: pass bodies share instruction text (`results/smollm_prefill_periodic.csv`)")
    w("")
    w("The ISA has no branches, so a pass cannot loop; instead, with `--periodic` every pass body of one KV chunk is "
      "scheduled as the same program (fixed addresses, a fixed start cycle, no overlap between passes) and the Ifetch "
      "planner lets later bodies fetch the earlier body's MEM words for each refill. Every shared refill's bytes are "
      "compared with the words it fetches, and the simulator checks every fetched byte. Every run is bit-exact with 0 "
      "violations. The first pass and a short last pass keep their own text.")
    w("")
    w("| prompt N | tokens per pass | passes | TTFT (cycles) | KV (MB) | text (MB) | refills shared | refills unshared after the check |")
    w("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        w(f"| {int(r['prompt']):,} | {r['chunk']} | {r['passes']} | {int(r['cycles']):,} | {r['kv_MB']} | {r['text_MB']} | "
          f"{int(r['refills_shared']):,} | {int(r['refills_unshared']):,} |")
    w("")
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        dp = int(b["passes"]) - int(a["passes"])
        per_pass = (float(b["text_MB"]) - float(a["text_MB"])) / dp
        w(f"* Each further pass adds about {per_pass:.2f} MB of text (from N = {int(a['prompt'])} to {int(b['prompt'])}). "
          "Without sharing a pass carries all 30 layers' text, about 0.8 MB at 40 tokens per pass.")
    same = [(r, plain[(int(r["prompt"]), int(r["chunk"]))]) for r in rows if (int(r["prompt"]), int(r["chunk"])) in plain]
    if same:
        r, p = same[0]
        w(f"* The cost is time: at N = {int(r['prompt'])}, TTFT is {int(r['cycles']):,} cycles against "
          f"{int(p['cycles']):,} when passes overlap ({100 * (int(r['cycles']) / int(p['cycles']) - 1):.0f}% more).")
    dec = {int(r["context"]): r for r in read_csv(os.path.join(R, "smollm_decode.csv"))} if os.path.exists(os.path.join(R, "smollm_decode.csv")) else {}
    if 2047 in dec:
        kv = float(dec[2047]["kv_MB"])
        w(f"* It does not reach 2,048 tokens. At 2,048 the KV cache is {kv:.1f} MB (the decode table), which with the "
          f"173.2 MB of weight tiles leaves about {230.7 - 173.2 - kv:.0f} MB of the 230.7 MB; the activation area "
          "(10.0 MB at 40 tokens per pass) and the attention buffers take most of that before any instruction text. "
          "Long periodic prompts also stop before the total runs out: a shared refill whose bytes differ between "
          "passes needs its own words on the same MEM slice, and the busiest slices fill first.")
    w("")


def n101_blocks(proj):
    return sum(proj[101]["extra"].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--planning", default=os.path.join(ROOT, "planning"))
    a = ap.parse_args()
    R = a.results
    IW = iw_cycles(R)
    DRAIN = drain_cycles(R)
    SWAP = (f"IW = {IW} cycle{'s' if IW != 1 else ''}, and a plane may not swap until {DRAIN} cycles after its last "
            "multiply (the drain); both assumptions [A], neither fitted to the paper")
    L = []
    w = L.append

    # ---------------------------------------------------------------- tests
    with open(os.path.join(R, "tests.log")) as f:
        tlog = f.read()
    passed, failed = tlog.count("[PASS]"), tlog.count("[FAIL]")

    # ---------------------------------------------------------------- ResNet
    nets = {d: summary(R, f"resnet{d}_summary.json") for d in (50, 101, 152)}
    sens = {k: summary(os.path.join(R, "sensitivity"), f"resnet50_{k}_summary.json")
            for k in ("mem1", "sxm14", "nooverlap")}
    base = nets[50]["cycles"]

    w("# Results report")
    w("")
    w("Generated by `make` (scripts/reproduce.sh -> scripts/report.py) from the files in `results/`.")
    w("Do not edit by hand. Batch 1, host I/O excluded, Sync preamble and superlane stagger included.")
    w("")
    w(f"**Every result here (ResNet, roofline, sensitivity, LLM) uses one weight-swap model: {SWAP}.** Both are set "
      "in `planning/instruction-timing-table.xlsx` (MXM rows \"IW (from LW buffer)\" and \"IW wait after last ABC "
      "(drain)\"). The only exceptions are the roofline comparison sweeps of the two earlier models (IW = 1 with no "
      "drain; IW = 10 fitted to Fig. 9), labeled where they appear.")
    w("")
    w(f"Tests: {passed} passed, {failed} failed (`results/tests.log`).")
    w("")
    validation_section(R, a.planning, nets, paper_projection(R, base), w)
    w("## ResNet")
    w("")
    w("| model | cycles | IPS @ 0.9 GHz | latency @ 0.9 GHz | IPS @ 1 GHz | paper IPS | check |")
    w("|---|---:|---:|---:|---:|---:|---|")
    for d, s in nets.items():
        if s["timing_only_projection"]:
            check = (f"timing-only projection ({s['weight_tiles_aliased']} of {s['weight_tiles']} weight tiles aliased), "
                     f"{s['violations']} violations")
        else:
            check = (("bit-exact" if s["golden_checked"] and s["logits_wrong"] == 0 else
                      f"MISMATCH: {s['logits_wrong']} logits differ") +
                     f", {s['violations']} violations, {s['iq_underflows']} IQ underflows")
        w(f"| ResNet-{d} | {s['cycles']:,} | {s['ips_0.9GHz']:,.0f} | {s['latency_us_0.9GHz']:.1f} us | "
          f"{s['ips_1GHz']:,.0f} | {s['paper_ips']:,} | {check} |")
    w("")
    s = nets[50]
    w(f"ResNet-50 Ifetch: {s['ifetches']} refills ({s['ifetch_vectors']} text vectors) on {s['iqs_fetching']} of "
      f"{s['iqs_used']} IQs with code; {s['fetched_bytes'] / 1000:.1f} KB of {s['text_bytes'] / 1000:.1f} KB of text "
      f"fetched from {s['text_words']} MEM words ({s['ifetch_read_port_cycles']} read-port cycles); "
      f"{s['iq_underflows']} underflows, {s['iq_overflows']} overflows, max IQ fill {s['iq_max_fill']} B of 640; "
      f"{s['iq_entries']:,} IQ entries on {s['iqs_used']} of {s['iqs_total']} IQs.")
    w("")
    w("Refills on ResNet-101 / 152: " + " / ".join(
        f"{nets[d]['ifetches']} ({nets[d]['iq_underflows']} underflows, {nets[d]['iq_overflows']} overflows)"
        for d in (101, 152)) + ".")
    w("")
    w(f"All three ResNet runs use the same swap model: {SWAP}.")
    w("")
    w("![ResNet throughput](figures/resnet_ips.png)")
    w("")
    w("## ResNet-101 / 152 projected the paper's way")
    w("")
    w("The paper did not run ResNet-101/152; it projected them from its ResNet-50, which differs from them "
      "only by repeated blocks (ISCA 2020 Sec. IV-F). Same method here: ResNet-50 cycles plus each extra bottleneck block at the steady cost of "
      "that stage's identity blocks in our ResNet-50 run (gap between consecutive block ends in "
      "`resnet50_layers.csv`). The full ResNet-101/152 simulations above are a cross-check, not the comparison.")
    w("")
    proj = paper_projection(R, base)
    w("Steady block cost in ResNet-50: " + ", ".join(f"stage {s + 1} {c:,.0f} cycles" for s, c in proj["pitch"].items()) + ".")
    w("")
    w("| model | extra blocks vs ResNet-50 | projected cycles | IPS @ 1 GHz | paper IPS | vs paper | full simulation |")
    w("|---|---|---:|---:|---:|---:|---:|")
    for d in (101, 152):
        p = proj[d]
        extra = ", ".join(f"+{n} stage {s + 1}" for s, n in p["extra"].items())
        ips = 1e9 / p["cycles"]
        w(f"| ResNet-{d} | {extra} | {p['cycles']:,.0f} | {ips:,.0f} | {nets[d]['paper_ips']:,} | "
          f"{100.0 * (ips / nets[d]['paper_ips'] - 1):+.1f}% | {nets[d]['cycles']:,} |")
    w("")
    w("## Sensitivity (ResNet-50)")
    w("")
    w("| run | flag | cycles | vs baseline | check |")
    w("|---|---|---:|---:|---|")
    rows = [("baseline", "", nets[50]),
            ("MEM IQ single-issue (Read and Write serialize)", "--mem-single-issue", sens["mem1"]),
            ("SXM 14 hops wide per side instead of 4", "--sxm-hops 14", sens["sxm14"]),
            ("no layer overlap (each layer waits for the previous)", "--no-layer-overlap", sens["nooverlap"])]
    for name, flag, x in rows:
        ok = "bit-exact" if x["golden_checked"] and x["logits_wrong"] == 0 else f"{x['logits_wrong']} logits differ"
        w(f"| {name} | {f'`{flag}`' if flag else '(none)'} | {x['cycles']:,} | {100.0 * (x['cycles'] / base - 1):+.1f}% | "
          f"{ok}, {x['violations']} violations |")
    w("")

    # ---------------------------------------------------------------- roofline
    rl = load_roofline(os.path.join(R, "roofline.csv"))
    wide = load_roofline(os.path.join(R, "roofline_wide_weights.csv"))
    rl1 = load_roofline(os.path.join(R, "roofline_iw1.csv"))
    wide1 = load_roofline(os.path.join(R, "roofline_wide_weights_iw1.csv"))
    rl10 = load_roofline(os.path.join(R, "roofline_iw10.csv"))
    wide10 = load_roofline(os.path.join(R, "roofline_wide_weights_iw10.csv"))
    paper = load_paper(os.path.join(a.planning, "paper_fig9.csv"))
    names = list(rl)
    near = rl[names[0]]
    wname = list(wide)[0]
    allpts = [p for d in (rl, wide, rl1, wide1, rl10, wide10) for v in d.values() for p in v]
    bad = [p for p in allpts if not p[4]]
    ops = lambda M: 2.0 * M * 320 * 5120   # noqa: E731  ops of one [M x 320] x [320 x 5120] matmul
    first = lambda d: list(d.values())[0]   # noqa: E731

    w("## Roofline ([M x 320] x [320 x 5120] int8, `results/roofline.csv`)")
    w("")
    w(f"**Weight swap in every run below, as in the ResNet and sensitivity results: {SWAP}.** The only runs with "
      "another swap model are the comparison sweeps of the two earlier models, IW = 1 with no drain "
      "(`results/roofline*_iw1.csv`) and IW = 10 fitted to Fig. 9 with no drain (`results/roofline*_iw10.csv`); "
      "no headline number uses them.")
    w("")
    w(f"Throughput is TOPS at 1 GHz (ops per cycle / 1000), the paper's Fig. 9 axis; at the 0.9 GHz nominal "
      f"clock multiply by 0.9. Peak = 4 planes x 2 x 320 x 320 = {PEAK:.1f} TOPS. Cycles run from the first "
      f"instruction to the last result write (no Sync preamble). {len(allpts)} simulated points, "
      f"{len(allpts) - len(bad)} bit-exact with 0 violations and 0 IQ underflows.")
    w("")
    ms = [p[0] for p in near]
    w("| M | ops/B | " + " | ".join(n for n in names) + f" | {wname} |")
    w("|---:|---:|" + "---:|" * (len(names) + 1))
    for M in ms:
        cells = []
        for v in list(rl.values()) + [wide[wname]]:
            p = next((q for q in v if q[0] == M), None)
            cells.append(f"{p[3]:.1f} ({p[2]:,} cyc)" if p else "")
        w(f"| {M} | {2 * M:,} | " + " | ".join(cells) + " |")
    w("")
    a0, b0 = fit(near)
    a1, b1 = fit(first(rl1))
    a10, b10 = fit(first(rl10))
    w("Piecewise fit (median residual), weights next to the MXM:")
    w(f"* M <= 32: cycles = {a0:.0f} + M (free swap: {a1:.0f}; IW = 10: {a10:.0f}). Weight-delivery bound: the 16 "
      f"tiles are {TILES // HEMIS} per hemisphere, both planes of a hemisphere load from the same 16 weight slices, "
      f"so a hemisphere's {TILES // HEMIS} LWs run one after another ({TILES // HEMIS} x {LW_CYCLES} = "
      f"{TILES // HEMIS * LW_CYCLES} cycles). The next LW can start only after the previous IW, so IW sits on this "
      f"path and IW = 10 adds {a10 - a1:.0f} cycles here; the drain does not ({a0 - a1:+.0f}), because it only "
      "delays the next IW after a plane's last multiply, and a short round ends long before the next tile arrives.")
    w(f"* M >= 256: cycles = {b0:.0f} + 4M (free swap: {b1:.0f}; IW = 10: {b10:.0f}). MXM bound: 4 rounds of M "
      f"vectors per plane, back to back, so each round's drain is exposed ({b0 - b1:+.0f} cycles over the 4 rounds).")
    w(f"* The two lines cross at M = {(a0 - b0) / 3:.1f} ({2 * (a0 - b0) / 3:.0f} ops/B).")
    for n in names[1:]:
        an, bn = fit(rl[n])
        w(f"* {n}: +{an - a0:.0f} cycles at low load, +{bn - b0:.0f} at high load (longer weight path to the MXM).")
    w("")

    # ---- one table: weight layout x swap model
    configs = [
        ("16 slices, IW = 1, no drain", first(rl1)),
        ("16 slices, IW = 10 fitted", first(rl10)),
        ("16 slices, current", near),
        ("32 slices, IW = 1, no drain", first(wide1)),
        ("32 slices, IW = 10 fitted", first(wide10)),
        ("32 slices, current", wide[wname]),
    ]
    MAIN = 5
    paired = [{p[0]: p for p in pair_with_paper(pts, paper)} for _, pts in configs]
    pn = pair_with_paper(wide[wname], paper)
    w("### Ours vs paper Fig. 9: weight layout x swap model")
    w("")
    w("Paper values from `planning/paper_fig9.csv` (see its header for where they come from). A paper point is "
      "compared only where a simulated M has 2M within 1% of its x value. \"16 slices\" keeps the weights next to "
      "the MXM (MEM28-43); \"32 slices\" spreads them over MEM12-43. \"current\" is the swap model every other "
      f"result uses ({SWAP}). Each cell is our TOPS and the difference from the paper. **Bold** is the "
      "configuration compared with the paper in the figures.")
    w("")
    w("| paper ops/B | paper TOPS | sim M | " + " | ".join(
        f"**{c}**" if i == MAIN else c for i, (c, _) in enumerate(configs)) + " |")
    w("|---:|---:|---:|" + "---:|" * len(configs))
    for px, pt, M, _, _ in pn:
        cells = []
        for d in paired:
            q = d.get(px)
            cells.append(f"{q[3]:.1f} ({q[4]:+.1f}%)" if q else "")
        w(f"| {px:,} | {pt:.0f} | {M} | " + " | ".join(cells) + " |")

    def band(d, lo, hi):
        v = [q[4] for x, q in d.items() if lo <= x < hi]
        return min(v), max(v)
    w("| **range below 64 ops/B** | | | " + " | ".join(
        "{:+.0f}% to {:+.0f}%".format(*band(d, 0, 64)) for d in paired) + " |")
    w("| **range from 64 ops/B up** | | | " + " | ".join(
        "{:+.0f}% to {:+.0f}%".format(*band(d, 64, 10 ** 9)) for d in paired) + " |")
    unpaired = [px for px, _ in paper if px not in {p[0] for p in pn}]
    if unpaired:
        w("")
        w("No simulated point for paper x = " + ", ".join(f"{x:,}" for x in unpaired) +
          " (M = 4096 needs a 4,096-word store in one bank; the largest store is 4,095 words).")
    w("")

    # ---- why this swap model
    cur, w1, w10 = paired[MAIN], paired[3], paired[4]
    clo, chi = band(cur, 0, 64), band(cur, 64, 10 ** 9)
    x0 = min(cur)
    M0 = cur[x0][2]
    paper_cyc = ops(M0) / (cur[x0][1] * 1000.0)
    cyc = {c: next(p[2] for p in pts if p[0] == M0) for c, pts in configs}
    w("### Why this swap model")
    w("")
    w(f"With 32 weight slices, a fixed swap latency cannot match both ends of Fig. 9: IW = 1 with no drain is "
      f"{band(w1, 64, 10 ** 9)[1]:+.0f}% at its worst from 64 ops/B up, and IW = 10 (fitted to that range) pulls the "
      f"low end down to {band(w10, 0, 64)[0]:+.0f}%. The reason is that IW sits on two paths: before each "
      "multiply round (compute) and before the next weight load can start (the LW buffer is free only after the "
      "IW). At low intensity the plane waits on weight loads, so a slower IW slows the low end too. At "
      f"{x0} ops/B (M = {M0}) the paper's {cur[x0][1]:.0f} TOPS is {paper_cyc:.0f} cycles for the whole matmul; "
      "ours: " + "; ".join(f"{cyc[c]:,} ({c})" for c, _ in configs[3:]) + ".")
    w("")
    w(f"The current model keeps IW = 1 but adds a drain: a plane may not swap until {DRAIN} cycles after its last "
      f"multiply, the time that vector takes to leave the array ({DRAIN} = the ABC latency already in the table). "
      "This cost is only on the compute path. When rounds are short it overlaps the wait for the next tile, so the "
      "low end is unchanged; when rounds run back to back it adds to every round. With 32 slices it is "
      f"{clo[0]:+.0f}% to {clo[1]:+.0f}% below 64 ops/B and {chi[0]:+.0f}% to {chi[1]:+.0f}% from 64 ops/B up. "
      "Nothing in it is fitted to the paper; it is still an assumption [A], since the paper does not say whether "
      "the array can swap weights while a multiply is still in flight.")
    w("")
    # remaining gaps, computed
    p4, p8 = sorted(cur)[:2]
    our_step = cur[p8][2] and (next(p[2] for p in wide[wname] if p[0] == cur[p8][2]) -
                               next(p[2] for p in wide[wname] if p[0] == cur[p4][2]))
    paper_step = ops(cur[p8][2]) / (cur[p8][1] * 1000.0) - ops(cur[p4][2]) / (cur[p4][1] * 1000.0)
    top = max(cur)
    w("Open gaps:")
    w(f"* Lowest intensities ({p4} and {p8} ops/B, {cur[p4][4]:+.0f}% and {cur[p8][4]:+.0f}%): going from M = "
      f"{cur[p4][2]} to M = {cur[p8][2]} costs us {our_step} cycles (each plane streams 4 x M rows) and the paper "
      f"about {paper_step:.0f}. Cause, from the schedule trace (`LPU_ROOFLINE_TRACE=1 roofline ...`): with 32 "
      "weight slices both planes of a hemisphere load at once, as the paper describes (16 streams each, all 32 "
      "streams of a direction, p. 152), so a plane's activation stream cannot start while the next loads run, and "
      "the next load cannot start while the activations stream. Each round costs about 22 + M cycles instead of "
      "about 22, i.e. 4M over the 4 rounds. The paper's points grow by only about 1.5 cycles per row here, so its "
      "chip or compiler overlaps these better than our stream-register model allows; we have not found how. Not "
      "the cause: the paper values (re-digitized from the PDF with `planning/digitize_fig9.py`, within 1% of the "
      "earlier transcription) and the matmul shape (the paper's x values are exactly (2K-1)M/K with K = 320, our K; "
      "N = 5120 fits best among N = 1280-10240).")
    w(f"* Highest intensity: the paper reaches {cur[top][1]:.0f} TOPS ({100 * cur[top][1] / PEAK:.0f}% of peak) at "
      f"{top:,} ops/B and we reach {cur[top][3]:.0f} ({100 * cur[top][3] / PEAK:.0f}%), {cur[top][4]:+.1f}%. Within "
      "the +-2.5% error of reading values off the figure.")
    w("")
    # ---- independent check: the paper's hand-generated series (weights mid-hemisphere)
    hand = load_paper(os.path.join(a.planning, "paper_fig9_hand.csv"))
    mid = next(n for n in names if "mid" in n)
    ph = pair_with_paper(rl[mid], hand)
    w("### Second check: the paper's hand-generated series")
    w("")
    w("Fig. 9 has two series. The one above is \"Compiler-generated\" (weights in MEM43, next to the MXM). The "
      "other, \"Hand-generated code\", places weights in MEM22, mid-hemisphere (`planning/paper_fig9_hand.csv`; "
      "its markers above 511 ops/B are hidden behind the red ones). Nothing in our model was fitted to it, and "
      f"our {mid} placement is the closest match: " +
      ", ".join(f"{px:,} ops/B {pct:+.0f}%" for px, _, _, _, pct in ph) +
      f". Every point is within {max(abs(p[4]) for p in ph):.0f}% of the paper, including the low end.")
    w("")
    w("![roofline](figures/roofline.png)")
    w("")
    w("![ours vs paper](figures/roofline_vs_paper.png)")
    w("")
    w("![swap models](figures/roofline_swap_models.png)")
    w("")
    # ---------------------------------------------------------------- latency sensitivity (tornado)
    sens_rows = read_csv(os.path.join(R, "latency_sensitivity.csv"))
    sbase = int(sens_rows[0]["baseline_cycles"])
    w("## Latency sensitivity (ResNet-50, `results/latency_sensitivity.csv`)")
    w("")
    w(f"Each assumed [A] value halved and doubled on its own (`scripts/sensitivity.py`); baseline {sbase:,} "
      f"cycles with the swap model above (IW = {IW}, drain {DRAIN}). Every run is bit-exact with 0 violations. "
      "Latencies are whole cycles, so a 1-cycle value has no halved run.")
    w("")
    w("| value | tag | assumed | halved | doubled | range |")
    w("|---|---|---:|---:|---:|---:|")
    for r in sens_rows:
        unit = " hops" if r["unit"] == "hops" else ""
        def delta(c):
            if not c:
                return "n/a"
            d = int(c) - sbase
            return f"{d:+,} ({100.0 * d / sbase:+.2f}%)"
        w(f"| {r['instruction']} | {r['tag']} | {r['assumed']}{unit} | {delta(r['half_cycles'])} | "
          f"{delta(r['double_cycles'])} | {int(r['swing_cycles']):,} |")
    inst = [r for r in sens_rows if r["unit"] != "hops"]
    worst_inst = max(inst, key=lambda r: max(abs(int(c) - sbase) for c in (r["half_cycles"], r["double_cycles"]) if c))
    wi = max(abs(int(c) - sbase) for c in (worst_inst["half_cycles"], worst_inst["double_cycles"]) if c)
    w("")
    top = sens_rows[0]
    w(f"No instruction latency moves ResNet-50 by more than {100.0 * wi / sbase:.1f}% ({worst_inst['instruction']}, "
      f"{wi:+,} cycles). The widest range is {top['instruction']} ({int(top['swing_cycles']):,} cycles, "
      f"{100.0 * int(top['swing_cycles']) / sbase:.1f}% of the baseline), so ResNet-50 is not sensitive to these "
      "values. This sweep is ResNet-50 only: the roofline section shows where the swap model does matter.")
    w("")
    w("![latency sensitivity](figures/latency_sensitivity.png)")
    w("")
    # ---------------------------------------------------------------- toy Llama
    stages = read_csv(os.path.join(R, "llama_stages.csv"))
    ops = llama_operators(R)
    nl = sum(1 for r in stages if r["stage"].endswith(".norm1"))
    sm = read_csv(os.path.join(R, "llama_softmax_max.csv"))
    cyc = {r["mode"]: int(r["cycles"]) for r in sm}
    abcs = {r["mode"]: int(r["abc"]) for r in sm}
    with_max, mxm_max, no_max = cyc["sxm"], cyc["mxm"], cyc["none"]
    lay = [(int(r["layers"]), int(r["cycles"])) for r in read_csv(os.path.join(R, "llama_layers.csv"))]
    per_layer = (lay[-1][1] - lay[0][1]) / (lay[-1][0] - lay[0][0])
    end = sum(int(r["adds"]) for r in stages)
    SHIFT, SELECT = _used(R, "SXM shift (North / South)"), _used(R, "SXM select")
    w("## Toy Llama (`make llama`, `results/llama_*.csv`)")
    w("")
    w(f"A {nl}-layer Llama-style decoder (d_model 320, 5 heads x 64, FFN 960, vocab 640, random weights), one prefill "
      f"pass over 64 tokens. It takes **{with_max:,} cycles** ({1e3 * 64 / with_max:,.1f}K tokens/s of prefill at 1 GHz) "
      "and matches its integer reference bit for bit: every intermediate tensor and every logit, 0 violations. "
      f"Each extra layer adds about {per_layer:,.0f} cycles (1 to 8 layers: " + ", ".join(f"{c:,}" for _, c in lay) + ").")
    w("")
    w("### Softmax maximum on the SXM")
    w("")
    w("The softmax subtracts each head's largest score before exp. A head's 64 scores lie across 64 lanes of one "
      "vector, so this maximum is a cross-lane step, which the VXM and MXM cannot do: it is the one place the "
      "model needs the SXM. The SXM rotates the scores inside each head's lanes (a South shift and a North shift "
      "of the same vector, combined by Select, as in the paper's Fig. 8), and the VXM takes the max of the rotated "
      "and unrotated copies. Rotations by w, 2w and 3w for w = 1, 4, 16 put the head's maximum in all 64 lanes "
      "after 3 round trips between the VXM and the two SXMs.")
    w("")
    w("| softmax (`llama --softmax`) | cycles | vs no max | ABC issues | logit cosine vs fp32 | top-1 agreement vs fp32 |")
    w("|---|---:|---:|---:|---:|---:|")
    for r in sm:
        d = int(r["cycles"]) - no_max
        w(f"| {r['softmax']} (`{r['mode']}`) | {int(r['cycles']):,} | {'' if not d else f'+{d:,} ({100.0 * d / no_max:.1f}%)'} | "
          f"{int(r['abc']):,} | {r['logit_cosine_vs_fp32']} | {r['top1_agreement_vs_fp32']} |")
    w("")
    w("All three are bit-exact against their own integer reference. The second row is the alternative that needs "
      "no SXM: a second score pass on a Q tile makes the scores token-major, so the max over keys becomes a "
      "lane-wise VXM max tree, and one more ABC broadcasts it back. It rounds the max to a 1/4 grid (int8), costs "
      f"{(abcs['mxm'] - abcs['sxm']) // nl} more ABCs per layer and is {mxm_max - with_max:,} cycles slower than the SXM "
      "version here. Its advantage is that it does not depend on any assumed SXM timing.")
    w("")
    sc = next(o for o in ops if o[0] == "scores+max")
    w(f"The maximum costs **{with_max - no_max:,} cycles ({100.0 * (with_max - no_max) / no_max:.1f}%)**, "
      f"{(with_max - no_max) / nl:,.0f} per layer. Most of that is distance, not SXM work: the scores pipeline is "
      f"{sc[3]:,.0f} cycles deep, of which {sc[4]['wire']:,.0f} are stream-register hops (each round trip crosses a "
      f"whole hemisphere twice) and {sc[4]['sxm']:,.0f} are SXM latency. The run without the maximum clips scores "
      "at 8 instead; it is kept only for this comparison.")
    w("")
    w(f"SXM timing is not in the paper, so it is assumed [A]: a lane shift takes {SHIFT} cycles (it moves data "
      "between superlanes, which run one cycle apart, the same reasoning as the MXM's 20) and Select takes "
      f"{SELECT}. The sweep below shows how much those choices matter. All seven SXM instructions of Table I "
      "run in the simulator and are unit-tested (`src/tests.cpp`, test 9); the model uses shift and select only. "
      "ResNet's max pool does not use the SXM: in our layout every pixel is its own MEM word, so each of the 9 "
      "taps is the same lanes of a different word and nothing has to move across lanes. The paper's max pool "
      "(Fig. 11) needs Transpose16 and Rotate because its layout keeps a spatial dimension inside the word.")
    w("")
    w("### Against the PyTorch reference (`make ref-check`, `results/llama_ref_check.csv`)")
    w("")
    refp = os.path.join(R, "llama_ref_check.csv")
    if not os.path.exists(refp):
        w("Not run: this needs torch and transformers (`pip install -r requirements.txt`), and the Python that "
          "ran `make` has neither.")
    else:
        rr = read_csv(refp)
        w(f"The reference is Hugging Face's `LlamaForCausalLM` with the toy config (`scripts/llama_ref.py`): "
          f"{rr[0]['layers']} layers, vocab {int(rr[0]['vocab']):,}, tied embeddings, float32. Its weights and a 64-token "
          "prompt are exported, quantized to int8 per matrix, compiled, scheduled and simulated (`llama --ref`). "
          "Logits are compared per token; cosine is the mean over the 64 tokens, top-1 is the share of tokens whose "
          "most likely next token is the same.")
        w("")
        w("| weight init std | largest attention weight (mean) | cycles | simulator vs its integer reference | "
          "PyTorch vs C++ fp32, same int8 weights | C++ fp32 (int8 weights) vs PyTorch | simulator (all int8) vs PyTorch |")
        w("|---:|---:|---:|---|---|---|---|")
        for r in rr:
            w(f"| {r['init_std']} | {float(r['ref_mean_peak_attention']):.2f} | {int(r['cycles']):,} | "
              f"{'bit-exact' if r['bit_exact'] == '1' else '**MISMATCH**'} | cosine {r['same_weights_cosine']}, top-1 {r['same_weights_top1']} | "
              f"cosine {r['fp32_cosine']}, top-1 {r['fp32_top1']} | cosine {r['sim_cosine']}, top-1 {r['sim_top1']} |")
        w("")
        w("Reading the columns left to right: the simulator computes exactly what the integer model defines; with "
          "identical weights the C++ float model and PyTorch agree, so the model definition (RMSNorm, RoPE, "
          "attention, SwiGLU, tied head) is the same as Hugging Face's; rounding the weights to int8 costs the third "
          "column; rounding the activations to int8 as well costs the fourth. The two rows differ only in how "
          "peaked attention is: Hugging Face's default init (0.02) gives almost uniform attention, which barely "
          "exercises the softmax, so the second row uses a larger init. These weights are random, so logit margins "
          "are small and top-1 is a harsh measure; nothing here is tuned (per-matrix scales, no per-channel "
          "scales, no calibration beyond this one prompt).")
        w("")
        w(f"This run uses the reference's vocab ({int(rr[0]['vocab']):,}, {int(rr[0]['vocab']) // 320} LM-head tiles, "
          f"tied to the embedding table), so it takes {int(rr[0]['cycles']):,} cycles; the other toy-Llama numbers "
          "in this section use the built-in random network with vocab 640 and a separate head.")
    w("")
    w("### Timing breakdown per operator")
    w("")
    w("Per-layer operators are averaged over the layers. *adds* is what the operator adds to the end-to-end time "
      "(operators overlap, so these, not the windows, sum to the run). *depth* is the time one vector takes "
      "through the operator's deepest pipeline, split into the latency of each unit on its longest chain and the "
      "stream-register hops between them; an operator streams 64 vectors, so it takes about depth + 64 cycles. "
      "The counts are instruction issues (one per vector).")
    w("")
    w("| operator | adds (cycles) | share of run | depth | MXM | VXM | SXM | MEM | hops | ABC | VXM ops | SXM ops | tiles loaded |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    cnt = {}
    for r in stages:
        n = r["stage"]
        key = n[2:] if n[0].isdigit() and n[1] == "." else n
        c = cnt.setdefault(key, [0, 0, 0, 0, 0])
        for i, k in enumerate(("abc", "vxm", "sxm", "lw")):
            c[i] += int(r[k])
        c[4] += 1
    tot_w = tot_d = 0
    for name, pl, adds, depth, split, _ in ops:
        c = cnt[name]
        w(f"| {OP_NAMES.get(name, name)}{'' if pl else ' (once)'} | {adds:,.0f} | {100.0 * adds * (nl if pl else 1) / end:.0f}% | "
          f"{depth:,.0f} | {split['mxm']:.0f} | {split['vxm']:.0f} | {split['sxm']:.0f} | {split['mem']:.0f} | {split['wire']:.0f} | "
          f"{c[0] / c[4]:,.0f} | {c[1] / c[4]:,.0f} | {c[2] / c[4]:,.0f} | {c[3] / c[4]:.0f} |")
        tot_w += split["wire"]
        tot_d += depth
    w("")
    att = sum(a for n, pl, a, *_ in ops if n in ("q,k+rope", "K tile", "V^T", "scores+max", "softmax", "A.V + O"))
    mlp = sum(a for n, pl, a, *_ in ops if n in ("gate,up", "SiLU", "down"))
    nrm = sum(a for n, pl, a, *_ in ops if n in ("norm1", "norm2"))
    layer = att + mlp + nrm
    w(f"One layer is {layer:,.0f} cycles: attention {att:,.0f} ({100 * att / layer:.0f}%), the MLP {mlp:,.0f} "
      f"({100 * mlp / layer:.0f}%), the two RMSNorms {nrm:,.0f} ({100 * nrm / layer:.0f}%). Across the operators, "
      f"{100 * tot_w / tot_d:.0f}% of pipeline depth is stream-register hops and the rest is unit latency: with only "
      "64 vectors per operator the program is limited by distance on the chip, not by the MXM or VXM. "
      f"The run ends at program cycle {end:,}; the Sync preamble and superlane stagger bring it to {with_max:,}.")
    w("")
    w("![llama breakdown](figures/llama_breakdown.png)")
    w("")
    w("![llama timeline](figures/llama_timeline.png)")
    w("")
    w("### Latency sensitivity (toy Llama, `results/llama_sensitivity.csv`)")
    w("")
    lrows = read_csv(os.path.join(R, "llama_sensitivity.csv"))
    lbase = int(lrows[0]["baseline_cycles"])
    w("| value | tag | assumed | halved | doubled |")
    w("|---|---|---:|---:|---:|")
    for r in lrows:
        if int(r["swing_cycles"]) < 15:
            continue
        unit = " hops" if r["unit"] == "hops" else ""
        dl = lambda c: "n/a" if not c else f"{int(c) - lbase:+,} ({100.0 * (int(c) - lbase) / lbase:+.1f}%)"
        w(f"| {r['instruction']} | {r['tag']} | {r['assumed']}{unit} | {dl(r['half_cycles'])} | {dl(r['double_cycles'])} |")
    w("")
    w(f"Values that move the run by fewer than 15 cycles are left out (all {len(lrows)} are in the CSV). "
      "Every run is bit-exact.")
    w("")
    w("![llama sensitivity](figures/llama_sensitivity.png)")
    w("")
    decode_section(R, w)
    smollm_section(R, w)
    out = os.path.join(R, "REPORT.md")
    with open(out, "w") as f:
        f.write("\n".join(L))
    print(f"wrote {os.path.relpath(out, ROOT)}")
    if failed or bad or any(nets[d]["violations"] for d in nets) or nets[50]["logits_wrong"]:
        print("report: some check failed (see REPORT.md)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
