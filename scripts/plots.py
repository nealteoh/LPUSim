#!/usr/bin/env python3
"""Figures from the CSVs the simulator writes. Every plotted "ours" value is a simulated point.

    python3 scripts/plots.py [--results results] [--planning planning]

Writes
  results/figures/roofline.png           roofline: three weight placements, log-log like the paper's Fig. 9
  results/figures/roofline_vs_paper.png  paper vs ours vs the 32-slice experiment, at the paper's intensities
  results/figures/latency_sensitivity.png  tornado chart: each [A] latency halved and doubled (ResNet-50)
  results/figures/llama_{timeline,breakdown,layers,sensitivity}.png  toy Llama (scripts/llama_runs.py)
from
  results/roofline.csv               three weight placements (src/roofline.cpp)
  results/roofline_wide_weights.csv  weights spread over 32 slices per hemisphere (with the same IW)
  results/latency_used.csv           the latencies the runs used (for the IW label on every figure)
  planning/paper_fig9.csv            paper reference points (not simulated; see the file header)
  results/latency_sensitivity.csv    latency sweep (scripts/sensitivity.py)

The loaders and the roof constants are also used by scripts/report.py.
"""
import argparse
import math
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reference categorical palette (light mode). Slots 1-3 = the three placements, slot 7 = the
# experiment (a different entity, so it never reuses a placement's color). Neutral inks for the rest.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
EXPERIMENT = "#6250d6"
SURFACE, INK, INK2, MUTED, GRID, PAPER = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1", "#8a8985"

CLOCK_GHZ = 1.0      # TOPS = ops per cycle / 1000 at 1 GHz (the paper's Fig. 9 axis)
NOMINAL_GHZ = 0.9    # the chip's nominal clock
LANES = 320
PEAK_TOPS = 4 * 2 * LANES * LANES / 1000.0          # 4 planes x 320 x 320 MACs x 2 ops = 819.2
# Weight-loading roofs (bytes of weights that can reach the MXMs per cycle, whole chip):
#   ours: an LW streams 16 rows per cycle and both planes of a hemisphere read the same 16 weight
#         slices, so each hemisphere delivers 16 streams x 320 B per cycle.
#   paper: 32 streams per direction load both planes of a hemisphere at once (ISCA 2020 p.152;
#         patent US 11,822,510), i.e. twice as fast.
OUR_WEIGHT_BPC = 2 * 16 * LANES                     # 10,240 B/cycle
PAPER_WEIGHT_BPC = 2 * 32 * LANES                   # 20,480 B/cycle


def _used(results, op):
    for r in read_csv(os.path.join(results, "latency_used.csv")):
        if r["op"] == op:
            return int(r["d_func"])
    raise SystemExit(f"latency_used.csv has no {op} row")


def iw_cycles(results):
    """The weight-install (IW) latency every run used, from the baseline run's latency_used.csv."""
    return _used(results, "MXM IW (buffer)")


def drain_cycles(results):
    """Cycles a plane waits after its last ABC before it may swap weights (the drain)."""
    return _used(results, "MXM drain (last ABC -> IW)")


def iw_note(results):
    """The label every figure carries: the swap model is an assumption, not a measurement."""
    iw, dr = iw_cycles(results), drain_cycles(results)
    return (f"Weight swap [A, not fitted to the paper]: IW = {iw} cycle{'s' if iw != 1 else ''}, after a {dr}-cycle "
            "wait for the plane's last multiply to leave the array.")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def load_roofline(path):
    """{placement: [(M, ops_per_byte, cycles, tops, ok)]}, placements in file order."""
    out = {}
    for r in read_csv(path):
        ok = r["bit_exact"] == "1" and r["violations"] == "0" and r["iq_underflows"] == "0"
        out.setdefault(r["placement"], []).append(
            (int(r["M"]), int(r["ops_per_weight_byte"]), int(r["cycles"]), float(r["tops_1ghz"]), ok))
    for v in out.values():
        v.sort()
    return out


def load_paper(path):
    return [(int(r["ops_per_weight_byte"]), float(r["tops_1ghz"])) for r in read_csv(path)]


def pair_with_paper(points, paper, tol=0.01):
    """[(paper_x, paper_tops, M, sim_tops, pct)] for paper points with a simulated 2M within tol."""
    out = []
    for px, pt in paper:
        best = min(points, key=lambda p: abs(p[1] - px))
        if abs(best[1] - px) / px <= tol:
            out.append((px, pt, best[0], best[3], 100.0 * (best[3] / pt - 1.0)))
    return out


def roof(x, bytes_per_cycle):
    return min(PEAK_TOPS, x * bytes_per_cycle / 1000.0)


def _style(plt):
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})


def _axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def _legend(ax, **kw):
    leg = ax.legend(frameon=True, **kw)
    leg.get_frame().set_facecolor(SURFACE)
    leg.get_frame().set_edgecolor(GRID)


def roofline_figure(results, planning, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    rl = load_roofline(os.path.join(results, "roofline.csv"))
    paper = load_paper(os.path.join(planning, "paper_fig9.csv"))
    names = list(rl)

    _style(plt)
    fig, ax = plt.subplots(figsize=(11, 6.8))
    fig.patch.set_facecolor(SURFACE)
    _axes(ax)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)

    # the roof: compute peak and the two weight-loading limits (computed, not simulated)
    xs = [2 ** (k / 8) for k in range(0, 8 * 14)]
    ax.plot(xs, [roof(x, OUR_WEIGHT_BPC) for x in xs], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1,
            label="roof, our layout: weights load at 16 streams per side (ridge at 80 ops/B)")
    ax.plot(xs, [roof(x, PAPER_WEIGHT_BPC) for x in xs], color=MUTED, lw=1.2, ls=(0, (1, 2)), zorder=1,
            label="roof, paper's hardware: 32 streams per side load both planes at once (ridge at 40 ops/B)")
    ax.text(2.2, PEAK_TOPS * 1.07, f"compute limit: {PEAK_TOPS:.0f} TOPS (all 4 MXM planes busy every cycle)",
            color=INK2, fontsize=9)

    ax.plot([p[0] for p in paper], [p[1] for p in paper], ls="none", marker="D", ms=7, mfc=SURFACE, mec=PAPER,
            mew=1.6, label="paper, Fig. 9 compiler-generated, weights in MEM43 (measured; not simulated)", zorder=2)
    hand = load_paper(os.path.join(planning, "paper_fig9_hand.csv"))
    ax.plot([p[0] for p in hand], [p[1] for p in hand], ls="none", marker="v", ms=7, mfc=SURFACE, mec=INK2,
            mew=1.4, label="paper, Fig. 9 hand-generated, weights in MEM22 (measured; not simulated)", zorder=2)
    for i, n in enumerate(names):
        pts = rl[n]
        ax.plot([p[1] for p in pts], [p[3] for p in pts], color=SERIES[i], lw=2, marker=MARKERS[i], ms=6.5,
                mec=SURFACE, mew=1.2, label=f"simulated: {n}", zorder=3 + len(names) - i)
        bad = [p for p in pts if not p[4]]
        if bad:
            ax.scatter([p[1] for p in bad], [p[3] for p in bad], s=130, facecolors="none", edgecolors="#e34948",
                       lw=1.5, zorder=9, label="not bit-exact / violation" if i == 0 else None)
    wide = load_roofline(os.path.join(results, "roofline_wide_weights.csv"))
    for wn, pts in wide.items():   # both changes together: 32 weight slices, same IW
        ax.plot([p[1] for p in pts], [p[3] for p in pts], color=EXPERIMENT, lw=1.8, ls=(0, (4, 2)), marker="D",
                ms=5, mec=SURFACE, mew=1.0, label=f"simulated: {wn}", zorder=3 + len(names))
    # direct labels at 128 ops/B, where the three placements separate most
    for i, n in enumerate(names):
        p = next(q for q in rl[n] if q[1] == 128)
        off, ha = [((-10, 8), "right"), ((12, 4), "left"), ((12, -10), "left")][i]
        ax.annotate(f"{n.split(' (')[0].replace('weights ', '')}: {p[3]:.0f}", (p[1], p[3]), xytext=off,
                    textcoords="offset points", ha=ha, va="center", fontsize=9, color=INK2)

    ticks = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    yt = [5, 10, 20, 50, 100, 200, 500, 1000]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:,}" for t in yt])
    ax.set_xlim(1.8, 9500)
    ax.set_ylim(6, 1300)
    ax.set_xlabel("operational intensity (ops per weight byte = 2 x rows M), log scale")
    ax.set_ylabel(f"throughput (TOPS at {CLOCK_GHZ:g} GHz), log scale")
    ax.set_title("Roofline: [M x 320] x [320 x 5120] int8 matmul on the simulator\n"
                 f"{CLOCK_GHZ:g} GHz clock (as in the paper's Fig. 9; at the {NOMINAL_GHZ:g} GHz nominal clock "
                 f"multiply by {NOMINAL_GHZ:g}). Every colored point is a simulated run, checked bit-exact.\n"
                 + iw_note(results), loc="left", fontsize=11.5, color=INK, pad=10)
    _legend(ax, loc="lower right", fontsize=8.5)
    fig.text(0.01, 0.003, "Read it: left of ~80 ops/B the chip waits on weights (sloped roof); right of it the "
             "MXMs are the limit (flat roof). Points can only sit under the roof.",
             fontsize=8.5, color=INK2)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_png


def comparison_figure(results, planning, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rl = load_roofline(os.path.join(results, "roofline.csv"))
    wide = load_roofline(os.path.join(results, "roofline_wide_weights.csv"))
    paper = load_paper(os.path.join(planning, "paper_fig9.csv"))
    name0, wname = list(wide)[0], list(rl)[0]
    ours = pair_with_paper(wide[name0], paper)                      # main layout: 32 weight slices
    exp = {p[0]: p for p in pair_with_paper(rl[wname], paper)}       # default 16-slice layout

    _style(plt)
    fig, ax = plt.subplots(figsize=(13, 6.4))
    fig.patch.set_facecolor(SURFACE)
    _axes(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    n = len(ours)
    w = 0.27
    xs = list(range(n))
    bars = [
        ([p[1] for p in ours], PAPER, "paper, Fig. 9 (measured)", -w),
        ([p[3] for p in ours], SERIES[0], f"ours: {name0}", 0),
        ([exp[p[0]][3] if p[0] in exp else 0 for p in ours], EXPERIMENT, f"ours: {wname}", w),
    ]
    for vals, col, lab, off in bars:
        b = ax.bar([x + off for x in xs], vals, width=w - 0.03, color=col, label=lab, zorder=2)
        for rect, v in zip(b, vals):
            if v:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 8, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7.5, color=INK2, rotation=90)
    ax.axhline(PEAK_TOPS, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.text(-0.55, PEAK_TOPS + 10, f"peak {PEAK_TOPS:.0f}", ha="left", fontsize=8.5, color=INK2)
    # difference rows above the bars
    for x, p in zip(xs, ours):
        ax.text(x, 1010, f"{p[4]:+.0f}%", ha="center", fontsize=9.5, color=INK, fontweight="bold")
        if p[0] in exp:
            ax.text(x, 955, f"{exp[p[0]][4]:+.0f}%", ha="center", fontsize=9, color=EXPERIMENT)
    ax.text(-0.75, 1010, "32 slices vs paper", ha="right", fontsize=9, color=INK)
    ax.text(-0.75, 955, "16 slices vs paper", ha="right", fontsize=9, color=EXPERIMENT)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{2 * p[2]:,}" for p in ours], fontsize=9.5)
    shifted = [p for p in ours if 2 * p[2] != p[0]]
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, 1060)
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.set_xlabel("operational intensity (ops per weight byte); every simulated value is a real run at that intensity")
    ax.set_ylabel(f"throughput (TOPS at {CLOCK_GHZ:g} GHz)")
    ax.set_title("Ours vs the paper at the same operational intensity (1 GHz clock)\n"
                 "Paper's " + ", ".join(f"{p[0]:,}" for p in shifted) + " ops/B are compared with our "
                 + ", ".join(f"{2 * p[2]:,}" for p in shifted) + ". Its 8,179 point is left out: "
                 "M = 4096 does not fit one MEM bank.\n" + iw_note(results),
                 loc="left", fontsize=11, color=INK, pad=28)
    _legend(ax, loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 1.075), ncol=3)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_png


def swap_models_figure(results, planning, out_png):
    """% vs paper Fig. 9 for the three weight-swap models, 32-slice layout: why the drain model was chosen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper = load_paper(os.path.join(planning, "paper_fig9.csv"))
    iw, dr = iw_cycles(results), drain_cycles(results)
    models = [
        ("roofline_wide_weights_iw1.csv", "IW = 1, no drain (first model)", MUTED, (0, (2, 2)), "s"),
        ("roofline_wide_weights_iw10.csv", "IW = 10, no drain (fitted to Fig. 9; 29-30 Nov)", EXPERIMENT, (0, (5, 2)), "D"),
        ("roofline_wide_weights.csv", f"IW = {iw} + {dr}-cycle drain (current, not fitted)", SERIES[0], "-", "o"),
    ]
    _style(plt)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.patch.set_facecolor(SURFACE)
    _axes(ax)
    ax.set_xscale("log", base=2)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.axhspan(-5, 5, color=GRID, alpha=0.6, lw=0, zorder=0, label="within 5% of the paper")
    ax.axhline(0, color=INK, lw=1)
    for f, label, col, ls, mk in models:
        pts = pair_with_paper(list(load_roofline(os.path.join(results, f)).values())[0], paper)
        ax.plot([p[0] for p in pts], [p[4] for p in pts], color=col, ls=ls, lw=2.2, marker=mk, ms=6.5,
                mec=SURFACE, mew=1.0, label=label, zorder=3)
        if f == "roofline_wide_weights.csv":
            for p in pts:
                if p[0] in (639, 799):   # too close to their neighbours on a log axis to label
                    continue
                ax.annotate(f"{p[4]:+.0f}%", (p[0], p[4]), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=8.5, color=INK)
    ticks = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel("operational intensity (ops per weight byte), log scale")
    ax.set_ylabel("simulated vs paper Fig. 9 (%)")
    ax.set_title("Three weight-swap models vs the paper's Fig. 9 (weights over 32 slices, 1 GHz)\n"
                 "A slower swap (IW = 10) fixes the middle but also slows the low end, where the plane waits for "
                 "weights.\nThe drain only delays the next swap after a multiply, so it is hidden when rounds are "
                 "short. Every point is a bit-exact run.", loc="left", fontsize=11, color=INK, pad=10)
    _legend(ax, loc="lower right", fontsize=9)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_png


def resnet_figure(results, out_png):
    """Images per second, batch 1: ours at 0.9 GHz (nominal) and 1 GHz vs the paper, ResNet-50/101/152.
    ResNet-101/152 are projections on both sides: ours alias weight tiles that do not fit on-chip
    (timing only), and the paper projects them from ResNet-50 (ISCA 2020 p.155)."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depths = (50, 101, 152)
    s = {}
    for d in depths:
        with open(os.path.join(results, f"resnet{d}_summary.json")) as f:
            s[d] = json.load(f)
    BLUE_LIGHT = "#8fb9ec"   # lighter step of the series-1 blue: same entity (ours), other clock

    _style(plt)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.patch.set_facecolor(SURFACE)
    _axes(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    w = 0.26
    series = [
        ("ours @ 0.9 GHz (nominal clock)", SERIES[0], lambda x: x["ips_0.9GHz"], -w),
        ("ours @ 1 GHz", BLUE_LIGHT, lambda x: x["ips_1GHz"], 0.0),
        ("paper (ISCA 2020)", PAPER, lambda x: x["paper_ips"], w),
    ]
    for label, col, get, off in series:
        for i, d in enumerate(depths):
            proj = d != 50
            v = get(s[d]) / 1000.0
            ax.bar(i + off, v, width=w - 0.03, color=col, edgecolor=SURFACE if not proj else INK2,
                   hatch="///" if proj else None, lw=0.8 if proj else 0, zorder=2,
                   label=label if i == 0 else None)
            ax.text(i + off, v + 0.3, f"{v:.1f}K", ha="center", va="bottom", fontsize=9.5, color=INK)
    for i, d in enumerate(depths):
        x = s[d]
        if d == 50:
            note = (f"{x['cycles']:,} cycles · bit-exact\n"
                    f"{x['latency_us_0.9GHz']:.1f} us @ 0.9 GHz, {x['latency_us_1GHz']:.1f} us @ 1 GHz\n"
                    "paper: measured, \"< 49 us\"")
        else:
            note = (f"{x['cycles']:,} cycles · timing only\n"
                    f"ours: {x['weight_tiles_aliased']} of {x['weight_tiles']} weight tiles\n"
                    "do not fit on-chip\n"
                    "paper: projected from ResNet-50")
        ax.annotate(note, xy=(i, 0), xycoords=("data", "axes fraction"), xytext=(0, -46),
                    textcoords="offset points", ha="center", va="top", fontsize=8.5, color=INK2, linespacing=1.4)
    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels([f"ResNet-{d}" + ("" if d == 50 else "\n(projection)") for d in depths], fontsize=11)
    ax.tick_params(axis="x", pad=4)
    ymax = max(max(s[d]["ips_1GHz"], s[d]["paper_ips"]) for d in depths) / 1000.0
    ax.set_ylim(0, ymax * 1.15)
    ax.set_ylabel("images per second, batch 1 (thousands)")
    ax.set_title("ResNet inference throughput on the simulator vs the paper\n"
                 "Hatched bars are projections (ResNet-101/152). Host I/O excluded; Sync preamble and superlane "
                 "stagger included.\n" + iw_note(results), loc="left", fontsize=11.5, color=INK, pad=10)
    _legend(ax, loc="upper right", fontsize=9.5)
    fig.subplots_adjust(bottom=0.24)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_png


def sensitivity_figure(results, out_png, csv_name="latency_sensitivity.csv", model="ResNet-50", tick=None, pct_tick=None):
    """Tornado chart: change in cycles when each assumed [A] value is halved or doubled alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    from matplotlib.transforms import blended_transform_factory

    rows = read_csv(os.path.join(results, csv_name))
    base = int(rows[0]["baseline_cycles"])
    HALF, DOUBLE = SERIES[0], SERIES[1]
    FRAME_ALPHA = 0.35      # plot frame and legend box

    def signed(v, fmt="{:,.0f}"):
        return ("+" if v > 0 else "−" if v < 0 else "") + fmt.format(abs(v))

    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12, "axes.linewidth": 0.8,
             "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
             "xtick.direction": "in", "xtick.major.size": 5, "xtick.minor.size": 3, "hatch.linewidth": 0.6}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10, 6.2))
        fig.patch.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        left = blended_transform_factory(ax.transAxes, ax.transData)
        lo = hi = 0
        for i, r in enumerate(rows):
            assumed = int(r["assumed"])
            dh = int(r["half_cycles"]) - base if r["half_cycles"] else None
            dd = int(r["double_cycles"]) - base
            for d, col in ((dh, HALF), (dd, DOUBLE)):
                if d:
                    ax.barh(i, d, height=0.6, color=col, edgecolor=INK, lw=0.6, zorder=2)
                    ax.annotate(signed(d), (d, i), xytext=(5 if d > 0 else -5, 0), textcoords="offset points",
                                ha="left" if d > 0 else "right", va="center", fontsize=11, color=INK)
                    lo, hi = min(lo, d), max(hi, d)
            if dh is None:
                ax.annotate(f"(cannot halve {assumed} cycle{'s' if assumed > 1 else ''})", (min(0, dd), i), xytext=(-5 if dd >= 0 else -28, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=10, style="italic", color=INK2)
            if dd == 0 and not dh:
                ax.annotate("0", (0, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=11, color=INK)
            hops = r["unit"] == "hops"
            fitted = r["key"] in ("mxm_iw", "mxm_drain")
            ax.text(-0.17, i, r["instruction"] + ("*" if hops else "†" if fitted else ""), transform=left, ha="right", va="center",
                    fontsize=12, color=INK)
            ax.text(-0.08, i, f"{assumed}" + (" hops" if hops else ""), transform=left, ha="center", va="center",
                    fontsize=12, color=INK)
        for x, ha, t in ((-0.17, "right", "Instruction"), (-0.08, "center", "Assumed\nlatency\n(cycles)")):
            ax.text(x, 1.015, t, transform=ax.transAxes, ha=ha, va="bottom", fontsize=12, fontweight="bold", color=INK)
        ax.axvline(0, color=INK, lw=1, zorder=3)
        ax.set_yticks([])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))

        def nice(span, n=7):   # a 1/2/5 x 10^k step giving about n ticks across span
            raw = span / n
            k = 10 ** math.floor(math.log10(raw))
            return next(m * k for m in (1, 2, 5, 10) if m * k >= raw)
        span = 1.3 * (hi - lo)
        tick = tick or nice(span)
        pct_tick = pct_tick or nice(100 * span / base)
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.xaxis.set_minor_locator(MultipleLocator(tick / 2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
        ax.set_xlabel("Δ cycles", labelpad=6, fontsize=13)
        top = ax.secondary_xaxis("top", functions=(lambda v: 100 * v / base, lambda v: v * base / 100))
        top.xaxis.set_major_locator(MultipleLocator(pct_tick))
        top.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(round(v, 1) + 0.0, "{:.1f}")))
        top.set_xlabel("Δ cycles (% of baseline)", labelpad=6, fontsize=13)
        for sp in (*ax.spines.values(), *top.spines.values()):
            sp.set_alpha(FRAME_ALPHA)
        ax.spines["top"].set_visible(False)   # the percent axis draws this edge
        leg = ax.legend(handles=[Patch(facecolor=HALF, edgecolor=INK, lw=0.6, label="latency × 0.5"),
                           Patch(facecolor=DOUBLE, edgecolor=INK, lw=0.6, label="latency × 2")],
                  loc="lower right", frameon=True, fancybox=False, fontsize=11)
        leg.get_frame().set_linewidth(0.6)
        leg.get_frame().set_alpha(None)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor((*to_rgb(INK), FRAME_ALPHA))
        fig.subplots_adjust(left=0.35, right=0.97, top=0.78, bottom=0.22)
        fig.text(0.02, 0.955, f"{model} sensitivity to assumed latencies", ha="left", va="center", fontsize=16,
                 fontweight="bold", color=INK)
        fig.text(0.02, 0.91, f"One assumed [A] value changed at a time; baseline = {base:,} cycles", ha="left",
                 va="center", fontsize=12, color=INK2)
        fig.text(0.02, 0.025, "* Floorplan distance in hops, not an instruction latency. Latencies are whole cycles, so "
                 + ("an odd latency" if any(int(r["assumed"]) % 2 and int(r["assumed"]) > 1 for r in rows) else "a 1-cycle latency")
                 + " has no halved run.\n"
                 + ("† " + iw_note(results) + "\n" if any(r["key"] in ("mxm_iw", "mxm_drain") for r in rows) else "")
                 + "  Sorted by range including the baseline. "
                 "Every plotted run is bit-exact.", fontsize=10.5, color=INK2, linespacing=1.3)
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        fig.savefig(out_png, dpi=200, facecolor="white")
        plt.close(fig)
    return out_png


def _save(fig, out_png):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=fig.get_facecolor())
    return out_png


def llama_timeline_figure(results, out_png):
    """Stage timeline of the 2-layer toy Llama, with MXM plane and VXM ALU use on the same cycle axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = [(r["stage"], int(r["first"]), int(r["last"])) for r in read_csv(os.path.join(results, "llama_stages.csv"))]
    act = read_csv(os.path.join(results, "llama_activity.csv"))
    end = max(s[2] for s in st)
    _style(plt)
    fig, (ax, a1, a2, a3) = plt.subplots(4, 1, figsize=(12, 10.6), sharex=True,
                                         gridspec_kw={"height_ratios": [5.6, 1, 1, 1], "hspace": 0.26})
    fig.patch.set_facecolor(SURFACE)
    for i, (_, f, l) in enumerate(st):
        ax.barh(i, l - f, left=f, height=0.62, color=SERIES[0])
        ax.annotate(f"{l - f:,}", (l, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(st)))
    ax.set_yticklabels([f"layer {n[0]}: {n[2:]}" if n[0].isdigit() and n[1] == "." else n for n, _, _ in st], fontsize=9)
    ax.set_ylim(len(st) - 0.4, -0.6)
    width = 32
    for a, key, cap, col, title in ((a1, "mxm_abc", 4, SERIES[1], "MXM planes computing"),
                                    (a2, "vxm", 16, SERIES[2], "VXM ALUs issuing"),
                                    (a3, "sxm", 12, EXPERIMENT, "SXM lane shifters and selects issuing")):
        v = [int(r[key]) for r in act]
        xs = list(range(0, len(v), width))
        ys = [100.0 * sum(v[x:x + width]) / len(v[x:x + width]) / cap for x in xs]
        a.fill_between(xs + [len(v)], ys + [ys[-1]], step="post", color=col, lw=0)
        a.set_ylim(0, 100)
        a.set_yticks([0, 50, 100])
        a.set_yticklabels(["0%", "50%", "100%"])
        a.set_title(f"{title}: {100.0 * sum(v) / len(v) / cap:.0f}% of {cap} on average ({width}-cycle bins)",
                    loc="left", fontsize=10.5, color=INK)
    for a in (ax, a1, a2, a3):
        _axes(a)
        a.grid(True, axis="x", color=GRID, lw=0.8)
    a3.set_xlim(0, end * 1.05)
    a3.set_xlabel("program cycle (Sync preamble and superlane stagger not included)")
    fig.suptitle("Toy Llama on the simulator: when each stage runs (2 layers, 64-token prefill)", x=0.02, y=0.978,
                 ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.94, "Bars run from a stage's first issue to its last result; labels are that window in cycles. "
             "Stages overlap, so windows do not add up.", fontsize=10, color=INK2)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.925, bottom=0.06)
    _save(fig, out_png)
    plt.close(fig)
    return out_png


def llama_operators(results):
    """Timing breakdown per operator: llama_stages.csv with the layers averaged.
    [(operator, per_layer, adds, depth, {unit: cycles}, vectors)], in program order; per_layer is
    False for the stages that run once (embed, final norm, LM head)."""
    ops = {}
    for r in read_csv(os.path.join(results, "llama_stages.csv")):
        n = r["stage"]
        per_layer = n[0].isdigit() and n[1] == "."
        o = ops.setdefault(n[2:] if per_layer else n, {"per_layer": per_layer, "rows": []})
        o["rows"].append(r)
    out = []
    for name, o in ops.items():
        k = len(o["rows"])
        mean = lambda key: sum(int(r[key]) for r in o["rows"]) / k
        out.append((name, o["per_layer"], mean("adds"), mean("depth"),
                    {u: mean("depth_" + u) for u in ("mem", "vxm", "mxm", "sxm", "wire")}, mean("vectors")))
    return out


OP_NAMES = {"embed": "embedding lookup", "norm1": "RMSNorm 1", "q,k+rope": "Q, K projections + RoPE", "K tile": "K into a weight tile",
            "V^T": "V projection, transposed", "scores+max": "scores + per-head max (SXM)", "softmax": "exp + normalize",
            "A.V + O": "A·V + O projection", "norm2": "RMSNorm 2", "gate,up": "gate, up projections", "SiLU": "SiLU × up",
            "down": "down projection", "final norm": "final RMSNorm", "LM head": "LM head"}


def llama_breakdown_figure(results, out_png):
    """Timing breakdown of the toy Llama per operator: cycles added to the end-to-end time, and the
    depth of the operator's pipeline split into unit latency and stream-register hops."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ops = llama_operators(results)
    layers = sum(1 for r in read_csv(os.path.join(results, "llama_stages.csv")) if r["stage"].endswith(".norm1"))
    total = sum(a * (layers if pl else 1) for _, pl, a, *_ in ops)
    units = (("mxm", "MXM", SERIES[1]), ("vxm", "VXM", SERIES[2]), ("sxm", "SXM", EXPERIMENT), ("mem", "MEM", SERIES[0]),
             ("wire", "stream-register hops", "#b9b8b3"))
    _style(plt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True, gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.06})
    fig.patch.set_facecolor(SURFACE)
    for i, (name, pl, adds, depth, split, vec) in enumerate(ops):
        a1.barh(i, adds, height=0.62, color=SERIES[0])
        a1.annotate(f"{adds:,.0f}  ({100 * adds * (layers if pl else 1) / total:.0f}%)", (adds, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK2)
        x = 0
        for key, _, col in units:
            a2.barh(i, split[key], left=x, height=0.62, color=col, edgecolor=SURFACE, lw=1.2)
            x += split[key]
        a2.annotate(f"{depth:,.0f}", (depth, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK2)
    a1.set_yticks(range(len(ops)))
    a1.set_yticklabels([OP_NAMES.get(n, n) + ("" if pl else " *") for n, pl, *_ in ops], fontsize=10)
    a1.set_ylim(len(ops) - 0.4, -0.6)
    for a in (a1, a2):
        _axes(a)
        a.grid(True, axis="x", color=GRID, lw=0.8)
        a.tick_params(axis="y", length=0)
    a1.set_xlim(0, max(o[2] for o in ops) * 1.32)
    a2.set_xlim(0, max(o[3] for o in ops) * 1.1)
    a1.set_xlabel("cycles")
    a2.set_xlabel("cycles")
    a1.set_title("Cycles the operator adds to the end-to-end time\n(share of the whole run)", loc="left", fontsize=11, color=INK)
    a2.set_title("Depth of the operator's pipeline: first instruction to last\nresult for one vector, by where the cycles go",
                 loc="left", fontsize=11, color=INK)
    leg = a2.legend(handles=[Patch(facecolor=c, label=lab) for _, lab, c in units], loc="lower right", frameon=True, fontsize=10)
    leg.get_frame().set_facecolor(SURFACE)
    leg.get_frame().set_edgecolor(GRID)
    fig.suptitle(f"Toy Llama timing breakdown per operator ({layers} layers, 64-token prefill; per-layer operators averaged)",
                 x=0.02, y=0.975, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.035, "* Runs once per program, not once per layer.  An operator streams 64 token vectors one cycle apart, so it "
             "takes about depth + 64 cycles; operators overlap, so the left bars are\nwhat each one adds to the end time, and they sum "
             f"to the run ({total:,.0f} cycles before the Sync preamble and superlane stagger).", fontsize=9.5, color=INK2, linespacing=1.4)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.85, bottom=0.14)
    _save(fig, out_png)
    plt.close(fig)
    return out_png


def llama_layers_figure(results, out_png):
    """Simulated cycles against layer count, next to the MXM-only floor (ABC issues / 4 planes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    rows = [(int(r["layers"]), int(r["cycles"]), int(r["abc"]) / 4) for r in read_csv(os.path.join(results, "llama_layers.csv"))]
    xs = [r[0] for r in rows]
    _style(plt)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.patch.set_facecolor(SURFACE)
    _axes(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    for k, col, mk, lab in ((1, SERIES[0], "o", "simulated (bit-exact)"), (2, SERIES[1], "s", "MXM floor: ABC issues / 4 planes")):
        ys = [r[k] for r in rows]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, label=lab)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:,.0f}", (x, y), xytext=(-4, 9), textcoords="offset points", ha="right" if k == 1 else "center", fontsize=10, color=INK)
    ax.set_xticks(xs)
    ax.set_xlim(0.4, xs[-1] + 0.6)
    ax.set_ylim(0, rows[-1][1] * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("decoder layers")
    ax.set_ylabel("cycles, 64-token prefill")
    step = (rows[-1][1] - rows[0][1]) / (xs[-1] - xs[0])
    ax.set_title(f"Toy Llama cycles grow by about {step:,.0f} per layer", loc="left", fontsize=13, color=INK, pad=12)
    _legend(ax, loc="upper left")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.11)
    _save(fig, out_png)
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--planning", default=os.path.join(ROOT, "planning"))
    ap.add_argument("--only", choices=["all", "roofline", "resnet", "sensitivity", "llama"], default="all")
    a = ap.parse_args()
    fig_dir = os.path.join(a.results, "figures")
    pngs = []
    if a.only in ("all", "roofline"):
        pngs.append(roofline_figure(a.results, a.planning, os.path.join(fig_dir, "roofline.png")))
        pngs.append(comparison_figure(a.results, a.planning, os.path.join(fig_dir, "roofline_vs_paper.png")))
        pngs.append(swap_models_figure(a.results, a.planning, os.path.join(fig_dir, "roofline_swap_models.png")))
    if a.only in ("all", "resnet"):
        pngs.append(resnet_figure(a.results, os.path.join(fig_dir, "resnet_ips.png")))
    if a.only in ("all", "sensitivity"):
        pngs.append(sensitivity_figure(a.results, os.path.join(fig_dir, "latency_sensitivity.png")))
    if a.only in ("all", "llama"):
        pngs.append(llama_timeline_figure(a.results, os.path.join(fig_dir, "llama_timeline.png")))
        pngs.append(llama_breakdown_figure(a.results, os.path.join(fig_dir, "llama_breakdown.png")))
        pngs.append(llama_layers_figure(a.results, os.path.join(fig_dir, "llama_layers.png")))
        pngs.append(sensitivity_figure(a.results, os.path.join(fig_dir, "llama_sensitivity.png"), "llama_sensitivity.csv",
                                       "Toy Llama (2 layers)", 50, 1.0))
    for png in pngs:
        print(f"wrote {os.path.relpath(png, ROOT)}")


if __name__ == "__main__":
    main()
