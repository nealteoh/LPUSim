#!/usr/bin/env python3
"""Toy-Llama runs behind the Llama figures (2 layers, 64 tokens unless stated).

    python3 scripts/llama_runs.py --bin build/llama       (or: make llama)

Writes results/llama_stages.csv (the timing breakdown: cycles, instruction issues per unit and
pipeline depth per stage), llama_activity.csv (baseline run), llama_layers.csv (1, 2, 4, 8 layers),
llama_softmax_max.csv (the three softmax variants: maximum on the SXM, maximum without the SXM,
no maximum) and llama_sensitivity.csv (each assumed [A] latency halved and doubled alone, same columns
as latency_sensitivity.csv). Decode with the KV cache (`--prefill 32`: 32 prompt tokens, then 32 decode
steps, each checked bit for bit): llama_decode.csv (cycles per decode token for 1, 2 and 4 layers and
without the softmax maximum) and llama_decode_stages.csv (the per-operator breakdown of a decode token,
2 layers, averaged over the 32 steps). Exits non-zero if any run has a violation or is not bit-exact.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Defaults are read from src/lpusim.h; relu is left out because the Llama lowering never uses it.
PARAMS = [("mem_read", "MEM read"), ("mem_write", "MEM write"), ("mem_gather", "MEM gather"),
          ("vxm_add", "VXM int add"), ("vxm_mul", "VXM int mul"), ("vxm_convert", "VXM int convert"),
          ("vxm_max", "VXM int max"), ("vxm_fp_add", "VXM fp32 add"), ("vxm_fp_mul", "VXM fp32 mul"),
          ("vxm_fp_minmax", "VXM fp32 min/max"), ("vxm_fp_cvt", "VXM int/fp32 convert"),
          ("vxm_fp_func", "VXM exp, tanh, rsqrt"), ("mxm_lw", "MXM load weights (LW)"),
          ("mxm_iw", "MXM install weights (IW)"), ("mxm_drain", "MXM drain before a swap"),
          ("sxm_shift", "SXM lane shift"), ("sxm_select", "SXM select")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "llama"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--latency", default=os.path.join(ROOT, "planning", "instruction-timing-table.csv"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)

    def run(*flags):
        p = subprocess.run([a.bin, "--latency", a.latency, *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        m = re.search(r"tokens: (\d+) cycles, (\d+) ABC", p.stdout)
        if p.returncode != 0 or not m:
            sys.exit(f"error: llama {' '.join(flags)} failed:\n" + "\n".join(p.stdout.splitlines()[-6:]))
        g = re.search(r"cosine vs fp32 ([\d.]+), top-1 agreement ([\d.]+)", p.stdout)
        quality[flags] = (g.group(1), g.group(2))
        return int(m.group(1)), int(m.group(2))

    quality = {}

    def write(name, header, rows):
        with open(os.path.join(a.results, name), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split(","))
            w.writerows(rows)

    base_flags = ("--csv", os.path.join(a.results, "llama_stages.csv"),
                  "--activity", os.path.join(a.results, "llama_activity.csv"))
    base, base_abc = run(*base_flags)
    write("llama_layers.csv", "layers,cycles,abc", [[n, *run("--layers", str(n))] for n in (1, 2, 4, 8)])
    mxm, mxm_abc = run("--softmax", "mxm")
    nomax, _ = run("--softmax", "none")
    write("llama_softmax_max.csv", "softmax,mode,cycles,abc,logit_cosine_vs_fp32,top1_agreement_vs_fp32",
          [["max on the SXM, exact (default)", "sxm", base, base_abc, *quality[base_flags]],
           ["max without the SXM, 1/4 grid", "mxm", mxm, mxm_abc, *quality[("--softmax", "mxm")]],
           ["no max, scores clipped at 8", "none", nomax, base_abc, *quality[("--softmax", "none")]]])

    with open(os.path.join(ROOT, "src", "lpusim.h"), encoding="utf-8") as f:
        src = f.read()
    params = [("sxm_hops", "SXM crossing", int(re.search(r"int sxm_hops = (\d+)", src).group(1)), "hops")]
    for key, label in PARAMS:
        params.append((key, label, int(re.search(r"Lat " + key + r"\{(\d+)", src).group(1)), "cycles"))

    def flags(key, v):
        return ["--sxm-hops", str(v)] if key == "sxm_hops" else ["--lat", f"{key}={v}"]

    jobs = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for key, _, v, _ in params:
            if v % 2 == 0:
                jobs[key, "half"] = ex.submit(run, *flags(key, v // 2))
            jobs[key, "double"] = ex.submit(run, *flags(key, v * 2))
    cyc = {k: j.result()[0] for k, j in jobs.items()}
    rows = []
    for key, label, v, unit in params:
        half, dbl = cyc.get((key, "half")), cyc[key, "double"]
        ends = [base, dbl] + ([half] if half is not None else [])
        rows.append([key, label, "A", unit, v, base, "" if half is None else half, dbl, max(ends) - min(ends)])
    rows.sort(key=lambda r: -r[-1])
    write("llama_sensitivity.csv",
          "key,instruction,tag,unit,assumed,baseline_cycles,half_cycles,double_cycles,swing_cycles", rows)
    # ---- decode with the KV cache
    PREFILL = 32

    def run_decode(*flags):
        p = subprocess.run([a.bin, "--latency", a.latency, "--prefill", str(PREFILL), *flags], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        m = re.search(r"prefill (\d+) tokens: logits at cycle (\d+); decode (\d+) tokens: ([\d.]+) cycles per token "
                      r"\(first (\d+), last (\d+), min (\d+), max (\d+)\)", p.stdout)
        if p.returncode != 0 or not m or "BIT-EXACT" not in p.stdout:
            sys.exit(f"error: llama --prefill {PREFILL} {' '.join(flags)} failed:\n" + "\n".join(p.stdout.splitlines()[-6:]))
        return m.groups()

    dec = [["2", "sxm", *run_decode("--decode-csv", os.path.join(a.results, "llama_decode_stages.csv"))]]
    dec += [[str(n), "sxm", *run_decode("--layers", str(n))] for n in (1, 4)]
    dec += [["2", "none", *run_decode("--softmax", "none")]]
    dec.sort(key=lambda r: (r[1] != "sxm", int(r[0])))
    write("llama_decode.csv", "layers,softmax,prefill_tokens,prefill_logits_cycle,decode_tokens,cycles_per_token,"
          "first,last,min,max", dec)
    print(f"wrote results/llama_*.csv (baseline {base:,} cycles, {len(cyc) + 5} runs, all bit-exact)")


if __name__ == "__main__":
    main()
