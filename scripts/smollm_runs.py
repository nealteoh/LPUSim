#!/usr/bin/env python3
"""SmolLM-135M decode runs: one token as one scheduled program, all 30 layers and the on-chip argmax, bit-exact.

    python3 scripts/smollm_runs.py --bin build/smollm       (or: make smollm)

Writes results/smollm_decode.csv (cycles per decode token and the MEM use against the context C,
the number of earlier tokens in the KV cache, up to the largest C that fits) and
results/smollm_ops_c<C>.csv (the per-operator breakdown summed over the 30 layers) for C = 63 and the
largest C. The largest C is found by running: the first context of one more 320-token KV chunk must
fail with "MEM full". Exits non-zero if any run that fits has a violation or is not bit-exact.

Prefill (TTFT): results/smollm_prefill.csv, the time to the last prompt token's logits for prompts of N
tokens from an empty KV cache, in passes of tc tokens, up to the largest N that fits (the next size must
fail: MEM full, or no MEM left for instruction text), and results/smollm_ops_prefill<N>.csv for the largest.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTEXTS = [63, 319, 639, 959, 1279, 1599, 1919, 2047, 2239, 2559]
TOO_BIG = 2560   # the first context with a 9th KV chunk (V^T tiles of 12 words made room for the 8th)
PREFILL = [(64, 40), (128, 40), (320, 40), (320, 64), (640, 32), (640, 40), (960, 40)]   # (prompt tokens, tokens per pass)
PREFILL_MAX = 960
PREFILL_TOO_BIG = (1000, 40)
# periodic prefill (--periodic): the pass bodies of one KV chunk share instruction text
PREFILL_PERIODIC = [(128, 40), (320, 40)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "smollm"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--latency", default=os.path.join(ROOT, "planning", "instruction-timing-table.csv"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)

    def run(ctx, ops=False):
        if isinstance(ctx, tuple):   # prefill (N, tc), or (N, tc, "periodic")
            flags = ["--prefill", str(ctx[0]), "--chunk", str(ctx[1])]
            if len(ctx) > 2:
                flags.append("--periodic")
            if ops:
                flags += ["--csv", os.path.join(a.results, f"smollm_ops_prefill{ctx[0]}.csv")]
        else:
            flags = ["--ctx", str(ctx)]
            if ops:
                flags += ["--csv", os.path.join(a.results, f"smollm_ops_c{ctx}.csv")]
        p = subprocess.run([a.bin, "--latency", a.latency, *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           cwd=os.path.join(ROOT, "src"))
        return ctx, p.returncode, p.stdout

    # the longest prefill runs first, so they overlap the rest
    jobs = [(PREFILL_TOO_BIG, False)] + [(j, j == (PREFILL_MAX, 40)) for j in reversed(PREFILL)]
    jobs += [((n, tc, "periodic"), False) for n, tc in reversed(PREFILL_PERIODIC)]
    jobs += [(c, c in (63, 2047)) for c in CONTEXTS] + [(TOO_BIG, False)]
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        allout = list(ex.map(lambda j: run(*j), jobs))
    out = [o for o in allout if not isinstance(o[0], tuple)]
    pre = [o for o in allout if isinstance(o[0], tuple) and len(o[0]) == 2]
    per = [o for o in allout if isinstance(o[0], tuple) and len(o[0]) == 3]

    rows = []
    for ctx, rc, text in out:
        if ctx == TOO_BIG:
            if "MEM full" not in text and "not enough activation slices" not in text:   # its tiles took the activation slices' words
                sys.exit(f"error: context {ctx} was expected not to fit:\n" + "\n".join(text.splitlines()[-4:]))
            continue
        m = re.search(r"decode token: (\d+) cycles", text)
        mem = re.search(r"MEM: (\d+) tiles; weights ([\d.]+) MB, KV ([\d.]+) MB, constants ([\d.]+) MB, activation area ([\d.]+) MB, "
                        r"text ([\d.]+) MB \((\d+) Ifetches", text)
        tot = re.search(r"(\d+) ABC, (\d+) instructions, (\d+) violations", text)
        am = re.search(r"argmax: next token (\d+) \(golden (\d+)\).*, (\d+) cycles after the logits", text)
        if rc != 0 or not m or not mem or not tot or not am or "BIT-EXACT" not in text or tot.group(3) != "0":
            sys.exit(f"error: smollm --ctx {ctx} failed:\n" + "\n".join(text.splitlines()[-6:]))
        cyc = int(m.group(1))
        rows.append([ctx, cyc, f"{cyc / 1e3:.1f}", f"{1e9 / cyc:.0f}", mem.group(1), mem.group(2), mem.group(3),
                     mem.group(6), mem.group(7), tot.group(1), tot.group(2), "bit-exact", am.group(3)])
    with open(os.path.join(a.results, "smollm_decode.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["context", "cycles", "us_at_1GHz", "tokens_per_s", "tiles", "weights_MB", "kv_MB", "text_MB", "ifetches",
                    "abc", "instructions", "check", "argmax_cycles"])
        w.writerows(rows)
    for r in rows:
        print(f"context {r[0]:>5}: {r[1]:>6} cycles per token ({r[3]} tokens/s at 1 GHz), {r[4]} tiles, KV {r[6]} MB")
    print(f"context {TOO_BIG}: does not fit (a 9th KV chunk)")

    prow = []
    for (n, tc), rc, text in pre:
        if (n, tc) == PREFILL_TOO_BIG:
            if "MEM full" not in text and "no MEM slice can serve instruction text" not in text:
                sys.exit(f"error: prefill of {n} was expected not to fit:\n" + "\n".join(text.splitlines()[-4:]))
            continue
        m = re.search(r"TTFT: (\d+) cycles", text)
        mem = re.search(r"MEM: (\d+) tiles; weights ([\d.]+) MB, KV ([\d.]+) MB, constants ([\d.]+) MB, activation area ([\d.]+) MB, "
                        r"text ([\d.]+) MB \((\d+) Ifetches", text)
        tot = re.search(r"(\d+) ABC, (\d+) instructions, (\d+) violations", text)
        am = re.search(r"argmax: next token (\d+) \(golden (\d+)\).*, (\d+) cycles after the logits", text)
        if rc != 0 or not m or not mem or not tot or not am or "BIT-EXACT" not in text or tot.group(3) != "0":
            sys.exit(f"error: smollm --prefill {n} --chunk {tc} failed:\n" + "\n".join(text.splitlines()[-6:]))
        cyc = int(m.group(1))
        prow.append([n, tc, -(-n // tc), cyc, f"{cyc / 1e3:.1f}", f"{n * 1e9 / cyc:.0f}", mem.group(1), mem.group(3), mem.group(4),
                     mem.group(5), mem.group(6), mem.group(7), tot.group(1), tot.group(2), "bit-exact", am.group(3)])
    prow.sort(key=lambda r: (r[0], r[1]))
    with open(os.path.join(a.results, "smollm_prefill.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["prompt", "chunk", "passes", "cycles", "us_at_1GHz", "prompt_tokens_per_s", "tiles", "kv_MB", "constants_MB",
                    "activation_area_MB", "text_MB", "ifetches", "abc", "instructions", "check", "argmax_cycles"])
        w.writerows(prow)
    for r in prow:
        print(f"prefill {r[0]:>4} tokens, {r[1]} per pass: TTFT {r[3]:>8} cycles ({r[5]} prompt tokens/s at 1 GHz), text {r[10]} MB")
    print(f"prefill {PREFILL_TOO_BIG[0]} tokens: does not fit")

    qrow = []
    for (n, tc, _), rc, text in per:
        m = re.search(r"TTFT: (\d+) cycles", text)
        mem = re.search(r"MEM: (\d+) tiles; weights ([\d.]+) MB, KV ([\d.]+) MB, constants ([\d.]+) MB, activation area ([\d.]+) MB, "
                        r"text ([\d.]+) MB \((\d+) Ifetches", text)
        tot = re.search(r"(\d+) ABC, (\d+) instructions, (\d+) violations", text)
        sh = re.search(r"(\d+) pass bodies share text by template; (\d+) refills shared, (\d+) unshared", text)
        if rc != 0 or not m or not mem or not tot or not sh or "BIT-EXACT" not in text or tot.group(3) != "0":
            sys.exit(f"error: smollm --prefill {n} --chunk {tc} --periodic failed:\n" + "\n".join(text.splitlines()[-6:]))
        cyc = int(m.group(1))
        qrow.append([n, tc, -(-n // tc), cyc, f"{cyc / 1e3:.1f}", f"{n * 1e9 / cyc:.0f}", mem.group(1), mem.group(3), mem.group(4),
                     mem.group(5), mem.group(6), mem.group(7), sh.group(1), sh.group(2), sh.group(3), tot.group(1), tot.group(2),
                     "bit-exact"])
    qrow.sort(key=lambda r: (r[0], r[1]))
    with open(os.path.join(a.results, "smollm_prefill_periodic.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["prompt", "chunk", "passes", "cycles", "us_at_1GHz", "prompt_tokens_per_s", "tiles", "kv_MB", "constants_MB",
                    "activation_area_MB", "text_MB", "ifetches", "shared_bodies", "refills_shared", "refills_unshared", "abc",
                    "instructions", "check"])
        w.writerows(qrow)
    for r in qrow:
        print(f"periodic prefill {r[0]:>4} tokens, {r[1]} per pass: TTFT {r[3]:>8} cycles, text {r[10]} MB, "
              f"{r[13]} refills shared")


if __name__ == "__main__":
    main()
