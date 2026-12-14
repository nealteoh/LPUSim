# Raidul's work log

## 2026-12-14

Not committed yet, on local branch `raidul/onchip-argmax` (not pushed). **Done: on-chip argmax for
SmolLM-135M decode and prefill, bit-exact.** `make test` passes (ALL PASSED, every smollm check
BIT-EXACT). The frozen validation summary and everything outside the SmolLM sections of REPORT.md are
unchanged.

* The program now ends with the next token: the first index of the largest of the 49,152 real logits,
  written to MEM as an int32 in every lane, and checked against the golden logits on every run. The
  decode time and the TTFT run to the cycle the token is written. `smollm --no-argmax` gives the old
  program (ends at the logits).
* How: the integer VXM has add, sub, mul, max and convert but no compare or select, so it is two max
  trees. (1) The largest logit G: the LM head writes slabs 0..76 West and 77..153 East (slab 153's
  padding lanes at -2^30), 7 rounds of lane-wise max (77 -> 39 -> ... -> 1, halves overlap by one word
  when odd), then the existing SXM rotation tree (`max_tree`). (2) key = 2^30 max(logit - G, -1) -
  index through the same rounds, the lane index subtracted after them, the rotation tree again; the
  largest key is the smallest index holding G, so ties go to the first. ARCHITECTURE.md section 10.
* Numbers (`results/smollm_decode.csv`, `results/smollm_prefill.csv`, new column `argmax_cycles`):
  argmax adds **1,753 cycles** after the last logit (1.9% of a token). Decode: **77,807 cycles at
  C = 63, 93,276 at C = 2,047** (was 76,051 and 91,332; the other ~190 cycles are the LM head itself,
  which now writes all logits into two fixed buffers). TTFT 640 tokens: 3,606,888 (was 3,604,995).
  Limits unchanged: largest context 2,240 tokens, largest prompt 640.
* Checks: `smollm --tie 1` copies the winning token's embedding row to rows w - 320, w + 1 and 49151
  (equal logits), so w - 320 must win; `--tie 2` copies it to later rows only, so w must still win.
  Both pass; `make test` runs `--tie 1`.
* Files: `src/smollm.{h,cpp}` (`argmax_tail`, `rd32c`, `wr32r`, `read_token`, argmax constants in
  `setup`, LM head in `finish`), `src/main_smollm.cpp` (`--no-argmax`, `--tie`, token check),
  `scripts/smollm_runs.py` (argmax column, fails if no token line), `scripts/report.py` (SmolLM and
  prefill text), `Makefile` (`make test` tie check), README, ARCHITECTURE, `planning/smollm-plan.md`,
  results.
* Results were regenerated with `scripts/smollm_runs.py` and `scripts/report.py` only, not the full
  `make`: my VM has 3 GB and two 640-token prefills in parallel run out of memory (`--jobs 1` works but
  is slow). No shared code (`ifetch`, `llama`, scheduler, simulator) changed, so the ResNet, roofline and
  toy results are untouched.
* Open: a cheaper argmax (the key rounds could start from the per-lane max and overlap the first
  rotation tree, maybe ~400 cycles); recover the ~190 LM head cycles; real SmolLM weights.
