# Raidul's work log

## 2026-12-14 (night): real weights run, int8 scheme loses the model

Real checkpoint in `weights/` (fp32, 538 MB). `make smollm-real` / `results/smollm_real.md`: the chip is still
bit-exact against the golden model, but the golden model's int8 arithmetic loses real SmolLM: **next token
matches fp32 on 1 of 6 prompts**, logit cosine -0.84 to 0.47 ("The capital of France is" -> fp32 " Paris", chip
" is"). The fp32 numpy reference is right (Paris, Au, Jupiter, a correct code indent). Cycles do not change
(77,863 at C = 5).

Why (`scripts/smollm_quant_study.py`, `results/smollm_quant_study.md`, fake quantization in numpy):
* int8 weights per tensor alone are fine (cosine 0.994, still Paris).
* The residual stream has outlier channels about 100 x the median; one int8 scale per tensor cannot hold it
  (residual alone at int8: cosine 0.30). Folding the norm gains into the weights quantizes x / rms with those
  outliers; applying the gain first fixes the norm outputs.
* The MLP is the other culprit: gate/up outputs and h (the down projection's input) per tensor break it.
* A recipe that recovers it, 5 of 5 prompts: norm gains per lane before quantizing, per-lane scales on
  gate/up outputs, SmoothQuant (alpha 0.8) on h folded into W_down with per-row W_down scales, and per-lane
  residual scales. Without per-lane residual scales: 0 of 5.
* On chip this means per-lane requant multipliers (a vector operand instead of the immediate Ma / Mr) at
  gate, up, down and the two residual adds, per-lane fp32 constants in the norms and SwiGLU, an
  offline SmoothQuant calibration in the exporter, and an RMSNorm whose sum of squares sees per-lane scales.
  Not started: it changes the chip's arithmetic model, so asked first.

## 2026-12-14 (later)

Not committed yet, on local branch `raidul/real-weights` (branched from `raidul/onchip-argmax`, pushed as
ad5d4d5). **In progress: real SmolLM-135M weights. Code done and checked on a fake checkpoint; waiting for the
real files** (huggingface.co is blocked from my sessions, so `model.safetensors`, `config.json` and
`tokenizer.json` have to be downloaded by hand into `weights/`, which is now git-ignored). `make test` passes
and random-weight numbers are unchanged (2 layers C = 63: 9,931 cycles; C = 2,239: 93,274).

* `scripts/smollm_export.py` (numpy only): reads the safetensors file directly, folds input_layernorm into
  Wq, Wk, Wv and post_attention_layernorm into gate, up, quantizes every matrix and the embedding to int8 per
  tensor (max / 127), and writes `weights/smollm135m_int8.bin`. It checks config.json against the mapping
  (d 576, 9/3 heads, FFN 1536, vocab 49152, tied, RoPE theta 10000, SiLU).
* Final norm gain: it cannot be folded because the LM head is also the input embedding, so `Net::gain_f` /
  `gain_c` make the golden final norm f2i8(v * c * gain_i), and the chip's final norm multiplies by an fp32
  word per slab (`gain_`, tile slices) instead of the immediate c. Only with real weights.
* `smollm --weights FILE --prompt id,id,...`: decode takes the KV cache from the golden prefill of the prompt
  (calibrated on the whole prompt, then the earlier tokens' k' and v are the cache) and decodes the last token
  at C = len - 1; `--prefill` runs the whole prompt as the TTFT program. `--gen K` continues greedily on the
  golden model, `--dump-logits` writes the chip's logits. New `load()` and `set_cache()` in
  `src/smollm_model.{h,cpp}`.
* `scripts/smollm_real.py` / `make smollm-real`: tokenizes 6 prompts (`pip install tokenizers`), runs an fp32
  numpy reference of SmolLM (no torch), runs the chip at 30 layers, and writes `results/smollm_real.{csv,md}`:
  chip token vs fp32 token, the chip token's rank in fp32, top-5 overlap, logit cosine, continuations.
* Checked on a fake checkpoint (same names and shapes, random bf16, norm gains 0.3 to 3): decode and prefill at
  30 layers are bit-exact and give the same token; the fp32 reference agrees with the int8 chip at 2 layers
  (cosine 0.997) and drifts at 30 random layers (cosine 0.959, rank 5). Random weights say nothing about
  real ones.
* Found on the way: constants calibrated on fewer tokens than are run overflow int32 (the golden model's
  check), hence calibrating on the whole prompt; the host continuation recalibrates each step.
* Open: run `make smollm-real` once the files are in `weights/`; cross-check the numpy reference against
  transformers once; if int8 activations (the residual stream is int8) lose the real model, look at
  per-channel weight scales or outlier handling.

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
