# Rohan's work log

## 2026-12-14: more room in MEM (freed buffers, short V^T, grouped attention fallback)

**Done, bit-exact, 0 violations: prefill now fits 960 tokens (was 640), decode fits context 2,559
(was 2,239, now all 8 KV chunks).** `make test` passes (new check: attention one KV group at a time,
every intermediate checked); full `make` run, only the SmolLM results changed, the frozen validation
summary is unchanged.

* Freed activation buffers (`src/smollm.{h,cpp}`: `free_act`, first-fit `act`, `live_`): prefill
  frees each buffer after its last reader. Measured peak per region 9 tc words per bank (the 9-head
  attention output), was 19 tc, for tc = 8 .. 80. Prefill activation area 18.19 -> 9.99 MB at
  tc = 40. Kept intermediates whose words were reused are skipped by the check (`stale`).
* Short V^T tiles (memory reason, not a paper number): a V^T tile only uses rows 0 .. 191 (3 KV heads
  of 64), so it is stored as 12 words per slice, not 20. LW reads the 12 words and then words 0 .. 7
  again as rows 192 .. 319; those A.V output lanes are zeroed by the lane mask already there. The
  LW emitter (`src/llama.cpp`) now cuts a short tile's last read to the words left (no change for
  tiles whose words divide 20). KV at C = 2,047: 46.1 -> 37.5 MB.
* Attention one KV group at a time (`attn_groups`, `--attn-groups 3`): the int32 score/max/sum
  buffers shrink from 9 tc to 3 tc words (2.5 MB at tc = 40), but the groups share them and run one
  after another: 400 tokens, 2 layers, 142,097 -> 186,978 cycles (+32%). So it is only a fallback:
  `main_smollm` compiles again with it if MEM runs short. No run in `results/` needed it.
* Ifetch bug fixed (`src/ifetch.cpp`, `Group::rsv`): a piece planned as an IQ's last one got no
  reserve for a later Ifetch; if items came after it (text Reads, unshared pieces), it overflowed
  ("piece 17 of MEM_E6 holds 253 B, planned 248 B"). Short V^T exposed it in the periodic test.
* Cost: decode +0.1 to 0.6% cycles, prefill +0.3 to 0.8% (two LW reads per slice for V^T).
  Decode C = 2,559: 93,527 cycles. Prefill 960 tokens / 40 per pass: TTFT 5,945,292 cycles, text
  21.10 MB; 1,000 / 1,040 / 1,080 / 1,120 run out of MEM for instruction text
  (`results/smollm_prefill.csv`, `results/smollm_decode.csv`).
* Text sharing measured (periodic, 2 to 8 layers): inside pass-body windows ~98% of refills are
  shared. Per pass, the gap between windows costs a fixed 88 vectors (one refill per MEM slice,
  ~28 KB) whatever the layer count, and each new KV chunk needs a new master body. Periodic 960
  tokens at 30 layers fails with "no MEM left to unshare": an unshared piece must get words on its
  own slice, and the busiest slices fill first, while the total is far from full.

* Merged raidul/onchip-argmax on top (conflicts in main_smollm.cpp, report.py, README, ARCHITECTURE:
  both sides kept; results regenerated with full `make`). Token time now runs to the argmax: 77,909
  cycles at C = 63, 93,114 at C = 2,047 (argmax 1,753); prefill 960: 5,946,918 cycles. `make test`
  passes, including the argmax tie check.

Open:
* `smollm --prefill 1280 --chunk 40 --periodic` (30 layers) segfaults in `Scheduler::place` called
  from the Ifetch search (also with the binary before this change). ASAN run pending.
* Next compiler round: unshared pieces onto another slice; one activation region (~5 MB); grouped
  attention with its own scratch per group so groups overlap.
* Then: finish real weights (per-lane requant, Raidul's study), repo
  move to p29-lpusim (Neal).

## 2026-12-13 (late night): shared instruction text for prefill passes

Not committed yet. **Done: `smollm --prefill N --periodic`, pass bodies share instruction text,
bit-exact, 0 violations.** Without `--periodic` nothing changes: decode, the default prefill (same
cycles, Ifetches and text as `results/smollm_prefill.csv`), the toy, the ResNets and the frozen
validation summary are identical. `make test` passes and now also runs a periodic prefill.

* Why: the TSP ISA has no branches, so a pass cannot loop; every pass carried its own copy of all
  30 layers' text, and text ran out of MEM at 720 tokens. Now the compiler makes every pass body of
  one KV chunk the same program, and the Ifetch planner lets later bodies fetch the earlier body's
  MEM words. The simulator checks every fetched byte, so sharing cannot silently break the program.
* Compiler (`src/smollm.{h,cpp}`): per pass a prologue (embedding, RoPE rows and chunk-mask word
  copied to fixed words), a 100-cycle gap, the body at a fixed cycle with fixed addresses only (the
  pass's K and V rows in short pass tiles, its V^T in one pass tile pair shared by all layers,
  attention over the chunk tiles plus the pass tile), then an epilogue (rows copied into the K and
  staging tiles; V^T at a chunk's end). Passes do not overlap.
* Ifetch (`src/ifetch.{h,cpp}`, `IfetchOptions::zones`): refills of a window copy the previous
  window's slice, words, streams and start; after planning every shared piece is byte-compared with
  the words it fetches and unshared (new words, Read address patched) if it differs; if a slice is
  full the driver plans again with those pieces unshared (`UnshareFull`). All of it only with zones.
* Bugs found on the way, all fixed: a chunk's last V rows never reached its V^T; unsharing patched
  only the first of a piece's two text Reads; unshared words in the other bank broke the bank rule
  (now same bank, or the other one only if it has no write in that cycle).
* Numbers (30 layers, 40 tokens per pass; `results/smollm_prefill_periodic.csv`, REPORT.md
  "Periodic prefill"): 320 tokens: text **3.89 MB vs 6.40 MB**, TTFT 2,159,565 vs 1,593,995 cycles;
  each further pass adds ~0.21 MB of text instead of ~0.8 MB. 640 tokens (run by hand, 7.5 min, not
  in `make`): text **7.06 MB vs 13.36 MB**, TTFT 4,536,377 vs 3,604,995 (+26%), bit-exact, 0
  violations. Pass tiles cost 2.1 MB of KV-area MEM (11.3 vs 9.2 MB). About 70% of refills in
  repeated bodies share; the rest differ (mostly the first body after a different gap) and get
  their own words.
* Still the largest prompt: 640. 720 and 960 (40 per pass) and 800 (20 per pass) run out of MEM:
  a third KV chunk adds 6.1 MB and the chip is already ~227 of 230.7 MB at 640. 720 at 32 per pass
  hits a compiler limit (A.V pipeline out of streams with 4 tiles).
* **2,048 tokens still does not fit, and text is not the reason any more.** At 2,048 the KV cache is
  46.1 MB (decode table) and the weights 173.2 MB, which leaves about 11 MB of 230.7 MB; the prefill
  activation area alone is 18.2 MB at 40 tokens per pass. Mohammad's "it won't fit" holds for a
  single-chip prefill program.
* Open: cheaper softmax max; on-chip argmax; real SmolLM weights; shrinking the prefill activation
  area (the next limit for long prompts); periodic mode with overlapping passes (software
  pipelining) to win back the TTFT.

## 2026-12-13 (night)

Not committed yet. **Done: SmolLM-135M prefill (TTFT) as one program, bit-exact.** Decode numbers,
the toy, the ResNets and the frozen validation summary are unchanged; `make test` passes.

* `smollm --prefill N --chunk tc`: N prompt tokens from an empty KV cache, tc tokens per pass (tc
  divides 320), all 30 layers per pass, then the last token's logits. Checked against a new golden
  prefill model (`golden_prefill` in `src/smollm_model.cpp`): the whole KV cache, the last pass's
  intermediates (every pass's with `--no-reuse`) and all logits. `--break` gives MISMATCH.
* Numbers (`results/smollm_prefill.csv`, REPORT.md "Prefill"): TTFT **1,593,995 cycles for 320
  tokens** (1.59 ms; 1,355,190 with 64 per pass) and **3,604,995 for 640** (3.6 ms, ~178k prompt
  tokens/s), 40 per pass. **Largest prompt: 640 tokens**; 720 does not fit, because instruction
  text runs out of MEM (no loops: each pass carries its own copy, 13.4 MB at 640).
* Where the time goes at 640: scores+max 36% (the softmax max over 320 lanes now takes four SXM
  pipelines of 9 tc vectors per layer and pass), softmax 16%, A.V 13%. Scores are recomputed in
  three sweeps instead of stored. Speedups to try next: a cheaper max, fewer recomputes.
* Mapping: ARCHITECTURE.md section 10 and `planning/smollm-plan.md`. Fixes needed only with tc
  tokens per pipeline, all for correctness (none tune against the paper): x / x1 / x2 in opposite
  banks, KV tiles out of the activation slices, embedding slab 0 through one East word.
* Shared code touched: `src/ifetch.cpp`/`ifetch.h`. The planner budgeted two NOPs before each
  refill; an IQ idle for more than 131,070 cycles needs more. It now counts them, and
  `IfetchOptions::fetch_reserve` (default 11, unchanged) can be raised; `smollm` retries with a
  larger reserve only when needed. ResNet programs are far shorter, so their cycles are identical
  (checked with `make resnet`).
* Files: `src/smollm.{h,cpp}` (setup / decode / prefill split, `attention_prefill`,
  `max_rounds`, `compile_prefill`, `compare_prefill`), `src/smollm_model.{h,cpp}`
  (`golden_prefill`, `rope_tables`), `src/main_smollm.cpp`, `scripts/smollm_runs.py` (prefill runs),
  `scripts/report.py` (`prefill_section`), `scripts/reproduce.sh`, `Makefile` (`make test` runs two
  prefill checks), README, ARCHITECTURE, plan, results.
* Open: real SmolLM weights; on-chip argmax; a cheaper prefill max; longer prompts (needs loops or
  shared instruction text across passes).

## 2026-12-13 (evening)

Not committed yet. `make test` passes (it now includes a SmolLM run). The toy is unchanged
(prefill 6,374 cycles, decode 4,355.9 per token, both bit-exact), and the frozen validation
summary in REPORT.md is unchanged.

* Added `AGENTS.md` (shared rules for all three agents) and a `CLAUDE.md` that imports it.
* **Done: one SmolLM-135M decode token as one scheduled program.** The real shapes (d 576,
  30 layers, GQA 9/3 heads of 64, FFN 1536, vocab 49152, tied head), random int8 weights, and a
  random KV cache of C tokens preloaded into MEM. It's bit-exact against a new integer golden model
  with 0 violations at every context tested. `src/llama.{h,cpp}` are free to edit again.
  * Numbers (`results/smollm_decode.csv`, REPORT.md "SmolLM-135M decode token"): **76,051 cycles
    per token at C = 63, 91,332 at C = 2,047** (76 to 91 us at 1 GHz, 13,149 to 10,949 tokens/s).
    Each 320-token KV chunk adds about 2,550 cycles.
  * **Largest context: 2,240 tokens** (C = 2,239, 7 KV chunks). An 8th chunk runs out of MEM. At
    C = 2,047: weights 173.2 MB, KV 46.1 MB, text 0.8 MB, activation and constant area 4.6 MB.
  * Breakdown at C = 2,047: scores+max 21% (the SXM rotation tree for the softmax max over 320
    lanes, depth ~700 per layer), softmax 16%, gate,up 10%, V^T 9%. Weights stream at only
    ~1.9 TB/s, so a decode token is latency-bound, not bandwidth-bound (relevant to the DRAM study).
  * Mapping: `planning/smollm-plan.md` and ARCHITECTURE.md section 10. In short, Q goes as 3
    words with heads grouped by KV head, so GQA needs no lane moves. There's a K tile per 320
    tokens. V^T is rebuilt from a token-major staging tile (192 ABCs per layer). RoPE uses one
    shared permutation tile, not rotated weight copies.
  * Files: new `src/smollm_model.{h,cpp}` (golden), `src/smollm.{h,cpp}` (compiler),
    `src/main_smollm.cpp`, `scripts/smollm_runs.py`, `planning/smollm-plan.md`. Changed:
    `src/llama.h` (`private:` -> `protected:`; `Tile::bases`, a base address per slice, unused by
    the toy), `src/llama.cpp` (LW and `wr_tile` use `Tile::at(s)`), `src/Makefile`, `Makefile`
    (`make smollm`; `make test` runs 2 layers at C = 700 with every intermediate checked),
    `scripts/reproduce.sh`, `scripts/report.py` (new SmolLM section after the decode section),
    README.md, ARCHITECTURE.md.
  * Checks: `smollm --break` changes one row of Wq after the MEM image is built and must end in
    MISMATCH; it does, and the first wrong intermediate is that layer's q.
  * Bugs met on the way: two writes to one slice in one cycle (fixed by per-slab buffers and three
    group buffers for the masked q); one base address per tile wasted 11% of MEM (36 slices per
    side is not a multiple of 16; fixed with per-slice bases).
* Open: prefill (TTFT) as a second program; real SmolLM weights; on-chip argmax. The memmap
  estimate (`results/smollm_memmap.md`, 1,600 tokens) is now superseded by the measured 2,240.

## 2026-12-13 (afternoon, while Rohan was away)

Not committed yet. Tests pass, every run below is bit-exact with 0 violations, and the prefill
toy (6,374 cycles) and ResNet-50 (50,041 cycles, bit-exact) are unchanged.

Done:

* **`make memmap`** runs `scripts/smollm_memmap.py`, and `scripts/reproduce.sh` now regenerates
  `results/smollm_memmap.md` as part of `make`. The memmap CSV is now written with LF line endings.
* **Toy Llama decode with the KV cache** (`llama --prefill P`; `src/llama.{h,cpp}`,
  `src/main_llama.cpp`). The compiler runs passes. Pass 0 prefills tokens [0, P), and each later
  pass decodes one token. The weights and each layer's K, X and V^T tiles (the KV cache) are
  allocated once. A pass writes its token's K and X rows and rebuilds V^T on the MXM (320 ABCs per
  layer). A decode pass may not start before the previous pass's logits are written. Tokens are
  given (teacher forcing), since the schedule does not depend on them. Each step is checked against
  the same rows of the prefill golden model, which causal attention makes identical.
  * 2 layers: **4,356 cycles per decode token** (4,330 to 4,378 over the steps), about 2,000 per
    layer plus 340 fixed. That's 44 times a prefill token (6,374 / 64 = 100). 1 layer: 2,345;
    4 layers: 8,369; no softmax max: 3,629.
  * Breakdown (`results/REPORT.md`, "Decode with the KV cache"): every operator handles one vector,
    so it adds its pipeline depth, and 79% of depth is stream-register hops. Biggest per layer:
    scores + SXM max 429, V^T rebuild 336 (the only throughput-bound step), A.V + O 250. Every
    token reloads 49 tiles (5.0 MB).
  * Against PyTorch's own KV-cache decode (`scripts/llama_ref_check.py --prefill 32`, run with
    `~/miniconda3/bin/python`, which has torch): cosine 0.9959 and 0.9893, top-1 0.906 and 0.812
    (init std 0.02 and 0.08). The same as the prefill comparison, so decode adds no error.
  * Runs and report: `scripts/llama_runs.py` writes `results/llama_decode.csv` and
    `results/llama_decode_stages.csv`, and `scripts/report.py` has a new decode section. Docs:
    ARCHITECTURE section 9, README.
  * `--softmax mxm` refuses to decode (its max tree spans all 64 queries). The SXM and "none"
    variants work.
* **Ifetch fix (shared with ResNet, `src/ifetch.cpp`).** Decode failed with "refill cannot fit in
  VXM.alu0". Each refill carries an 11 B reserve for the next refill's fetch-way entries, but only
  4 to 8 B of it were ever credited back. With about 170 refills on one IQ the phantom bytes passed
  640 B. A later refill now credits each earlier refill's full reserve. Simulator::check_text still
  re-checks every chunk, and decode passes it (0 underflows, 0 overflows). **Side effect:** ResNet
  cycles and bit-exactness are unchanged, but the Ifetch stats change (ResNet-50 needs 184 refills
  instead of 192; 101: 463 instead of 516; 152: 785 instead of 888). I did NOT rerun `make`, so the
  committed `results/resnet*_summary.json` and the Ifetch line in REPORT.md still show the old
  stats. Run `make` to refresh them. The frozen validation table does not use these stats.
* `src/main_llama.cpp`: `--ifetch-headroom N` (MEM IQ headroom for text Reads, default 48). Added
  while debugging. Unused by default.
* `scripts/llama_ref.py` `decode()` now works on transformers < 5 too (falls back to
  `DynamicCache()`). The repo pins 5.26, where nothing changes.
* **DRAM plan draft:** `notes/dram-plan.md`. Limit study by deepening each MEM slice
  (`kBankWords`), with the 16-bit Gather address limit (8x) to check first. Experiments in order.
  The toy's numbers: weights alone moved per decode token need 0.71 TB/s at today's rate.

Ideas for padding and layout (not done, per instructions):

* Packing the toy's X tile and V^T differently could avoid rebuilding all 320 V^T rows per token.
  The plan's staging-tile transpose touches only the tail tile.
* Weight tiles are reloaded every token because 4 planes cannot hold a layer. Keeping the LM head or
  the ones tile resident would save little. The real lever is batching.

Open:

* Run `make` to refresh the results after the Ifetch fix (ResNet Ifetch stats), then commit.
* SmolLM as one program (GQA, 576 -> 640, 30 layers, multi-tile softmax max, buffer reuse,
  tile-anywhere allocator).
* Move to p29-lpu: waiting on Mohammad. Jinkwon intro: waiting on Mohammad.

## 2026-12-13

Mohammad's email (13 Dec) set the plan: freeze validation, SmolLM memory map, delete
`c-cpp.yml`, move to `alian-research-group/p29-lpu`, LLMSim comparison with Jinkwon, then a
one-page DRAM plan.

Done (committed in 9df5f91):

* **Validation summary.** New section at the top of `results/REPORT.md`, generated by
  `validation_section()` in `scripts/report.py` from the result files. It lists every comparison
  with the paper, its gap and our best explanation, and it explains the stage-3 question. Our
  stage-2 and stage-3 blocks are 37% and 27% slower than the block costs the paper's
  ResNet-101/152 numbers imply. The rest of ResNet-50 is 3.8K cycles faster than the paper's, so
  the 2% ResNet-50 match comes partly from cancellation. The paper's stage-2 block (1,884 cycles)
  is shorter than our MXM floor for it (1,960), which points at our channel padding. The faster
  rest likely comes from conv1 done as host im2col and host I/O being excluded. Both are
  hypotheses: check the paper's text for what its 49 us includes.
* **SmolLM memory map.** `scripts/smollm_memmap.py --bin <build>/llama` writes
  `results/smollm_memmap.md` and `.csv`. Weights: 134.5 MB real, 185.1 MB as tiles (+38%; RoPE
  weight copies are 18.4 MB of it). As planned, the largest context that fits is 1,600 tokens, not
  2,048. The next KV step misses by 1.5 MB, and 7.1 MB of the map is estimated, so that limit is
  provisional. Dropping the RoPE copies gives 2,560. Today's bump allocator never frees buffers,
  so SmolLM needs buffer reuse. With tiles confined to fixed 16-slice groups, only 960 tokens fit.
* **Allocation log.** `src/llama.cpp` prints every MEM allocation to stderr when `LPU_MEMMAP=1`
  is set. With the variable unset, nothing changes.
* Deleted `.github/workflows/c-cpp.yml` (Mohammad: it requires package hashes that
  requirements.txt does not have). `c-cpp-x.yml` stays.
* Neal's `llama --ref` / `make ref-check` wiring was committed separately (6b3064d).

Open:

* Move to p29-lpu: waiting on Mohammad (separate `p29-lpusim` repo as a submodule, or merged
  history). Neal is PoweredJay. "Powered Jay" and the "Jay Walker" eduroam identity are his
  commits.
* Waiting on Mohammad's Slack intro to Jinkwon (LLMSim).
