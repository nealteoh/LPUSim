# LLM plan additions (a) and (c): KV-cache decode, and the weight-swap cost on the attention path

Owner: Rohan. Adds the advisor's items (a) and (c) to the LLM plan. Items (b), (d) and (e) are owned by
Neal (b, d) and Raidul (e); the places where this design affects them are marked **→ (b)/(d)/(e)**.

Every cycle count below is a simulated, bit-exact run (`make llm`, about 5 s), written to
`results/llm_kv.md` and `results/llm_kv_runs.csv`. Each run is one matmul, compiled and scheduled
on its own, with weight tiles that stream from MEM by LW and are installed by IW. A K or Vᵀ cache
tile is loaded the same way. **Every number uses the project's weight-swap model: IW = 1 cycle, and
a plane may not swap until 20 cycles after its last multiply (the drain). Both are assumptions [A],
not fitted to the paper.** Each table also gives the result with a free swap (IW = 1, no drain).

Model shapes are in `planning/llm_configs.json`. SmolLM-135M comes from its Hugging Face config. The
toy entry is a stand-in (multiples of 320, as on the 11/18 slides): d_model 320, 2 layers, 5 heads
x 64, FFN 960, vocab 3,200. Swap in the plan's toy config if it differs and rerun `make llm`.

## The one hardware fact the layout follows from

A loaded weight word is one **output row**: the MXM computes `y[f] = W[f] · x`, summing across the
320 lanes (`src/lpusim.cpp`, ABC). So the dimension being summed over must lie across lanes in both
the weight words and the streamed vector.

* Scores `s_t = k_t · q` sum over head dims. **K can stay in its natural layout**: one word per
  token, head dims across lanes. Install a K tile (320 tokens) as weights and stream q, masked to
  one head. The output has one score per token, **tokens across lanes**.
* The output `o_j = Σ_t p_t v_t[j]` sums over tokens. That needs **Vᵀ**: one word per head dim, 320
  tokens across lanes. Install a Vᵀ tile as weights and stream p of one head. The output has head
  dims across lanes, which is the layout the O projection needs.

## (a) Decode with a KV cache

### Cache layout in MEM (per layer, per KV head group of ≤ 320 lanes)

A cache tile has the same shape as a weight tile: 320 words spread over the 16 weight slices of
one hemisphere (row f is on slice f mod 16, at address base + f / 16), so one LW reads it at full
rate.

| buffer | word | lanes | tile | written per decode step |
|---|---|---|---|---|
| **K cache** | one token | its kv head dims (SmolLM: 3 x 64 = 192 of 320) | 320 tokens | 1 word (token t goes to slice t mod 16) |
| **Vᵀ cache** | one head dim | 320 tokens | 320 rows = dims, plus one all-ones row | the whole tail tile, see below |
| **V staging S** | one token | its kv head dims | the current (last) tile only | 1 word |

* **Ones row.** Row `d_kv` of every Vᵀ tile is all ones, so the same ABC that computes `Vᵀ p` also
  returns `Σ p`, the softmax denominator, at no extra cost. SmolLM has room for it (192 + 1 ≤ 320).
  The stand-in toy (5 x 64 = 320) does not; it needs a 4-head group or one more ABC against a ones
  tile.
* **Appending to Vᵀ.** A new token touches every word of Vᵀ (one lane each). That is a cross-lane
  scatter, which needs either the SXM or the MXM. **Plan: the MXM.** Each step, write v to the
  staging tile S (token-major, 1 word). Install S as weights and stream the unit vectors e_0 …
  e_{d_kv−1} (constants in MEM). Output j is `S · e_j` = row j of the transposed tail, which gets
  written over the tail tile of Vᵀ. When the tail tile fills (every 320 tokens), it is final and S
  is reused.
* **Tiles are allocated whole**, so a 64-token context costs the same as 320.
* **Hemispheres.** Layers alternate between hemispheres, so each layer's cache sits next to the
  planes that run it and capacity is balanced.

### Per-step dataflow, one layer (no SXM op)

1. **QKV projection with RoPE folded in.** `rotate_half` is a fixed permutation with signs, so it is
   multiplied into the weights offline. The projection outputs q, rot(q), k, rot(k) and v, each
   padded to whole words so q and rot(q) share lanes. RoPE is then lane-wise VXM work:
   `q·cos_t + rot(q)·sin_t`, with cos/sin tables in MEM (one word per position). This costs extra
   output columns: SmolLM goes from 3 to 7 output tiles.
2. Write k into K word t and v into S word t. Transpose S into the Vᵀ tail (`d_kv` ABCs).
3. **Scores.** LW each K tile; ABC once per q head with q masked to that head's lanes.
4. **Softmax, lane-wise in the VXM.**
   - Mask lanes > t of the tail tile to −∞. Unused rows of K hold zeros, which would otherwise score
     0 and leak probability. **→ (d)**
   - Subtract the max, then exp.
   - **→ (d):** with tokens across lanes, the max is a **cross-lane** reduction. Across tiles it is a
     lane-wise VXM max; the last step over 320 lanes needs an SXM shift tree of about 9 shift+max
     steps per head. That is the only SXM use in decode. The simulator now executes SXM ops, and the
     toy Llama does this max for a 64-token prefill with 3 round trips (rotations by w, 2w, 3w lanes
     for w = 1, 4, 16 inside each 64-lane head): +867 cycles, 15.7% (`results/REPORT.md`).
     The alternative, q as weights with token-major scores, makes the max lane-wise but then needs a
     transpose of p, a cross-lane step on every token.
5. **Output.** LW each Vᵀ tile; ABC with p of each head. Sum the partial products over tiles in
   the VXM; the ones row gives Σp. Divide in the VXM. (There is no reciprocal op in Table I; RSqrt
   squared works.)
6. **GQA.** The 3 q heads that share a kv head produce outputs on the same lanes, so they can't be
   summed into one vector. They stay as 3 vectors, and Wo is split offline into 3 K-chunks, one per
   q head within a group. SmolLM's O projection becomes [960 x 640] (6 tiles instead of 4). With
   plain MHA (the toy) the heads' lanes don't overlap, so mask and sum gives one vector.
7. O projection, residual, RMSNorm, gate+up, SiLU, down, residual. All weight tiles are re-streamed
   every token: decode is the M = 1 end of the roofline.

### Measured cost per token (SmolLM-135M, swap model above, 1 GHz)

| context | weight streaming | attention (scores + output + Vᵀ append) | tokens/s @ 1 GHz | @ 0.9 GHz |
|---:|---:|---:|---:|---:|
| 320 | 32,604 cycles | 16,500 (34%) | 20,365 | 18,328 |
| 1,024 | 32,604 | 15,570 (32%) | 20,758 | 18,682 |
| 2,048 | 32,604 | 19,080 (37%) | 19,348 | 17,414 |

These are first-order estimates for checking the layout, not the (e) results:
- Each matmul is a separate program, so the sums are **upper bounds**. On ResNet-50, letting layers
  overlap saved about 11%.
- They **leave out the VXM work**: RMSNorm, RoPE, softmax, SiLU and the residual adds.

**→ (e):** Raidul's per-operator breakdown replaces these with a full program and adds the VXM ops.
The Vᵀ append is a fixed 214 cycles per layer per token (6.4K cycles per token over 30 layers),
the largest single attention cost below about 1,000 tokens. That makes it the first thing to
optimize, for example by spreading its 192 ABCs over 4 planes or batching the transpose.

### Capacity: does SmolLM-135M fit on one chip?

MEM is 88 slices x 8,192 words x 320 B = 230.7 MB. Weights padded to 320 x 320 tiles (with RoPE
copies and the split Wo) take 185.1 MB.

| context | KV cache, 30 layers | weights + KV | fits |
|---:|---:|---:|---|
| 320 | 6.1 MB | 191.3 MB | yes |
| 1,024 | 24.6 MB | 209.7 MB | yes |
| 2,048 (model max) | 43.0 MB | 228.1 MB | yes, with 2.6 MB left for activations, gather maps and program text |

The full 2,048-token context is tight. If it doesn't fit once activations are counted, there are two
fallbacks:
1. Drop the RoPE copies and use the SXM for `rotate_half`. QKV goes from 14 to 6 tiles per layer,
   saving 240 tiles, about 25 MB.
2. Pack K more densely: only 192 of 320 lanes per word are used.

## (c) The weight-swap cost on the attention path

Prefill installs runtime data as MXM weights: the prompt X (to make Vᵀ without the SXM), K tiles
(scores) and Vᵀ tiles (output). Decode installs K, Vᵀ and the staging tile S. Each install is an
LW + IW on the attention path. The tables report **swap = cycles(swap model) − cycles(free swap)**
for the same program, which is the part of the swap the schedule can't hide.

**Result: the swap is almost entirely hidden on the attention path.** In the swap model the only
cost that can reach the critical path is the 20-cycle drain, and it is exposed only when a plane
runs two multiply rounds back to back with enough rows that the next tile is already waiting.

* **Decode: 0 cycles** on every attention op (scores, output, Vᵀ append) at every context, for both
  models, and at most 1 cycle per weight projection. Decode streams few rows per tile (M = 9 q
  heads), so a plane always waits longer for its next tile than the drain lasts.
* **Prefill, prompts up to 320 tokens: 0 cycles.** Each attention matmul installs at most one tile
  per plane, so there is no second round for the drain to delay.
* **Prefill, 1,280-token prompt (SmolLM): +20 cycles (3.8%)** for building Vᵀ from X (8 tiles,
  so two rounds per plane, 192 rows each); scores and output still 0 (4 tiles, one per plane).
  Longer prompts have more rounds per plane and pay 20 cycles per extra round. Prompts of 1,600
  tokens and longer don't fit the single-matmul test harness yet, so that cost is not measured.

**Caveat for the advisor.** This replaces the earlier result (+1.4 to 1.7% per token), which came
from IW = 10 fitted to Fig. 9. Under that model the swap also delayed the next weight load, which
decode is limited by. The drain model does not, so the answer to (c) depends on which model is
right; neither is measured on the chip. The drain value is also untested on the attention path in a
full program: back-to-back attention matmuls on the same plane could expose it where these
separate-program runs don't. → (e)

## Not done yet / open items

* **Cross-lane max for softmax (d).** Done in the toy Llama prefill (64 keys per head, SXM lane
  shifts + Select, bit-exact). Not done for this decode layout, where a head's keys span several
  320-lane tiles: that needs a lane-wise max across tiles first, then a tree over 320 lanes.
* **VXM ops (RMSNorm, RoPE, softmax, SiLU):** timed in the toy Llama's per-operator breakdown
  (`results/REPORT.md`, prefill). Not yet timed for decode with this KV-cache layout. **→ (e)**
* **One KV head group of ≤ 320 lanes.** Both models fit, but bigger models need several groups, and
  the script stops if a config needs more.
* **No end-to-end check of this KV-cache layout yet.** This is the layout and per-op timing. Raidul
  now has a toy Llama running in the simulator (`make llama`); the next step is to run decode with
  this cache layout there and check logits against the PyTorch reference. **→ (b)** The reference
  should dump K, V and the logits for each step so the cache contents can be checked as well.
