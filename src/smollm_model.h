// smollm_model.h - SmolLM-135M shapes (d 576, 30 layers, 9 query heads and 3 KV heads of 64, FFN 1536,
// vocab 49152, tied embeddings) with random int8 weights, and an integer golden model of one decode
// token at position C, given a KV cache of the C earlier tokens. The layout is the standard one
// (head h = lanes 64h .. 64h + 63, query head h reads KV head h / 3); how the compiler maps it onto
// the chip (smollm.h) is not visible here.
//
// Arithmetic: as the toy (llama_model.h), with every rounding defined:
//   linear    y = sat8((sum W x * Ma + res * Mr + 2^(S-1)) >> S), int32
//   RMSNorm   n = sat8(round((f(x) * rsqrt(f(max(sum x^2, 1)))) * c_norm))
//   RoPE      q' = sat8((q * cos8 + rot(q) * sin8 + 64) >> 7), rot = rotate_half of the int8 q,
//             saturating (-(-128) = 127)
//   softmax   s_f = q'_h . k'_f (f = 0 .. C),  m = max_f s_f,  e = round(exp(f(s - m) * c_score) * 32639)
//             r = rsqrt(f(max(sum e, 1))),  p = sat8(round((f(e) * (r * r)) * 128))
//   SwiGLU    h = sat8(round((tanh(f(g) * c_tanh) + 1) * (f(g * u) * c_glu)))
// Vectors are padded to whole 320-lane slabs (d 640, FFN 1600, vocab 49280); padded weight rows and
// columns are zero, so padded lanes stay zero.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "llama_model.h"

namespace lpu {
namespace smol {

using llama::Mat;
using llama::Requant;

inline constexpr int kDm = 576, kDp = 640, kQHeads = 9, kKvHeads = 3, kHd = 64, kKv = kKvHeads * kHd;   // kKv = 192
inline constexpr int kFf = 1536, kFfp = 1600, kVocab = 49152, kVocabP = 49280, kLayers = 30;
inline constexpr int kGroup = kQHeads / kKvHeads;   // query heads per KV head
inline constexpr float kExpScale = 32639.0f;       // e = 127 * 256 + 127 at the maximum

struct LayerW {
    Mat wq;          // [576][640]
    Mat wk, wv;      // [192][640]
    Mat wo;          // [640][576], rows >= 576 zero
    Mat gate, up;    // [1600][640], rows >= 1536 zero
    Mat down;        // [640][1600], rows >= 576 and columns >= 1536 zero
    float sq = 1, sk = 1, sv = 1, so = 1, sgate = 1, sup = 1, sdown = 1;
    float c_norm1 = 1, c_norm2 = 1, c_score = 1, c_tanh = 1, c_glu = 1;
    Requant rq, rk, rv, rat, ro, rgate, rup, rdown;
    Mat kc, vc;      // KV cache [ctx][192]: k' (after RoPE) and v of tokens 0 .. ctx - 1
};

struct Net {
    std::vector<LayerW> layers;
    Mat embed;                 // [49280][640], also the LM head (tied)
    float s_embed = 1, c_norm_f = 1;
    int ctx = 63;              // C: earlier tokens in the cache; the decoded token is at position C
    Mat cos8, sin8;            // [64]: RoPE at position C, per lane of a head
    // Final RMSNorm gain per lane [576] (real weights, load()); empty = none (random weights). With a gain
    // the final norm is n = f2i8(v * g_i), g_i = c_norm_f * gain_i in fp32 (gain_c, set by calibration).
    std::vector<float> gain_f, gain_c;
};

struct LayerTrace {
    Mat n1, q8, k8, v8;        // [640], [576], [192], [192]
    Mat q, k;                  // after RoPE: [576], [192]
    std::vector<std::int32_t> smax;   // [9]
    Mat p;                     // [9][ctx + 1]
    Mat at;                    // [576]
    Mat x1, n2, g, u, h, x2;   // [640], [640], [1600] x 3, [640]
};
struct Golden {
    std::vector<LayerTrace> layers;
    Mat x0, nf;                         // [640]
    std::vector<std::int32_t> logits;   // [49280]
};

// Prefill of tokens [0, N) from an empty cache (the prompt): [N][cols] row-major. Layers whose trace is not
// kept have only k and v (the KV cache the chip writes); logits are the last token's.
struct PrefillLayer {
    Mat k, v;                                  // [N][192]: k' after RoPE, v
    Mat n1, q8, k8, q, at, x1, n2, g, u, h, x2;  // kept layers only
    std::vector<std::int32_t> smax;            // [N][9], kept layers only
};
struct PrefillGolden {
    std::vector<PrefillLayer> layers;
    Mat x0;                                    // [N][640]
    Mat nf;                                    // [640], last token
    std::vector<std::int32_t> logits;          // [49280], last token
    Mat cos8, sin8;                            // [N][64]: RoPE per position
};

// Random weights (seed), a random KV cache of ctx tokens per layer.
Net build(int layers, int ctx, unsigned seed);
// The real SmolLM-135M from scripts/smollm_export.py's file (the first `layers` layers), with an empty KV
// cache; set_cache() fills it from a prefill (the real prompt's k' and v) and sets RoPE for position ctx.
Net load(const std::string& path, int layers);
void set_cache(Net& net, const struct PrefillGolden& pre, int ctx);
// One decode token; calibrate = true first picks every scale constant from this input.
Golden golden(Net& net, int token, bool calibrate);
// RoPE tables [n][64] for positions 0 .. n - 1 (int8, 127 cos / sin).
void rope_tables(int n, Mat* cos8, Mat* sin8);
// Prefill of the prompt; calibrate as above. Layers >= keep_from_layer keep their whole trace.
PrefillGolden golden_prefill(Net& net, const std::vector<int>& tokens, bool calibrate, int keep_from_layer);

}  // namespace smol
}  // namespace lpu
