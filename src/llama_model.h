// llama_model.h - toy Llama-style decoder (RMSNorm, RoPE attention, SwiGLU, residuals): random
// weights, calibrated scales and an independent golden reference. Prefill only: one pass over
// kT tokens with a causal mask.
//
// Numbers: int8 activations and weights, int32 sums, fp32 for the nonlinear steps. Every rounding
// is defined here, and the cycle simulator must reproduce every intermediate bit for bit:
//   linear    y = sat8((sum W x * Ma + res * Mr + 2^(S-1)) >> S), int32
//   RMSNorm   n = sat8(round((f(x) * rsqrt(f(max(sum x^2, 1)))) * c_norm))   (gain = 1; would fold into weights)
//   RoPE      q' = sat8((q * cos8 + rot(q) * sin8 + 64) >> 7)
//   softmax   s = q'.k' + (key after the query ? -2^30 : 0)                (int32, causal mask)
//             m = max of s over the keys of one head                       (int32, cross-lane)
//             e = round(exp(f(s - m) * c_score) * c_exp)                   (15-bit fixed point)
//             r = rsqrt(f(max(sum e, 1)));  p = sat8(round((f(e) * (r * r)) * 128))
//   SwiGLU    h = sat8(round((tanh(f(g) * c_tanh) + 1) * (f(g * u) * c_glu)))
// Softmax subtracts the per-head maximum before exp, so exp never sees a positive argument and the
// largest e is always c_exp: no clip, and the 15 bits are used whatever the size of the scores.
// That is Net::softmax = Softmax::Sxm, the default (the maximum is taken on the SXM). Two other
// variants are kept for comparison, both with z = f(q'.k') * c_score and mask = key after the query ? 0 : 1:
//   Softmax::Mxm   m = max over the keys up to the query of sat8(round(z * 4))   (no SXM: token-major
//                  score pass, lane-wise max on a 1/4 grid, so the max must lie in [-32, 31.75])
//                  e = round(exp(min(z + f(m) * -0.25, 1/8)) * c_exp) * mask,  c_exp = 32639 / exp(1/8)
//   Softmax::None  e = round(exp(min(z, 8)) * c_exp) * mask,  c_exp = 32639 / exp(8)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model.h"

namespace lpu {
namespace llama {

inline constexpr int kD = 320, kHeads = 5, kHeadDim = 64, kT = 64, kHidden = 960, kVocab = 640;
static_assert(kHeads * kHeadDim == kD && kHeads * kT == kD, "one vector holds all heads' scores");
inline constexpr std::int32_t kMaskBias = -(1 << 30);   // added to masked scores; |q.k| < 2^21
inline constexpr float kExpScale = 32639.0f;            // c_exp: e = 127 * 256 + 127 at the maximum
inline constexpr float kClip = 8.0f;                    // Softmax::None: scores are clipped from above
inline constexpr float kMaxGrid = 4.0f;                 // Softmax::Mxm: the max is round(z * kMaxGrid) / kMaxGrid
inline constexpr float kClipGrid = 0.5f / kMaxGrid;     // Softmax::Mxm: z - m/4 <= 1/8 unless the max saturates
enum class Softmax { None, Mxm, Sxm };

using Mat = std::vector<std::int8_t>;   // row-major [rows][cols]

struct Requant { std::int32_t Ma = 1, Mr = 0; int S = 1; };

struct LayerW {
    Mat wq, wrq, wk, wrk, wv, wo;       // [320][320]; wrq/wrk = rows of rot(Q), rot(K)
    Mat gate, up, down;                 // [960][320], [960][320], [320][960]
    float sq = 1, sk = 1, sv = 1, so = 1, sgate = 1, sup = 1, sdown = 1;   // weight scales
    float c_norm1 = 1, c_norm2 = 1, c_score = 1, c_tanh = 1, c_glu = 1;
    Requant rq, rk, rv, rat, ro, rgate, rup, rdown;
};

struct Net {
    std::vector<LayerW> layers;
    Mat embed;                          // [vocab][320]
    Mat head;                           // [vocab][320]
    float s_embed = 1, s_head = 1;
    float c_norm_f = 1, c_exp = 1;
    int vocab = kVocab;                 // rows of embed and head; a multiple of 320
    Softmax softmax = Softmax::Sxm;     // how the softmax gets its per-head maximum (see above)
    Mat cos8, sin8;                     // [kT][320]
};

// Everything the simulator run is compared against: [kT][cols] int8, except vt = [320][320].
struct LayerTrace {
    Mat n1, q, k, vt, ehi, elo, p, at, x1, n2, g, u, h, x2;
    std::vector<std::int32_t> smax;   // Sxm: [kT][320], the head's maximum masked score in every lane of the head
    Mat mx;                           // Mxm: [320], the max on the 1/4 grid, lane (h, t) = head h, query t
};
struct Golden {
    std::vector<LayerTrace> layers;
    Mat x0, nf;
    std::vector<std::int32_t> logits;   // [kT][vocab]
    std::vector<float> fp_logits;       // [kT][vocab]: the float32 run of the same (int8) weights
    double fp_cosine = 0, fp_top1 = 0;  // against a float32 run of the same network
};

Net build(int layers, unsigned seed);
std::vector<int> random_tokens(unsigned seed);
// Weights and a prompt exported from the PyTorch reference (scripts/llama_ref_check.py writes the
// file): float32 weights of a Hugging Face LlamaForCausalLM with the toy shapes, quantized here to
// int8 per matrix like build() does. The LM head is tied to the embedding table. *tokens = the
// kT prompt tokens in the file.
Net load_ref(const std::string& path, std::vector<int>* tokens);
// calibrate = true first picks every scale constant from this input.
Golden golden(Net& net, const std::vector<int>& tokens, bool calibrate);

}  // namespace llama
}  // namespace lpu
