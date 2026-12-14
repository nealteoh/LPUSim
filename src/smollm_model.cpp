// smollm_model.cpp - see smollm_model.h. The helpers follow llama_model.cpp's definitions exactly
// (same calibration, same roundings), so the two models share the simulator's semantics.
#include "smollm_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace lpu {
namespace smol {
namespace {

using I64 = std::int64_t;
constexpr I64 kI32 = 2147483647LL;
std::size_t U(int i) { return static_cast<std::size_t>(i); }

// rows x cols normals with std 1 / sqrt(cols), quantized per matrix to int8 (max / 127), placed in the
// top-left corner of a zero [prow][pcol] matrix.
Mat weights(std::mt19937& rng, int rows, int cols, int prow, int pcol, float* scale, float gain = 1.0f) {
    std::normal_distribution<float> d(0.0f, gain / std::sqrt(static_cast<float>(cols)));
    std::vector<float> w(U(rows) * U(cols));
    float m = 0;
    for (float& x : w) { x = d(rng); m = std::max(m, std::fabs(x)); }
    *scale = m / 127.0f;
    Mat q(U(prow) * U(pcol), 0);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            q[U(r) * U(pcol) + U(c)] = static_cast<std::int8_t>(std::lround(w[U(r) * U(cols) + U(c)] / *scale));
    return q;
}

float p999(std::vector<float> v) {
    for (float& x : v) x = std::fabs(x);
    auto k = v.begin() + static_cast<long>(v.size() * 999 / 1000);
    std::nth_element(v.begin(), k, v.end());
    return std::max(*k, 1e-9f);
}
std::int8_t f2i8(float x) { return static_cast<std::int8_t>(std::max(-128.0f, std::min(127.0f, std::nearbyint(x)))); }
std::int8_t sat8(int v) { return static_cast<std::int8_t>(std::max(-128, std::min(127, v))); }

I64 chk(I64 v) {
    if (std::llabs(v) > kI32) throw std::runtime_error("smollm golden: int32 overflow");
    return v;
}
std::int8_t requant(I64 acc, int res, const Requant& r) {
    const I64 s = chk(chk(chk(acc * r.Ma) + chk(I64(res) * r.Mr)) + (1LL << (r.S - 1)));
    return static_cast<std::int8_t>(std::max<I64>(-128, std::min<I64>(127, s >> r.S)));
}
// y[out] = W [out][in] x[in]
std::vector<I64> matvec(const Mat& W, int out, int in, const Mat& x) {
    std::vector<I64> y(U(out), 0);
    for (int o = 0; o < out; ++o) {
        std::int32_t s = 0;
        const std::int8_t* w = &W[U(o) * U(in)];
        for (int i = 0; i < in; ++i) s += w[i] * x[U(i)];
        y[U(o)] = s;
    }
    return y;
}
float calibrate(Requant* r, const std::vector<I64>& acc, float s_acc, const Mat* res, float s_res) {
    std::vector<float> real(acc.size());
    I64 mx = 1;
    for (std::size_t i = 0; i < acc.size(); ++i) {
        real[i] = static_cast<float>(acc[i]) * s_acc + (res ? static_cast<float>((*res)[i]) * s_res : 0.0f);
        mx = std::max<I64>(mx, std::llabs(acc[i]));
    }
    const double so = p999(real) / 120.0;
    for (int S = 24; S >= 1; --S) {
        const I64 Ma = std::llround(s_acc / so * std::ldexp(1.0, S)), Mr = res ? std::llround(s_res / so * std::ldexp(1.0, S)) : 0;
        if (mx * Ma + 128 * Mr + (1LL << (S - 1)) > kI32) continue;
        r->Ma = static_cast<std::int32_t>(std::max<I64>(1, Ma));
        r->Mr = static_cast<std::int32_t>(Mr);
        r->S = S;
        return static_cast<float>(so);
    }
    throw std::runtime_error("smollm calibration failed");
}
Mat apply(const Requant& r, const std::vector<I64>& acc, const Mat* res) {
    Mat y(acc.size());
    for (std::size_t i = 0; i < acc.size(); ++i) y[i] = requant(acc[i], res ? (*res)[i] : 0, r);
    return y;
}

// x [640] -> n [640]; the scale constant is calibrated on the 576 real lanes.
Mat rmsnorm(const Mat& x, float* c, bool calib, float* scale) {
    std::int32_t s = 0;
    for (std::int8_t v : x) s += v * v;
    const float r = 1.0f / std::sqrt(static_cast<float>(std::max(s, 1)));
    std::vector<float> v(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) v[i] = static_cast<float>(x[i]) * r;
    if (calib) *c = 120.0f / p999(std::vector<float>(v.begin(), v.begin() + kDm));
    *scale = std::sqrt(static_cast<float>(kDm)) / *c;
    Mat y(x.size());
    for (std::size_t i = 0; i < v.size(); ++i) y[i] = f2i8(v[i] * *c);
    return y;
}

// Final norm with a per-lane gain, rows of [n][640]: n_i = f2i8(v_i * g_i), v = x / sqrt(sum x^2) as in
// rmsnorm, g_i = c * gain_i (fp32, kept in N.gain_c so the chip uses the same constants); c is calibrated
// so that the 99.9th percentile of |v_i gain_i| over the real lanes maps to 120.
Mat rmsnorm_gain(Net& N, const Mat& x, int n, bool calib) {
    std::vector<float> v(x.size()), real;
    for (int t = 0; t < n; ++t) {
        std::int32_t s = 0;
        for (int i = 0; i < kDp; ++i) s += x[U(t * kDp + i)] * x[U(t * kDp + i)];
        const float r = 1.0f / std::sqrt(static_cast<float>(std::max(s, 1)));
        for (int i = 0; i < kDp; ++i) {
            v[U(t * kDp + i)] = static_cast<float>(x[U(t * kDp + i)]) * r;
            if (i < kDm) real.push_back(v[U(t * kDp + i)] * N.gain_f[U(i)]);
        }
    }
    if (calib || N.gain_c.empty()) {
        if (calib) N.c_norm_f = 120.0f / p999(real);
        N.gain_c.assign(kDp, 0.0f);
        for (int i = 0; i < kDm; ++i) N.gain_c[U(i)] = N.c_norm_f * N.gain_f[U(i)];
    }
    Mat y(x.size());
    for (std::size_t i = 0; i < v.size(); ++i) y[i] = f2i8(v[i] * N.gain_c[i % kDp]);
    return y;
}

// rotate_half inside each 64-lane head of the int8 vector, saturating: (a, b) -> (-b, a)
Mat rot_half(const Mat& q) {
    Mat y(q.size());
    for (std::size_t h = 0; h < q.size() / kHd; ++h)
        for (int i = 0; i < kHd / 2; ++i) {
            const std::size_t a = h * kHd + U(i), b = a + kHd / 2;
            y[a] = sat8(-q[b]);
            y[b] = q[a];
        }
    return y;
}
Mat rope(const Net& N, const Mat& q, const Mat& rq) {
    Mat y(q.size());
    for (std::size_t i = 0; i < q.size(); ++i)
        y[i] = sat8((q[i] * N.cos8[i % kHd] + rq[i] * N.sin8[i % kHd] + 64) >> 7);
    return y;
}

}  // namespace

Net build(int layers, int ctx, unsigned seed) {
    if (ctx < 0) throw std::runtime_error("smollm: context must be >= 0");
    std::mt19937 rng(seed);
    Net N;
    N.ctx = ctx;
    std::normal_distribution<float> cache(0.0f, 40.0f);   // about the spread of a calibrated k' or v
    for (int l = 0; l < layers; ++l) {
        LayerW L;
        L.wq = weights(rng, kDm, kDm, kDm, kDp, &L.sq);
        L.wk = weights(rng, kKv, kDm, kKv, kDp, &L.sk);
        L.wv = weights(rng, kKv, kDm, kKv, kDp, &L.sv);
        L.wo = weights(rng, kDm, kDm, kDp, kDm, &L.so);
        L.gate = weights(rng, kFf, kDm, kFfp, kDp, &L.sgate);
        L.up = weights(rng, kFf, kDm, kFfp, kDp, &L.sup);
        L.down = weights(rng, kDm, kFf, kDp, kFfp, &L.sdown);
        L.kc.resize(U(ctx) * kKv);
        L.vc.resize(U(ctx) * kKv);
        for (auto* m : {&L.kc, &L.vc})
            for (std::int8_t& v : *m) v = f2i8(std::max(-127.0f, std::min(127.0f, cache(rng))));
        N.layers.push_back(std::move(L));
    }
    N.embed = weights(rng, kVocab, kDm, kVocabP, kDp, &N.s_embed, std::sqrt(static_cast<float>(kDm)));
    N.cos8.resize(kHd);
    N.sin8.resize(kHd);
    for (int d = 0; d < kHd; ++d) {
        const double th = ctx * std::pow(10000.0, -(d % (kHd / 2)) / double(kHd / 2));
        N.cos8[U(d)] = static_cast<std::int8_t>(std::lround(127 * std::cos(th)));
        N.sin8[U(d)] = static_cast<std::int8_t>(std::lround(127 * std::sin(th)));
    }
    return N;
}

Golden golden(Net& N, int token, bool calib) {
    if (token < 0 || token >= kVocab) throw std::runtime_error("smollm: token out of range");
    Golden G;
    const int C = N.ctx, F = C + 1;
    Mat x(kDp, 0);
    for (int i = 0; i < kDm; ++i) x[U(i)] = N.embed[U(token) * kDp + U(i)];
    G.x0 = x;
    float sx = N.s_embed;
    for (LayerW& L : N.layers) {
        LayerTrace T;
        float sn;
        T.n1 = rmsnorm(x, &L.c_norm1, calib, &sn);
        const auto aq = matvec(L.wq, kDm, kDp, T.n1), ak = matvec(L.wk, kKv, kDp, T.n1), av = matvec(L.wv, kKv, kDp, T.n1);
        float sq8 = 1, sk8 = 1, sv8 = 1, sat = 1, snew = 1;
        if (calib) {
            sq8 = calibrate(&L.rq, aq, sn * L.sq, nullptr, 0);
            sk8 = calibrate(&L.rk, ak, sn * L.sk, nullptr, 0);
            sv8 = calibrate(&L.rv, av, sn * L.sv, nullptr, 0);
            L.c_score = sq8 * sk8 * (128.0f / 127.0f) * (128.0f / 127.0f) / std::sqrt(static_cast<float>(kHd));
        }
        T.q8 = apply(L.rq, aq, nullptr);
        T.k8 = apply(L.rk, ak, nullptr);
        T.v8 = apply(L.rv, av, nullptr);
        T.q = rope(N, T.q8, rot_half(T.q8));
        T.k = rope(N, T.k8, rot_half(T.k8));
        auto key = [&](int f, int j) -> int { return f < C ? L.kc[U(f) * kKv + U(j)] : T.k[U(j)]; };
        auto val = [&](int f, int j) -> int { return f < C ? L.vc[U(f) * kKv + U(j)] : T.v8[U(j)]; };
        T.smax.assign(kQHeads, 0);
        T.p.assign(U(kQHeads) * U(F), 0);
        std::vector<I64> acc(kDm, 0);
        std::vector<std::int32_t> s(U(F)), e(U(F));
        for (int h = 0; h < kQHeads; ++h) {
            const int g = h / kGroup;
            std::int32_t mx = INT32_MIN, sum = 0;
            for (int f = 0; f < F; ++f) {
                s[U(f)] = 0;
                for (int d = 0; d < kHd; ++d) s[U(f)] += T.q[U(h * kHd + d)] * key(f, g * kHd + d);
                mx = std::max(mx, s[U(f)]);
            }
            T.smax[U(h)] = mx;
            for (int f = 0; f < F; ++f) {
                e[U(f)] = static_cast<std::int32_t>(std::nearbyint(std::exp(static_cast<float>(s[U(f)] - mx) * L.c_score) * kExpScale));
                if ((e[U(f)] + 128) >> 8 > 127) throw std::runtime_error("softmax fixed point overflow");
                sum += e[U(f)];
            }
            const float r = 1.0f / std::sqrt(static_cast<float>(std::max(sum, 1)));
            for (int f = 0; f < F; ++f) {
                const std::int8_t p = f2i8((static_cast<float>(e[U(f)]) * (r * r)) * 128.0f);
                T.p[U(h) * U(F) + U(f)] = p;
                for (int d = 0; d < kHd; ++d) acc[U(h * kHd + d)] += int(p) * val(f, g * kHd + d);
            }
        }
        if (calib) sat = calibrate(&L.rat, acc, sv8 / 128.0f, nullptr, 0);
        T.at = apply(L.rat, acc, nullptr);
        const auto ao = matvec(L.wo, kDp, kDm, T.at);
        if (calib) snew = calibrate(&L.ro, ao, sat * L.so, &x, sx);
        T.x1 = apply(L.ro, ao, &x);
        if (calib) sx = snew;
        // SwiGLU
        T.n2 = rmsnorm(T.x1, &L.c_norm2, calib, &sn);
        const auto ag = matvec(L.gate, kFfp, kDp, T.n2), au = matvec(L.up, kFfp, kDp, T.n2);
        float sg = 1, su = 1, sh = 1;
        if (calib) {
            sg = calibrate(&L.rgate, ag, sn * L.sgate, nullptr, 0);
            su = calibrate(&L.rup, au, sn * L.sup, nullptr, 0);
        }
        T.g = apply(L.rgate, ag, nullptr);
        T.u = apply(L.rup, au, nullptr);
        if (calib) {
            L.c_tanh = sg * 0.5f;
            std::vector<float> r(T.g.size());
            for (std::size_t i = 0; i < r.size(); ++i)
                r[i] = (std::tanh(T.g[i] * L.c_tanh) + 1.0f) * 0.5f * (T.g[i] * sg) * (T.u[i] * su);
            sh = p999(r) / 120.0f;
            L.c_glu = 0.5f * sg * su / sh;
        }
        T.h.resize(T.g.size());
        for (std::size_t i = 0; i < T.h.size(); ++i) {
            const float a = std::tanh(static_cast<float>(T.g[i]) * L.c_tanh) + 1.0f;
            const float b = static_cast<float>(int(T.g[i]) * int(T.u[i])) * L.c_glu;
            T.h[i] = f2i8(a * b);
        }
        const auto ad = matvec(L.down, kDp, kFfp, T.h);
        if (calib) snew = calibrate(&L.rdown, ad, sh * L.sdown, &T.x1, sx);
        T.x2 = apply(L.rdown, ad, &T.x1);
        if (calib) sx = snew;
        x = T.x2;
        G.layers.push_back(std::move(T));
    }
    float sn;
    G.nf = N.gain_f.empty() ? rmsnorm(x, &N.c_norm_f, calib, &sn) : rmsnorm_gain(N, x, 1, calib);
    for (I64 v : matvec(N.embed, kVocabP, kDp, G.nf)) G.logits.push_back(static_cast<std::int32_t>(v));
    return G;
}

// ---------------------------------------------------------------------------------------------
// Prefill: the same arithmetic over N tokens, causal, from an empty cache
// ---------------------------------------------------------------------------------------------
namespace {
// y [n][out] = x [n][in] W^T
std::vector<I64> matmul(const Mat& x, int n, int in, const Mat& W, int out) {
    std::vector<I64> y(U(n) * U(out), 0);
    for (int t = 0; t < n; ++t) {
        const std::int8_t* xr = &x[U(t) * U(in)];
        for (int o = 0; o < out; ++o) {
            const std::int8_t* w = &W[U(o) * U(in)];
            std::int32_t s = 0;
            for (int i = 0; i < in; ++i) s += w[i] * xr[i];
            y[U(t) * U(out) + U(o)] = s;
        }
    }
    return y;
}
// rows of [n][640]; the constant is calibrated on the 576 real lanes of all rows
Mat rmsnorm_rows(const Mat& x, int n, float* c, bool calib, float* scale) {
    std::vector<float> v(x.size()), real;
    for (int t = 0; t < n; ++t) {
        std::int32_t s = 0;
        for (int i = 0; i < kDp; ++i) s += x[U(t * kDp + i)] * x[U(t * kDp + i)];
        const float r = 1.0f / std::sqrt(static_cast<float>(std::max(s, 1)));
        for (int i = 0; i < kDp; ++i) {
            v[U(t * kDp + i)] = static_cast<float>(x[U(t * kDp + i)]) * r;
            if (i < kDm) real.push_back(v[U(t * kDp + i)]);
        }
    }
    if (calib) *c = 120.0f / p999(real);
    *scale = std::sqrt(static_cast<float>(kDm)) / *c;
    Mat y(x.size());
    for (std::size_t i = 0; i < v.size(); ++i) y[i] = f2i8(v[i] * *c);
    return y;
}
Mat rope_rows(const PrefillGolden& G, const Mat& q, int n, int w) {
    const Mat rq = rot_half(q);
    Mat y(q.size());
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < w; ++i) {
            const std::size_t a = U(t * w + i);
            y[a] = sat8((q[a] * G.cos8[U(t * kHd + i % kHd)] + rq[a] * G.sin8[U(t * kHd + i % kHd)] + 64) >> 7);
        }
    return y;
}
}  // namespace

void rope_tables(int n, Mat* cos8, Mat* sin8) {
    cos8->assign(U(n) * kHd, 0);
    sin8->assign(U(n) * kHd, 0);
    for (int t = 0; t < n; ++t)
        for (int d = 0; d < kHd; ++d) {
            const double th = t * std::pow(10000.0, -(d % (kHd / 2)) / double(kHd / 2));
            (*cos8)[U(t * kHd + d)] = static_cast<std::int8_t>(std::lround(127 * std::cos(th)));
            (*sin8)[U(t * kHd + d)] = static_cast<std::int8_t>(std::lround(127 * std::sin(th)));
        }
}

PrefillGolden golden_prefill(Net& N, const std::vector<int>& tok, bool calib, int keep_from) {
    PrefillGolden G;
    const int n = static_cast<int>(tok.size());
    rope_tables(n, &G.cos8, &G.sin8);
    Mat x(U(n) * kDp, 0);
    for (int t = 0; t < n; ++t) {
        if (tok[U(t)] < 0 || tok[U(t)] >= kVocab) throw std::runtime_error("smollm: token out of range");
        for (int i = 0; i < kDm; ++i) x[U(t * kDp + i)] = N.embed[U(tok[U(t)]) * kDp + U(i)];
    }
    G.x0 = x;
    float sx = N.s_embed;
    for (std::size_t l = 0; l < N.layers.size(); ++l) {
        LayerW& L = N.layers[l];
        PrefillLayer T;
        float sn;
        const Mat n1 = rmsnorm_rows(x, n, &L.c_norm1, calib, &sn);
        const auto aq = matmul(n1, n, kDp, L.wq, kDm), ak = matmul(n1, n, kDp, L.wk, kKv), av = matmul(n1, n, kDp, L.wv, kKv);
        float sq8 = 1, sk8 = 1, sv8 = 1, sat = 1, snew = 1;
        if (calib) {
            sq8 = calibrate(&L.rq, aq, sn * L.sq, nullptr, 0);
            sk8 = calibrate(&L.rk, ak, sn * L.sk, nullptr, 0);
            sv8 = calibrate(&L.rv, av, sn * L.sv, nullptr, 0);
            L.c_score = sq8 * sk8 * (128.0f / 127.0f) * (128.0f / 127.0f) / std::sqrt(static_cast<float>(kHd));
        }
        const Mat q8 = apply(L.rq, aq, nullptr), k8 = apply(L.rk, ak, nullptr);
        T.v = apply(L.rv, av, nullptr);
        const Mat q = rope_rows(G, q8, n, kDm);
        T.k = rope_rows(G, k8, n, kKv);
        std::vector<I64> acc(U(n) * kDm, 0);
        std::vector<std::int32_t> smax(U(n) * kQHeads), s(U(n)), e(U(n));
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < kQHeads; ++h) {
                const int g = h / kGroup;
                std::int32_t mx = INT32_MIN, sum = 0;
                for (int f = 0; f <= t; ++f) {
                    s[U(f)] = 0;
                    for (int d = 0; d < kHd; ++d) s[U(f)] += q[U(t * kDm + h * kHd + d)] * T.k[U(f * kKv + g * kHd + d)];
                    mx = std::max(mx, s[U(f)]);
                }
                smax[U(t * kQHeads + h)] = mx;
                for (int f = 0; f <= t; ++f) {
                    e[U(f)] = static_cast<std::int32_t>(std::nearbyint(std::exp(static_cast<float>(s[U(f)] - mx) * L.c_score) * kExpScale));
                    if ((e[U(f)] + 128) >> 8 > 127) throw std::runtime_error("softmax fixed point overflow");
                    sum += e[U(f)];
                }
                const float r = 1.0f / std::sqrt(static_cast<float>(std::max(sum, 1)));
                for (int f = 0; f <= t; ++f) {
                    const int p = f2i8((static_cast<float>(e[U(f)]) * (r * r)) * 128.0f);
                    for (int d = 0; d < kHd; ++d) acc[U(t * kDm + h * kHd + d)] += p * T.v[U(f * kKv + g * kHd + d)];
                }
            }
        if (calib) sat = calibrate(&L.rat, acc, sv8 / 128.0f, nullptr, 0);
        const Mat at = apply(L.rat, acc, nullptr);
        const auto ao = matmul(at, n, kDm, L.wo, kDp);
        if (calib) snew = calibrate(&L.ro, ao, sat * L.so, &x, sx);
        const Mat x1 = apply(L.ro, ao, &x);
        if (calib) sx = snew;
        const Mat n2 = rmsnorm_rows(x1, n, &L.c_norm2, calib, &sn);
        const auto ag = matmul(n2, n, kDp, L.gate, kFfp), au = matmul(n2, n, kDp, L.up, kFfp);
        float sg = 1, su = 1, sh = 1;
        if (calib) {
            sg = calibrate(&L.rgate, ag, sn * L.sgate, nullptr, 0);
            su = calibrate(&L.rup, au, sn * L.sup, nullptr, 0);
        }
        const Mat gg = apply(L.rgate, ag, nullptr), uu = apply(L.rup, au, nullptr);
        if (calib) {
            L.c_tanh = sg * 0.5f;
            std::vector<float> r(gg.size());
            for (std::size_t i = 0; i < r.size(); ++i)
                r[i] = (std::tanh(gg[i] * L.c_tanh) + 1.0f) * 0.5f * (gg[i] * sg) * (uu[i] * su);
            sh = p999(r) / 120.0f;
            L.c_glu = 0.5f * sg * su / sh;
        }
        Mat hh(gg.size());
        for (std::size_t i = 0; i < hh.size(); ++i) {
            const float a = std::tanh(static_cast<float>(gg[i]) * L.c_tanh) + 1.0f;
            const float b = static_cast<float>(int(gg[i]) * int(uu[i])) * L.c_glu;
            hh[i] = f2i8(a * b);
        }
        const auto ad = matmul(hh, n, kFfp, L.down, kDp);
        if (calib) snew = calibrate(&L.rdown, ad, sh * L.sdown, &x1, sx);
        const Mat x2 = apply(L.rdown, ad, &x1);
        if (calib) sx = snew;
        if (static_cast<int>(l) >= keep_from) {
            T.n1 = n1; T.q8 = q8; T.k8 = k8; T.q = q; T.at = at; T.x1 = x1; T.n2 = n2; T.g = gg; T.u = uu; T.h = hh; T.x2 = x2;
            T.smax = smax;
        }
        x = x2;
        G.layers.push_back(std::move(T));
    }
    float sn;
    const Mat nf = N.gain_f.empty() ? rmsnorm_rows(x, n, &N.c_norm_f, calib, &sn) : rmsnorm_gain(N, x, n, calib);
    G.nf.assign(nf.end() - kDp, nf.end());
    for (I64 v : matvec(N.embed, kVocabP, kDp, G.nf)) G.logits.push_back(static_cast<std::int32_t>(v));
    return G;
}

Net load(const std::string& path, int layers) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("smollm: cannot open " + path + " (run scripts/smollm_export.py)");
    auto rd = [&](void* p, std::size_t n) {
        if (std::fread(p, 1, n, f) != n) { std::fclose(f); throw std::runtime_error("smollm: " + path + " is truncated"); }
    };
    char magic[8];
    rd(magic, 8);
    std::int32_t nl = 0;
    rd(&nl, 4);
    if (std::string(magic, 8) != "LPUSMOL1" || nl != kLayers) { std::fclose(f); throw std::runtime_error("smollm: " + path + " is not a SmolLM-135M export"); }
    if (layers < 1 || layers > nl) { std::fclose(f); throw std::runtime_error("smollm: --layers must be 1 .. 30 with real weights"); }
    // [rows][cols] int8 into the top-left corner of a zero [prow][pcol] matrix
    auto mat = [&](int rows, int cols, int prow, int pcol, float* scale, bool keep) {
        rd(scale, 4);
        std::vector<std::int8_t> raw(U(rows) * U(cols));
        rd(raw.data(), raw.size());
        Mat q;
        if (!keep) return q;
        q.assign(U(prow) * U(pcol), 0);
        for (int r = 0; r < rows; ++r)
            std::copy_n(raw.begin() + static_cast<long>(r) * cols, cols, q.begin() + static_cast<long>(r) * pcol);
        return q;
    };
    Net N;
    N.ctx = 0;
    for (int l = 0; l < nl; ++l) {
        LayerW L;
        const bool keep = l < layers;
        L.wq = mat(kDm, kDm, kDm, kDp, &L.sq, keep);
        L.wk = mat(kKv, kDm, kKv, kDp, &L.sk, keep);
        L.wv = mat(kKv, kDm, kKv, kDp, &L.sv, keep);
        L.wo = mat(kDm, kDm, kDp, kDm, &L.so, keep);
        L.gate = mat(kFf, kDm, kFfp, kDp, &L.sgate, keep);
        L.up = mat(kFf, kDm, kFfp, kDp, &L.sup, keep);
        L.down = mat(kDm, kFf, kDp, kFfp, &L.sdown, keep);
        if (keep) N.layers.push_back(std::move(L));
    }
    N.embed = mat(kVocab, kDm, kVocabP, kDp, &N.s_embed, true);
    N.gain_f.resize(kDm);
    rd(N.gain_f.data(), kDm * sizeof(float));
    std::fclose(f);
    N.cos8.assign(kHd, 0);
    N.sin8.assign(kHd, 0);
    N.cos8[0] = 127;   // position 0 until set_cache
    for (int d = 0; d < kHd; ++d) N.cos8[U(d)] = 127;
    return N;
}

void set_cache(Net& N, const PrefillGolden& pre, int ctx) {
    N.ctx = ctx;
    for (std::size_t l = 0; l < N.layers.size(); ++l) {
        const PrefillLayer& P = pre.layers[l];
        if (P.k.size() < U(ctx) * kKv) throw std::runtime_error("smollm: the prefill is shorter than the context");
        N.layers[l].kc.assign(P.k.begin(), P.k.begin() + static_cast<long>(ctx) * kKv);
        N.layers[l].vc.assign(P.v.begin(), P.v.begin() + static_cast<long>(ctx) * kKv);
    }
    Mat c8, s8;
    rope_tables(ctx + 1, &c8, &s8);
    N.cos8.assign(c8.end() - kHd, c8.end());
    N.sin8.assign(s8.end() - kHd, s8.end());
}

}  // namespace smol
}  // namespace lpu
