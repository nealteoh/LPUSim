// llama_model.cpp - see llama_model.h.
#include "llama_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace lpu {
namespace llama {
namespace {

using I64 = std::int64_t;
constexpr I64 kI32 = 2147483647LL;
std::size_t U(int i) { return static_cast<std::size_t>(i); }
std::int8_t& at(Mat& m, int r, int c, int cols) { return m[U(r * cols + c)]; }
int at(const Mat& m, int r, int c, int cols) { return m[U(r * cols + c)]; }

std::vector<float> normals(std::mt19937& rng, int r, int c) {
    std::normal_distribution<float> d(0.0f, 1.0f / std::sqrt(static_cast<float>(c)));
    std::vector<float> w(U(r * c));
    for (float& x : w) x = d(rng);
    return w;
}
Mat quant(const std::vector<float>& w, float* scale) {
    float m = 0;
    for (float x : w) m = std::max(m, std::fabs(x));
    *scale = m / 127.0f;
    Mat q(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) q[i] = static_cast<std::int8_t>(std::lround(w[i] / *scale));
    return q;
}

float p999(std::vector<float> v) {
    for (float& x : v) x = std::fabs(x);
    auto k = v.begin() + static_cast<long>(v.size() * 999 / 1000);
    std::nth_element(v.begin(), k, v.end());
    return std::max(*k, 1e-9f);
}
std::int8_t f2i8(float x) { return static_cast<std::int8_t>(std::max(-128.0f, std::min(127.0f, std::nearbyint(x)))); }

I64 chk(I64 v) {
    if (std::llabs(v) > kI32) throw std::runtime_error("llama golden: int32 overflow");
    return v;
}
std::int8_t requant(I64 acc, int res, const Requant& r) {
    const I64 s = chk(chk(chk(acc * r.Ma) + chk(I64(res) * r.Mr)) + (1LL << (r.S - 1)));
    return static_cast<std::int8_t>(std::max<I64>(-128, std::min<I64>(127, s >> r.S)));
}

// acc [n][out] = x [n][in] * W^T
std::vector<I64> matmul(const Mat& x, int n, int in, const Mat& W, int out) {
    std::vector<I64> y(U(n * out), 0);
    for (int t = 0; t < n; ++t)
        for (int o = 0; o < out; ++o) {
            std::int32_t s = 0;
            for (int i = 0; i < in; ++i) s += at(W, o, i, in) * at(x, t, i, in);
            y[U(t * out + o)] = s;
        }
    return y;
}
// Picks Ma, Mr, S so that the output covers the data; returns the output's scale.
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
    throw std::runtime_error("llama calibration failed");
}
Mat apply(const Requant& r, const std::vector<I64>& acc, const Mat* res) {
    Mat y(acc.size());
    for (std::size_t i = 0; i < acc.size(); ++i) y[i] = requant(acc[i], res ? (*res)[i] : 0, r);
    return y;
}

Mat rmsnorm(const Mat& x, float* c, bool calib, float* scale) {
    const int n = static_cast<int>(x.size()) / kD;
    std::vector<float> v(x.size());
    for (int t = 0; t < n; ++t) {
        std::int32_t s = 0;
        for (int i = 0; i < kD; ++i) s += at(x, t, i, kD) * at(x, t, i, kD);
        const float r = 1.0f / std::sqrt(static_cast<float>(std::max(s, 1)));
        for (int i = 0; i < kD; ++i) v[U(t * kD + i)] = static_cast<float>(at(x, t, i, kD)) * r;
    }
    const float root = std::sqrt(static_cast<float>(kD));   // x / rms(x) = v * sqrt(d)
    if (calib) *c = 120.0f / p999(v);
    *scale = root / *c;
    Mat y(x.size());
    for (std::size_t i = 0; i < v.size(); ++i) y[i] = f2i8(v[i] * *c);
    return y;
}

Mat rot_rows(const Mat& w) {   // rows of rot(q): (-b, a) inside each head
    Mat y(w.size());
    for (int h = 0; h < kHeads; ++h)
        for (int i = 0; i < kHeadDim / 2; ++i)
            for (int c = 0; c < kD; ++c) {
                const int a = h * kHeadDim + i, b = a + kHeadDim / 2;
                at(y, a, c, kD) = static_cast<std::int8_t>(-at(w, b, c, kD));
                at(y, b, c, kD) = static_cast<std::int8_t>(at(w, a, c, kD));
            }
    return y;
}

Mat rope(const Net& N, const Mat& q, const Mat& rq) {
    Mat y(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) {
        const int v = (q[i] * N.cos8[i] + rq[i] * N.sin8[i] + 64) >> 7;
        y[i] = static_cast<std::int8_t>(std::max(-128, std::min(127, v)));
    }
    return y;
}

// float32 reference: same weights (dequantized), no activation quantization
std::vector<float> float_run(const Net& N, const std::vector<int>& tok) {
    auto mm = [](const std::vector<float>& x, int in, const Mat& W, float s, int out) {
        std::vector<float> y(U(kT * out), 0.0f);
        for (int t = 0; t < kT; ++t)
            for (int o = 0; o < out; ++o) {
                float a = 0;
                for (int i = 0; i < in; ++i) a += x[U(t * in + i)] * static_cast<float>(at(W, o, i, in));
                y[U(t * out + o)] = a * s;
            }
        return y;
    };
    auto norm = [](const std::vector<float>& x) {
        std::vector<float> y(x.size());
        for (int t = 0; t < kT; ++t) {
            float s = 0;
            for (int i = 0; i < kD; ++i) s += x[U(t * kD + i)] * x[U(t * kD + i)];
            s = 1.0f / std::sqrt(s / kD);
            for (int i = 0; i < kD; ++i) y[U(t * kD + i)] = x[U(t * kD + i)] * s;
        }
        return y;
    };
    std::vector<float> x(U(kT * kD));
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kD; ++i) x[U(t * kD + i)] = static_cast<float>(at(N.embed, tok[U(t)], i, kD)) * N.s_embed;
    for (const LayerW& L : N.layers) {
        const auto n = norm(x);
        auto q = mm(n, kD, L.wq, L.sq, kD), k = mm(n, kD, L.wk, L.sk, kD), v = mm(n, kD, L.wv, L.sv, kD);
        for (auto* m : {&q, &k}) {
            auto o = *m;
            for (int t = 0; t < kT; ++t)
                for (int h = 0; h < kHeads; ++h)
                    for (int i = 0; i < 32; ++i) {
                        const float th = static_cast<float>(t) * std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
                        const std::size_t a = U(t * kD + h * 64 + i), b = a + 32;
                        o[a] = (*m)[a] * std::cos(th) - (*m)[b] * std::sin(th);
                        o[b] = (*m)[b] * std::cos(th) + (*m)[a] * std::sin(th);
                    }
            *m = o;
        }
        std::vector<float> a(U(kT * kD), 0.0f);
        for (int h = 0; h < kHeads; ++h)
            for (int t = 0; t < kT; ++t) {
                float w[kT], sum = 0, mx = -INFINITY;
                for (int f = 0; f <= t; ++f) {
                    float s = 0;
                    for (int i = 0; i < 64; ++i) s += q[U(t * kD + h * 64 + i)] * k[U(f * kD + h * 64 + i)];
                    mx = std::max(mx, w[f] = s / 8.0f);
                }
                for (int f = 0; f <= t; ++f) sum += w[f] = std::exp(w[f] - mx);
                for (int f = 0; f <= t; ++f)
                    for (int i = 0; i < 64; ++i) a[U(t * kD + h * 64 + i)] += w[f] / sum * v[U(f * kD + h * 64 + i)];
            }
        const auto o = mm(a, kD, L.wo, L.so, kD);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        const auto n2 = norm(x);
        auto g = mm(n2, kD, L.gate, L.sgate, kHidden);
        const auto u = mm(n2, kD, L.up, L.sup, kHidden);
        for (std::size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
        const auto d = mm(g, kHidden, L.down, L.sdown, kD);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += d[i];
    }
    return mm(norm(x), kD, N.head, N.s_head, N.vocab);
}

}  // namespace

Net build(int layers, unsigned seed) {
    std::mt19937 rng(seed);
    Net N;
    for (int l = 0; l < layers; ++l) {
        LayerW L;
        const auto fq = normals(rng, kD, kD);
        auto fk = normals(rng, kD, kD);
        for (std::size_t i = 0; i < fk.size(); ++i) fk[i] = 0.5f * fk[i] + 0.5f * fq[i];   // attention is not flat
        L.wq = quant(fq, &L.sq);
        L.wk = quant(fk, &L.sk);
        L.wrq = rot_rows(L.wq);
        L.wrk = rot_rows(L.wk);
        L.wv = quant(normals(rng, kD, kD), &L.sv);
        L.wo = quant(normals(rng, kD, kD), &L.so);
        L.gate = quant(normals(rng, kHidden, kD), &L.sgate);
        L.up = quant(normals(rng, kHidden, kD), &L.sup);
        L.down = quant(normals(rng, kD, kHidden), &L.sdown);
        N.layers.push_back(L);
    }
    auto e = normals(rng, kVocab, kD);
    for (float& x : e) x *= std::sqrt(static_cast<float>(kD));
    N.embed = quant(e, &N.s_embed);
    N.head = quant(normals(rng, kVocab, kD), &N.s_head);
    N.cos8.resize(U(kT * kD));
    N.sin8.resize(U(kT * kD));
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kD; ++i) {
            const double th = t * std::pow(10000.0, -(i % (kHeadDim / 2)) / double(kHeadDim / 2));
            at(N.cos8, t, i, kD) = static_cast<std::int8_t>(std::lround(127 * std::cos(th)));
            at(N.sin8, t, i, kD) = static_cast<std::int8_t>(std::lround(127 * std::sin(th)));
        }
    return N;
}

// File layout (little endian): "LPUREF1\n", int32 vocab, layers, tokens; int32 token ids; then
// float32 matrices, row-major [out][in]: embed [vocab][320]; per layer q, k, v, o [320][320],
// gate, up [960][320], down [320][960].
Net load_ref(const std::string& path, std::vector<int>* tokens) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[8];
    std::int32_t hdr[3];
    auto need = [&](void* p, std::size_t size, std::size_t n) {
        if (std::fread(p, size, n, f) != n) { std::fclose(f); throw std::runtime_error(path + ": file too short"); }
    };
    need(magic, 1, 8);
    need(hdr, 4, 3);
    if (std::string(magic, 8) != "LPUREF1\n" || hdr[0] <= 0 || hdr[0] % kD != 0 || hdr[1] <= 0 || hdr[2] != kT) {
        std::fclose(f);
        throw std::runtime_error(path + ": not a reference file for this toy (needs vocab % 320 == 0 and 64 tokens)");
    }
    Net N;
    N.vocab = hdr[0];
    std::vector<std::int32_t> ids(U(kT));
    need(ids.data(), 4, ids.size());
    tokens->assign(ids.begin(), ids.end());
    auto mat = [&](int rows, int cols, float* scale) {
        std::vector<float> w(U(rows * cols));
        need(w.data(), 4, w.size());
        return quant(w, scale);
    };
    N.embed = mat(N.vocab, kD, &N.s_embed);
    N.head = N.embed;   // tied
    N.s_head = N.s_embed;
    for (int l = 0; l < hdr[1]; ++l) {
        LayerW L;
        L.wq = mat(kD, kD, &L.sq);
        L.wk = mat(kD, kD, &L.sk);
        L.wrq = rot_rows(L.wq);
        L.wrk = rot_rows(L.wk);
        L.wv = mat(kD, kD, &L.sv);
        L.wo = mat(kD, kD, &L.so);
        L.gate = mat(kHidden, kD, &L.sgate);
        L.up = mat(kHidden, kD, &L.sup);
        L.down = mat(kD, kHidden, &L.sdown);
        N.layers.push_back(L);
    }
    std::fclose(f);
    N.cos8.resize(U(kT * kD));
    N.sin8.resize(U(kT * kD));
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kD; ++i) {
            const double th = t * std::pow(10000.0, -(i % (kHeadDim / 2)) / double(kHeadDim / 2));
            at(N.cos8, t, i, kD) = static_cast<std::int8_t>(std::lround(127 * std::cos(th)));
            at(N.sin8, t, i, kD) = static_cast<std::int8_t>(std::lround(127 * std::sin(th)));
        }
    return N;
}

std::vector<int> random_tokens(unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<int> t(U(kT));
    for (int& x : t) x = static_cast<int>(rng() % kVocab);
    return t;
}

Golden golden(Net& N, const std::vector<int>& tok, bool calib) {
    Golden G;
    Mat x(U(kT * kD));
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kD; ++i) at(x, t, i, kD) = static_cast<std::int8_t>(at(N.embed, tok[U(t)], i, kD));
    G.x0 = x;
    float sx = N.s_embed;
    const bool sxm = N.softmax == Softmax::Sxm, mxm = N.softmax == Softmax::Mxm;
    N.c_exp = sxm ? kExpScale : kExpScale / std::exp(mxm ? kClipGrid : kClip);
    for (LayerW& L : N.layers) {
        LayerTrace T;
        float sn;
        T.n1 = rmsnorm(x, &L.c_norm1, calib, &sn);
        // Q, K with RoPE
        const auto aq = matmul(T.n1, kT, kD, L.wq, kD), ak = matmul(T.n1, kT, kD, L.wk, kD);
        float sq8 = 1, sk8 = 1, sv8 = 1, sat = 1, snew = 1;
        if (calib) {
            sq8 = calibrate(&L.rq, aq, sn * L.sq, nullptr, 0);
            sk8 = calibrate(&L.rk, ak, sn * L.sk, nullptr, 0);
        }
        T.q = rope(N, apply(L.rq, aq, nullptr), apply(L.rq, matmul(T.n1, kT, kD, L.wrq, kD), nullptr));
        T.k = rope(N, apply(L.rk, ak, nullptr), apply(L.rk, matmul(T.n1, kT, kD, L.wrk, kD), nullptr));
        // V, stored transposed: vt[d][(h, f)] = V[f][d] if d is in head h else 0
        const auto av = matmul(T.n1, kT, kD, L.wv, kD);
        if (calib) sv8 = calibrate(&L.rv, av, sn * L.sv, nullptr, 0);
        const Mat v = apply(L.rv, av, nullptr);
        T.vt.assign(U(kD * kD), 0);
        for (int d = 0; d < kD; ++d)
            for (int f = 0; f < kT; ++f) at(T.vt, d, (d / kHeadDim) * kT + f, kD) = static_cast<std::int8_t>(at(v, f, d, kD));
        // scores and softmax
        if (calib) L.c_score = sq8 * sk8 * (128.0f / 127.0f) * (128.0f / 127.0f) / std::sqrt(static_cast<float>(kHeadDim));
        T.ehi.resize(U(kT * kD));
        T.elo.resize(U(kT * kD));
        T.p.resize(U(kT * kD));
        T.smax.resize(U(kT * kD));
        T.mx.assign(U(kD), 0);
        std::vector<I64> acc(U(kT * kD), 0);
        for (int t = 0; t < kT; ++t)
            for (int h = 0; h < kHeads; ++h) {
                std::int32_t s[kT], e[kT], sum = 0, mx = INT32_MIN;
                for (int f = 0; f < kT; ++f) {
                    s[f] = sxm && f > t ? kMaskBias : 0;
                    for (int i = 0; i < kHeadDim; ++i) s[f] += at(T.q, t, h * kHeadDim + i, kD) * at(T.k, f, h * kHeadDim + i, kD);
                    mx = std::max(mx, s[f]);
                }
                int m = -128;   // Mxm: the max over the keys up to the query, on the 1/4 grid
                for (int f = 0; mxm && f <= t; ++f) m = std::max(m, int(f2i8(static_cast<float>(s[f]) * L.c_score * kMaxGrid)));
                if (mxm) T.mx[U(h * kT + t)] = static_cast<std::int8_t>(m);
                const float neg_m = static_cast<float>(m) * (-1.0f / kMaxGrid);
                for (int f = 0; f < kT; ++f) {
                    T.smax[U(t * kD + h * kT + f)] = mx;
                    if (mxm) {
                        e[f] = static_cast<std::int32_t>(std::nearbyint(std::exp(std::min(static_cast<float>(s[f]) * L.c_score + neg_m, kClipGrid)) * N.c_exp));
                        if (f > t) e[f] = 0;
                    } else if (sxm) {
                        e[f] = static_cast<std::int32_t>(std::nearbyint(std::exp(static_cast<float>(s[f] - mx) * L.c_score) * N.c_exp));
                        if (f > t && e[f] != 0) throw std::runtime_error("softmax: a masked score did not underflow to 0");
                    } else {
                        e[f] = static_cast<std::int32_t>(std::nearbyint(std::exp(std::min(static_cast<float>(s[f]) * L.c_score, kClip)) * N.c_exp));
                        if (f > t) e[f] = 0;
                    }
                    sum += e[f];
                    const int hi = (e[f] + 128) >> 8;
                    if (hi > 127) throw std::runtime_error("softmax fixed point overflow");
                    at(T.ehi, t, h * kT + f, kD) = static_cast<std::int8_t>(hi);
                    at(T.elo, t, h * kT + f, kD) = static_cast<std::int8_t>(e[f] - hi * 256);
                }
                const float r = 1.0f / std::sqrt(static_cast<float>(std::max(sum, 1)));
                for (int f = 0; f < kT; ++f) {
                    const std::int8_t p = f2i8((static_cast<float>(e[f]) * (r * r)) * 128.0f);
                    at(T.p, t, h * kT + f, kD) = p;
                    for (int i = 0; i < kHeadDim; ++i)
                        acc[U(t * kD + h * kHeadDim + i)] += int(p) * at(v, f, h * kHeadDim + i, kD);
                }
            }
        if (calib) sat = calibrate(&L.rat, acc, sv8 / 128.0f, nullptr, 0);
        T.at = apply(L.rat, acc, nullptr);
        const auto ao = matmul(T.at, kT, kD, L.wo, kD);
        if (calib) snew = calibrate(&L.ro, ao, sat * L.so, &x, sx);
        T.x1 = apply(L.ro, ao, &x);
        if (calib) sx = snew;
        // SwiGLU
        T.n2 = rmsnorm(T.x1, &L.c_norm2, calib, &sn);
        const auto ag = matmul(T.n2, kT, kD, L.gate, kHidden), au = matmul(T.n2, kT, kD, L.up, kHidden);
        float sg = 1, su = 1;
        if (calib) {
            sg = calibrate(&L.rgate, ag, sn * L.sgate, nullptr, 0);
            su = calibrate(&L.rup, au, sn * L.sup, nullptr, 0);
        }
        T.g = apply(L.rgate, ag, nullptr);
        T.u = apply(L.rup, au, nullptr);
        float sh = 1;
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
        const auto ad = matmul(T.h, kT, kHidden, L.down, kD);
        if (calib) snew = calibrate(&L.rdown, ad, sh * L.sdown, &T.x1, sx);
        T.x2 = apply(L.rdown, ad, &T.x1);
        if (calib) sx = snew;
        x = T.x2;
        G.layers.push_back(T);
    }
    float sn;
    G.nf = rmsnorm(x, &N.c_norm_f, calib, &sn);
    const int V = N.vocab;
    const auto al = matmul(G.nf, kT, kD, N.head, V);
    for (I64 v : al) G.logits.push_back(static_cast<std::int32_t>(v));
    const auto fl = float_run(N, tok);
    G.fp_logits = fl;
    for (int t = 0; t < kT; ++t) {
        double ab = 0, aa = 0, bb = 0;
        int ma = 0, mb = 0;
        for (int i = 0; i < V; ++i) {
            const double a = fl[U(t * V + i)], b = G.logits[U(t * V + i)];
            ab += a * b;
            aa += a * a;
            bb += b * b;
            if (fl[U(t * V + i)] > fl[U(t * V + ma)]) ma = i;
            if (G.logits[U(t * V + i)] > G.logits[U(t * V + mb)]) mb = i;
        }
        G.fp_cosine += ab / std::sqrt(aa * bb) / kT;
        G.fp_top1 += (ma == mb) / double(kT);
    }
    return G;
}

}  // namespace llama
}  // namespace lpu
