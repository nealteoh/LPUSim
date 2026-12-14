// smollm.cpp - see smollm.h.
#include "smollm.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace lpu {
namespace smol {

using namespace lpu::sim;
using namespace lpu::sched;

namespace {
std::size_t U(int i) { return static_cast<std::size_t>(i); }
const llama::Net& no_net() { static const llama::Net n; return n; }   // the toy's Net is not used
std::uint8_t b8(int v) { return static_cast<std::uint8_t>(static_cast<std::int8_t>(v)); }
// Max tree over 320 lanes: round r rotates by w = kRot[r] on the West SXM and by 2w, 3w on the East
// one, so the window of lanes each lane has seen grows 1 -> 4 -> 16 -> 64 -> 256; a last rotation by
// 64 on the West SXM covers all 320.
constexpr std::array<int, 4> kRot = {1, 4, 16, 64};
constexpr int kLastRot = 64;

POp mem_read(int g, int addr, int n, int m0) {
    POp o;
    o.queue = q_mem_read(g);
    o.ins.in.opcode = Opcode::MemRead;
    o.mk = MemKind::ReadSeq;
    o.mem_g = g;
    o.addr0 = addr;
    o.n = n;
    o.m0 = m0;
    o.kind = 'R';
    o.label = "read";
    return o;
}
}  // namespace

SmolCompiler::SmolCompiler(const Net& net, Simulator& loader, Scheduler& sch, const Floorplan& fp, bool reuse)
    : LlamaCompiler(no_net(), loader, sch, fp), snet_(net), reuse_(reuse) {
    for (int g = 0; g < kMemSlices; ++g)
        for (int b = 0; b < 2; ++b) {
            const int lo = b * kBankWords + 1;   // word 0 of each bank stays zero
            cptr_[U(g)][U(b)] = lo;
            aptr_[U(g)][U(b)] = ahigh_[U(g)][U(b)] = lo + kConstW;
            if (Floorplan::mem_index(g) < kAct) next_[U(g)][U(b)] = lo + kConstW + 2 * kRegW;   // instruction text goes above
        }
}

// ---------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------
void SmolCompiler::region(int r) {
    cur_region_ = reuse_ ? r : 0;
    if (!reuse_) return;
    for (int g = 0; g < kMemSlices; ++g)
        if (Floorplan::mem_index(g) < kAct)
            for (int b = 0; b < 2; ++b) aptr_[U(g)][U(b)] = b * kBankWords + 1 + kConstW + r * kRegW;
}

Buf SmolCompiler::act(bool west, int copies, int n, const std::vector<const Buf*>& avoid) {
    std::vector<int> cand;
    for (int i = 0; i < kAct; ++i) {
        const int g = Floorplan::mem_global(west, i);
        bool skip = false;
        for (const Buf* b : avoid) skip = skip || std::find(b->slices.begin(), b->slices.end(), g) != b->slices.end();
        if (!skip) cand.push_back(g);
    }
    if (static_cast<int>(cand.size()) < copies) throw std::runtime_error("smollm: not enough activation slices for a buffer");
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_[U(a)] < use_[U(b)]; });
    Buf b;
    b.slices.assign(cand.begin(), cand.begin() + copies);
    b.bank = flip_++ % 2;
    b.n = n;
    const int limit = b.bank * kBankWords + 1 + kConstW + (reuse_ ? (cur_region_ + 1) * kRegW : 2 * kRegW);
    for (int g : b.slices) { b.base = std::max(b.base, aptr_[U(g)][U(b.bank)]); use_[U(g)]++; }
    if (b.base + n > limit) throw std::runtime_error("smollm: activation region full");
    region_peak_[U(cur_region_)] = std::max(region_peak_[U(cur_region_)], b.base + n - (limit - kRegW));
    for (int g : b.slices) {
        aptr_[U(g)][U(b.bank)] = b.base + n;
        ahigh_[U(g)][U(b.bank)] = std::max(ahigh_[U(g)][U(b.bank)], b.base + n);
    }
    runtime_words += static_cast<std::uint64_t>(n) * b.slices.size();
    return b;
}

SmolCompiler::Vec SmolCompiler::act2(bool west, int copies, const std::vector<const Buf*>& avoid) {
    Vec v;
    v[0] = act(west, copies, 1, avoid);
    std::vector<const Buf*> a1 = avoid;
    a1.push_back(&v[0]);
    v[1] = act(west, copies, 1, a1);
    return v;
}

Buf SmolCompiler::cnst(bool west, int n, const std::vector<const Buf*>& avoid) {
    int best = -1, bank = flip_++ % 2;
    for (int i = 0; i < kAct; ++i) {
        const int g = Floorplan::mem_global(west, i);
        bool skip = false;
        for (const Buf* b : avoid) skip = skip || std::find(b->slices.begin(), b->slices.end(), g) != b->slices.end();
        if (!skip && (best < 0 || cptr_[U(g)][U(bank)] < cptr_[U(best)][U(bank)])) best = g;
    }
    if (best < 0) throw std::runtime_error("smollm: no slice left for a constant");
    Buf b;
    b.slices = {best};
    b.bank = bank;
    b.base = cptr_[U(best)][U(bank)];
    b.n = n;
    if (b.base + n > bank * kBankWords + 1 + kConstW) throw std::runtime_error("smollm: constant area full");
    cptr_[U(best)][U(bank)] += n;
    aux_words += static_cast<std::uint64_t>(n);
    return b;
}

Buf SmolCompiler::pool_word(bool west, const std::vector<const Buf*>& avoid) {
    int best = -1;
    const int bank = flip_++ % 2;
    for (int i = kAct; i < kMemPerHem; ++i) {
        const int g = Floorplan::mem_global(west, i);
        bool skip = false;
        for (const Buf* b : avoid) skip = skip || std::find(b->slices.begin(), b->slices.end(), g) != b->slices.end();
        if (!skip && (best < 0 || next_[U(g)][U(bank)] < next_[U(best)][U(bank)])) best = g;
    }
    Buf b;
    b.slices = {best};
    b.bank = bank;
    b.base = next_[U(best)][U(bank)]++;
    b.n = 1;
    if (b.base >= (bank + 1) * kBankWords) throw std::runtime_error("smollm: MEM full (constant word)");
    aux_words += 1;
    return b;
}

// A 320 x 320 tile in the 16 tile slices of one hemisphere with the most room: row f in slice
// slices[f % 16], word base + f / 16. row(f, v) fills row f (v starts zero).
Tile SmolCompiler::tile(bool west, bool runtime, const std::function<void(int, Vector&)>& row) {
    // every slice of the hemisphere offers its emptier bank; take the 16 slices with the most room
    // Activation slices take tiles only when the model does not fit without them (act_tiles_), and then
    // drain at the same rate as the others (a tile needs 16 slices of one side, a side has 8 activation
    // slices, so they cannot be kept for last); KV tiles, which the program
    // writes, never share a slice with a constant (a pipeline may not read and write one bank at once).
    struct Slot { int g, bank, base, free; bool act; };
    std::vector<Slot> slots;
    std::vector<int> busy;
    for (const Buf* c : {&cos_, &sin_, &gmask_[0], &gmask_[1], &gmask_[2], &bias_, &unit_, &amask_})
        busy.insert(busy.end(), c->slices.begin(), c->slices.end());
    for (int i = 0; i < kMemPerHem; ++i) {
        const int g = Floorplan::mem_global(west, i);
        const bool in_act = i < kAct;
        if (runtime && in_act && std::find(busy.begin(), busy.end(), g) != busy.end()) continue;
        Slot best{g, -1, 0, -1, in_act};
        for (int b = 0; b < 2; ++b) {
            const int fr = (b + 1) * kBankWords - next_[U(g)][U(b)];
            if (fr >= kSuperlanes && fr > best.free) best = {g, b, next_[U(g)][U(b)], fr, in_act};
        }
        if (best.bank >= 0) slots.push_back(best);
    }
    if (slots.size() < 16) {
        if (std::getenv("LPU_TILEDBG"))
            for (int g = 0; g < kMemSlices; ++g) std::fprintf(stderr, "slice %d: bank0 %d bank1 %d\n", g, next_[U(g)][0], next_[U(g)][1]);
        throw std::runtime_error("smollm: MEM full, no room for tile " + std::to_string(tiles_used + 1) + " (try a shorter context)");
    }
    if (!act_tiles_)
        slots.erase(std::remove_if(slots.begin(), slots.end(), [](const Slot& x) { return x.act; }), slots.end());
    if (slots.size() < 16) {
        if (std::getenv("LPU_TILEDBG"))
            for (int g = 0; g < kMemSlices; ++g) std::fprintf(stderr, "slice %d: bank0 %d bank1 %d\n", g, next_[U(g)][0], next_[U(g)][1]);
        throw std::runtime_error("smollm: MEM full, no room for tile " + std::to_string(tiles_used + 1) + " (try a shorter context)");
    }
    std::stable_sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) { return a.free > b.free; });
    Tile t;
    t.west = west;
    t.words = kSuperlanes;
    t.id = next_tile_++;
    for (int s = 0; s < 16; ++s) {
        const Slot& sl = slots[U(s)];
        t.slices.push_back(sl.g);
        t.bases.push_back(sl.base);
        next_[U(sl.g)][U(sl.bank)] = sl.base + kSuperlanes;
    }
    t.bank = slots[0].bank;
    t.base = t.bases[0];
    for (int f = 0; f < kLanes; ++f) {
        Vector v{};
        row(f, v);
        sim_.mem(t.slices[U(f % 16)])[U(t.at(f % 16) + f / 16)] = v;
    }
    (runtime ? kv_words : weight_words) += static_cast<std::uint64_t>(16 * kSuperlanes);
    ++tiles_used;
    return t;
}

// ---------------------------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------------------------
// The int32 vector on edge e rotated by w lanes: lane i gets lane (i + w) % 320. The South shift by
// w gives the lanes with i + w < 320, the North shift by 320 - w the rest, and Select picks (as
// head_rotate in llama.cpp, with the whole vector as the block). w = 0 passes through with the same delay.
int SmolCompiler::rotate(Pipe& P, int e, int w, bool west, int set, const Buf* sel) {
    const int n = sx(P, west, kSxmNorthA + set, Opcode::SxmShiftNorth, w ? kLanes - w : 0, {e, -1, -1, -1}, 4);
    if (!w) return sx(P, west, kSxmSelA + set, Opcode::SxmSelect, 0, {n, -1, -1, -1}, 4);
    const int s = sx(P, west, kSxmSouthA + set, Opcode::SxmShiftSouth, w, {e, -1, -1, -1}, 4);
    return sx(P, west, kSxmSelA + set, Opcode::SxmSelect, 0, {-1, n, s, rd_const(P, *sel)}, 4);
}

// Vector 3g + j (query head 3g + j, masked to group g) = word j of group g's buffer: one edge fed by three
// reads, each covering three of the nine vectors.
int SmolCompiler::rd_heads(Pipe& P, const std::array<Buf, 3>& mq, int pref) {
    const int e = P.p.add_edge(1);
    for (int g = 0; g < 3; ++g) {
        const Buf& b = mq[U(g)];
        int sl = -1;
        for (std::size_t k = 0; k < b.slices.size() && sl < 0; ++k) {
            const int c = b.slices[(static_cast<std::size_t>(pref) + k) % b.slices.size()];
            if (std::find(P.rd.begin(), P.rd.end(), c) == P.rd.end()) sl = c;
        }
        if (sl < 0) throw std::runtime_error("smollm: pipeline " + P.p.name + " needs another replica of the masked q");
        P.rd.push_back(sl);
        P.p.produce(P.p.add_op(mem_read(sl, b.base, 3, 3 * g)), e, 0, 1);
    }
    return e;
}

// RMSNorm of a 2-slab vector. Per lane u = -(x0^2 + x1^2) lies in [-32768, 0], so its high digit
// round(u / 256) lies in [-128, 0] and fits int8: sum u = 256 * sum hi + sum lo (lo = byte 0 of u), two
// ABCs on all-ones tiles. Each digit gets its own reads of x: a stream cannot wait.
SmolCompiler::Vec SmolCompiler::norm(const std::string& name, const Vec& x, float c, int copies) {
    const Vec out = act2(false, copies, {&x[0], &x[1]});
    Pipe P = pipe(name, 1);
    auto negsq = [&]() {
        const int a0 = rd(P, x[0]), a1 = rd(P, x[1]);
        const int t = vx(P, Opcode::VxmAdd, vx(P, Opcode::VxmMul, a0, 1, a0, 1, 4, 0), 4, vx(P, Opcode::VxmMul, a1, 1, a1, 1, 4, 0), 4, 4, 0);
        return vx(P, Opcode::VxmMul, t, 4, -1, 0, 4, -1);
    };
    const int slo = abc(P, ones_e_, negsq(), 0);
    const int shi = abc(P, ones_w_, vx(P, Opcode::VxmConvert, negsq(), 4, -1, 0, 1, 8));
    int s = vx(P, Opcode::VxmMul, two_digit(P, shi, 4, slo, 4), 4, -1, 0, 4, -1);
    s = vx(P, Opcode::VxmMax, s, 4, -1, 0, 4, 1);
    const int r = fx(P, Opcode::VxmRsqrt, i2f(P, s, 4));
    for (int k = 0; k < 2; ++k) {
        int y = fx(P, Opcode::VxmMul, i2f(P, rd(P, x[U(k)]), 1), r);
        y = fx(P, Opcode::VxmMul, y, -1, c);
        wr(P, f2i8(P, y), out[U(k)]);
    }
    place(P);
    return out;
}

void SmolCompiler::layer(int l, Vec& x) {
    const LayerW& L = snet_.layers[U(l)];
    LayerTiles& T = lt_[U(l)];
    region(l % 2);
    layer_now_ = l;
    const std::string pre = std::to_string(l) + ".";
    // two input slabs, one tile each, summed in int32
    auto proj2 = [&](Pipe& P, const std::array<Tile, 2>& w, const Vec& in, int pref) {
        const int a = abc(P, w[0], rd(P, in[0], pref));
        const int b = abc(P, w[1], rd(P, in[1], pref));
        return vx(P, Opcode::VxmAdd, a, 4, b, 4, 4, 0);
    };

    stage_ = "norm1";
    const Vec n1 = norm(pre + "norm1", x, L.c_norm1, 2);
    keep("n1", n1, l);

    stage_ = "q,k,v";
    const Buf q8 = act(true, 2, 3), k8 = act(true, 2, 1);
    for (int j = 0; j < 3; ++j) {
        Pipe P = pipe(pre + "q" + std::to_string(j), 1);
        wr(P, requant(P, proj2(P, T.q[U(j)], n1, j % 2), L.rq, nullptr), view(q8, j, 1));
        place(P);
    }
    {
        Pipe P = pipe(pre + "k", 1);
        wr(P, requant(P, proj2(P, T.k, n1, 1), L.rk, nullptr), k8);
        place(P);
    }
    {
        Pipe P = pipe(pre + "v", 1);
        wr_tile(P, requant(P, proj2(P, T.v, n1, 0), L.rv, nullptr), T.S, last_);
        place(P);
    }
    keep("q8", q8, l);
    keep("k8", k8, l);

    // RoPE: rot(q) = ABC on the permutation tile, exact in int32, saturated to int8 by the convert
    stage_ = "rope";
    std::array<Buf, 3> mq;   // group g: words j = 0..2 = query head 3g + j masked to group g's lanes
    for (int g = 0; g < 3; ++g) {
        std::vector<const Buf*> av;
        for (int k = 0; k < g; ++k) av.push_back(&mq[U(k)]);
        mq[U(g)] = act(true, 1, 3, av);
    }
    auto rope = [&](Pipe& P, const Buf& src) {
        const int a = rd(P, src, 0), b = rd(P, src, 1);
        const int rb = vx(P, Opcode::VxmConvert, abc(P, perm_, b), 4, -1, 0, 1, 0);
        const int ca = vx(P, Opcode::VxmMul, a, 1, rd_const(P, cos_), 1, 4, 0);
        const int sb = vx(P, Opcode::VxmMul, rb, 1, rd_const(P, sin_), 1, 4, 0);
        return vx(P, Opcode::VxmConvert, vx(P, Opcode::VxmAdd, ca, 4, sb, 4, 4, 0), 4, -1, 0, 1, 7);
    };
    {
        Pipe P = pipe(pre + "rope q", 3);
        const int qr = rope(P, q8);
        for (int g = 0; g < 3; ++g)   // masked to KV group g: head 3g + j
            wr(P, vx(P, Opcode::VxmMul, qr, 1, rd_const(P, gmask_[U(g)]), 1, 1, 0), mq[U(g)]);
        place(P);
    }
    {
        Pipe P = pipe(pre + "rope k", 1);
        wr_tile(P, rope(P, k8), T.K[U(jl_)], last_);
        place(P);
    }
    for (int g = 0; g < 3; ++g) keep("mq", mq[U(g)], l, 3 * g);

    // V^T of the current chunk: ABC(e_j) on the staging tile gives row j of V^T
    stage_ = "V^T";
    {
        Pipe P = pipe(pre + "V^T", kKv);
        wr_tile(P, vx(P, Opcode::VxmConvert, abc(P, T.S, rd(P, unit_)), 4, -1, 0, 1, 0), T.Vt[U(jl_)], 0);
        place(P);
    }

    // scores (int32, to MEM) and the per-head maximum: one K tile per pipeline (two tiles' scores would
    // leave their ABCs in the same cycle), the lane-wise max so far carried through MEM; after the last
    // tile, the rotation tree.
    stage_ = "scores+max";
    const Buf mx = act(false, 4, kQHeads);
    std::vector<Buf> sm;
    for (int j = 0; j < nT_; ++j) sm.push_back(act(true, 4, kQHeads));
    Buf macc;
    for (int j = 0; j < nT_; ++j) {
        Pipe P = pipe(pre + "scores " + std::to_string(j), kQHeads);
        int m = j > 0 ? rd32(P, macc) : -1;
        int s = abc(P, T.K[U(j)], rd_heads(P, mq, 0));
        if (j == jl_ && last_ < kLanes - 1) {   // keys after the new token: -2^30
            const int bias = vx(P, Opcode::VxmMul, rd_const(P, bias_), 1, -1, 0, 4, llama::kMaskBias / -64);
            s = vx(P, Opcode::VxmAdd, s, 4, bias, 4, 4, 0);
        }
        wr32(P, s, sm[U(j)]);
        m = m < 0 ? s : vx(P, Opcode::VxmMax, m, 4, s, 4, 4, 0);
        if (j + 1 < nT_) {
            const Buf na = act(false, 4, kQHeads, {&bias_});   // read at the start of the next pipeline, written at the end: no clash
            wr32(P, m, na);
            macc = na;
            place(P);
            continue;
        }
        // the VXM drives one direction per result, so the value both SXMs need is computed twice
        int mw = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN), me = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN);
        for (std::size_t r = 0; r < kRot.size(); ++r) {
            const int w = kRot[r];
            const int a = vx(P, Opcode::VxmMax, rotate(P, mw, 0, true, 1, nullptr), 4, rotate(P, mw, w, true, 0, &sel_w_[r]), 4, 4, 0);
            const int b = vx(P, Opcode::VxmMax, rotate(P, me, 2 * w, false, 0, &sel_e_[2 * r]), 4,
                             rotate(P, me, 3 * w, false, 1, &sel_e_[2 * r + 1]), 4, 4, 0);
            mw = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
            if (r + 1 < kRot.size()) me = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
        }
        mw = vx(P, Opcode::VxmMax, rotate(P, mw, 0, true, 1, nullptr), 4, rotate(P, mw, kLastRot, true, 0, &sel_w_[kRot.size()]), 4, 4, 0);
        wr32(P, mw, mx);
        place(P);
    }
    keep("mx", mx, l);

    // softmax: e = exp((s - m) c_score) in 15-bit fixed point, as two int8 digits
    stage_ = "softmax";
    std::vector<Buf> ehi, elo, p;
    for (int j = 0; j < nT_; ++j) {
        ehi.push_back(act(true, 2, kQHeads, {&sm[U(j)]}));
        elo.push_back(act(true, 2, kQHeads, {&sm[U(j)], &ehi.back()}));
        Pipe P = pipe(pre + "exp " + std::to_string(j), kQHeads);
        const int diff = vx(P, Opcode::VxmSub, rd32(P, sm[U(j)]), 4, rd32(P, mx), 4, 4, 0);
        int s = fx(P, Opcode::VxmMul, i2f(P, diff, 4), -1, L.c_score);
        s = fx(P, Opcode::VxmExp, s);
        s = fx(P, Opcode::VxmMul, s, -1, kExpScale);
        const int e = vx(P, Opcode::VxmConvert, s, 4, -1, 0, 4, 0, DataType::Fp32, DataType::Int32);
        wr(P, e, elo.back(), 0);
        wr(P, vx(P, Opcode::VxmConvert, e, 4, -1, 0, 1, 8), ehi.back());
        place(P);
    }
    // sum e over all keys: per chunk 256 * ABC(hi) + ABC(lo), accumulated in int32 across chunks
    auto chunk_sum = [&](Pipe& P, int j) {
        return two_digit(P, abc(P, ones_w_, rd(P, ehi[U(j)], 0)), 4, abc(P, ones_e_, rd(P, elo[U(j)], 0)), 4);
    };
    Buf sacc, r2;
    for (int j = 0; j + 1 < nT_; ++j) {
        Pipe P = pipe(pre + "sum " + std::to_string(j), kQHeads);
        int s = chunk_sum(P, j);
        if (j > 0) s = vx(P, Opcode::VxmAdd, s, 4, rd32(P, sacc), 4, 4, 0);
        const Buf na = act(false, 4, kQHeads);
        wr32(P, s, na);
        sacc = na;
        place(P);
    }
    auto probs = [&](Pipe& P, int j, int rr) {   // p = sat8(round(f(e) r^2 128)), e from its digits
        int y = i2f(P, two_digit(P, rd(P, ehi[U(j)], 1), 1, rd(P, elo[U(j)], 1), 1), 4);
        y = fx(P, Opcode::VxmMul, y, rr);
        y = fx(P, Opcode::VxmMul, y, -1, 128.0f);
        p.push_back(act(false, 1, kQHeads, [&] { std::vector<const Buf*> v; for (const Buf& b : p) v.push_back(&b); return v; }()));
        wr(P, f2i8(P, y), p.back());
    };
    std::vector<Buf> pend;
    {
        const int j = nT_ - 1;
        Pipe P = pipe(pre + "normalize", kQHeads);
        int s = chunk_sum(P, j);
        if (nT_ > 1) s = vx(P, Opcode::VxmAdd, s, 4, rd32(P, sacc), 4, 4, 0);
        s = vx(P, Opcode::VxmMax, s, 4, -1, 0, 4, 1);
        s = fx(P, Opcode::VxmRsqrt, i2f(P, s, 4));
        s = fx(P, Opcode::VxmMul, s, s);
        if (nT_ > 1) {
            r2 = act(false, 4, kQHeads, {&sacc});
            wr32(P, s, r2);
        }
        probs(P, j, s);
        place(P);
    }
    for (int j = 0; j + 1 < nT_; ++j) {   // the other chunks, with r^2 from MEM (fp32 bits)
        Pipe P = pipe(pre + "p " + std::to_string(j), kQHeads);
        probs(P, j, rd32(P, r2));
        place(P);
    }
    // p.back() is the last chunk's (computed first); put p in chunk order
    std::vector<Buf> pc(U(nT_));
    pc[U(nT_ - 1)] = p[0];
    for (int j = 0; j + 1 < nT_; ++j) pc[U(j)] = p[U(j + 1)];
    for (int j = 0; j < nT_; ++j) keep("p" + std::to_string(j), pc[U(j)], l);

    // A.V: ABC of p_h on the V^T tiles, int32 partial sums across chunks of 4 tiles; then masked to
    // head h's group lanes
    stage_ = "A.V";
    const Buf abuf = act(true, 3, kQHeads, {&amask_});
    Buf part;
    for (int c0 = 0; c0 < nT_; c0 += 4) {
        const int c1 = std::min(nT_, c0 + 4);
        Pipe P = pipe(pre + "A.V " + std::to_string(c0), kQHeads);
        int acc = c0 > 0 ? rd32(P, part) : -1;
        for (int j = c0; j < c1; ++j) {
            const int y = abc(P, T.Vt[U(j)], rd(P, pc[U(j)]));
            acc = acc < 0 ? y : vx(P, Opcode::VxmAdd, acc, 4, y, 4, 4, 0);
        }
        if (c1 < nT_) {
            const Buf np = act(true, 4, kQHeads, {&amask_});
            wr32(P, acc, np);
            part = np;
            place(P);
            continue;
        }
        const int a8 = requant(P, acc, L.rat, nullptr);
        wr(P, vx(P, Opcode::VxmMul, a8, 1, rd(P, amask_), 1, 1, 0), abuf);
        place(P);
    }
    keep("a", abuf, l);

    // merge heads j, 3 + j, 6 + j (disjoint lanes) into word j; O projection with the residual
    stage_ = "merge,o";
    const Buf o = act(false, 3, 3, {&abuf});
    {
        Pipe P = pipe(pre + "merge", 3);
        int s = vx(P, Opcode::VxmAdd, rd(P, view(abuf, 0, 3)), 1, rd(P, view(abuf, 3, 3)), 1, 4, 0);
        s = vx(P, Opcode::VxmAdd, s, 4, rd(P, view(abuf, 6, 3)), 1, 4, 0);
        wr(P, vx(P, Opcode::VxmConvert, s, 4, -1, 0, 1, 0), o);
        place(P);
    }
    const Vec x1 = act2(true, 3);
    for (int s = 0; s < 2; ++s) {
        Pipe P = pipe(pre + "o" + std::to_string(s), 1);
        int acc = -1;
        for (int j = 0; j < 3; ++j) {
            const int y = abc(P, T.o[U(s)][U(j)], rd(P, view(o, j, 1), j));
            acc = acc < 0 ? y : vx(P, Opcode::VxmAdd, acc, 4, y, 4, 4, 0);
        }
        wr(P, requant(P, acc, L.ro, &x[U(s)]), x1[U(s)]);
        place(P);
    }
    keep("o", o, l);
    keep("x1", x1, l);

    stage_ = "norm2";
    const Vec n2 = norm(pre + "norm2", x1, L.c_norm2, 2);
    keep("n2", n2, l);

    stage_ = "gate,up";
    const Buf gb = act(true, 2, 5), ub = act(true, 1, 5, {&gb});
    for (int i = 0; i < 5; ++i) {
        Pipe P = pipe(pre + "gate,up " + std::to_string(i), 1);
        wr(P, requant(P, proj2(P, T.gate[U(i)], n2, 0), L.rgate, nullptr), view(gb, i, 1));
        wr(P, requant(P, proj2(P, T.up[U(i)], n2, 1), L.rup, nullptr), view(ub, i, 1));
        place(P);
    }
    keep("g", gb, l);
    keep("u", ub, l);

    stage_ = "SwiGLU";
    const Buf hb = act(false, 4, 5, {&gb, &ub});
    {
        Pipe P = pipe(pre + "swiglu", 5);
        int a = fx(P, Opcode::VxmMul, i2f(P, rd(P, gb, 0), 1), -1, L.c_tanh);
        a = fx(P, Opcode::VxmAdd, fx(P, Opcode::VxmTanh, a), -1, 1.0f);
        int b = vx(P, Opcode::VxmMul, rd(P, gb, 1), 1, rd(P, ub), 1, 4, 0);
        b = fx(P, Opcode::VxmMul, i2f(P, b, 4), -1, L.c_glu);
        wr(P, f2i8(P, fx(P, Opcode::VxmMul, a, b)), hb);
        place(P);
    }
    keep("h", hb, l);

    // down: 5 input slabs = 4 ABCs, an int32 partial sum in MEM, then the fifth with the residual
    stage_ = "down";
    const Vec x2 = act2(true, 3);
    for (int s = 0; s < 2; ++s) {
        const Buf part2 = act(true, 4, 1, {&x1[U(s)]});
        {
            Pipe P = pipe(pre + "down" + std::to_string(s) + "a", 1);
            int acc = -1;
            for (int i = 0; i < 4; ++i) {
                const int y = abc(P, T.down[U(s)][U(i)], rd(P, view(hb, i, 1), i));
                acc = acc < 0 ? y : vx(P, Opcode::VxmAdd, acc, 4, y, 4, 4, 0);
            }
            wr32(P, acc, part2);
            place(P);
        }
        Pipe P = pipe(pre + "down" + std::to_string(s) + "b", 1);
        const int acc = vx(P, Opcode::VxmAdd, rd32(P, part2), 4, abc(P, T.down[U(s)][4], rd(P, view(hb, 4, 1))), 4, 4, 0);
        wr(P, requant(P, acc, L.rdown, &x1[U(s)]), x2[U(s)]);
        place(P);
    }
    keep("x2", x2, l);
    x = x2;
}

void SmolCompiler::compile(int token) {
    const int nl = static_cast<int>(snet_.layers.size());
    C_ = snet_.ctx;
    nT_ = C_ / kLanes + 1;
    jl_ = C_ / kLanes;
    last_ = C_ % kLanes;
    if (token < 0 || token >= kVocab) throw std::runtime_error("smollm: token out of range");

    // Tiles needed: 3 constant, per layer 46 weight + K and V^T per chunk + staging, 308 LM head. The 72
    // non-activation slices hold 1,836 tiles; keep a margin for the select words and the instruction text.
    const int need = 3 + nl * (46 + 2 * nT_ + 1) + kVocabP / kLanes * 2;
    act_tiles_ = need > 1800;
    // constant tiles
    ones_w_ = tile(true, false, [](int, Vector& v) { v.fill(1); });
    ones_e_ = tile(false, false, [](int, Vector& v) { v.fill(1); });
    perm_ = tile(true, false, [](int r, Vector& v) {   // rotate_half: row r = -e(r + 32) or e(r - 32) inside the head
        if (r >= kKv) return;
        if (r % kHd < kHd / 2) v[U(r + kHd / 2)] = b8(-1);
        else v[U(r - kHd / 2)] = 1;
    });
    // constant words. RoPE's (cos, sin, group masks) are on the East side, away from q8 and k8.
    auto word = [&](Buf b, const std::function<int(int)>& lane) {
        Vector v{};
        for (int i = 0; i < kLanes; ++i) v[U(i)] = b8(lane(i));
        sim_.mem(b.slices[0])[U(b.base)] = v;
        return b;
    };
    cos_ = word(cnst(false, 1), [&](int i) { return i < kKv ? snet_.cos8[U(i % kHd)] : 0; });
    sin_ = word(cnst(false, 1, {&cos_}), [&](int i) { return i < kKv ? snet_.sin8[U(i % kHd)] : 0; });
    for (int g = 0; g < 3; ++g) {
        std::vector<const Buf*> av{&cos_, &sin_};
        for (int k = 0; k < g; ++k) av.push_back(&gmask_[U(k)]);
        gmask_[U(g)] = word(cnst(false, 1, av), [g](int i) { return i / kHd == g && i < kKv ? 1 : 0; });
    }
    bias_ = word(cnst(false, 1), [&](int i) { return jl_ * kLanes + i > C_ ? -64 : 0; });
    unit_ = cnst(true, kKv);
    for (int j = 0; j < kKv; ++j) {
        Vector v{};
        v[U(j)] = 1;
        sim_.mem(unit_.slices[0])[U(unit_.base + j)] = v;
    }
    amask_ = cnst(true, kQHeads, {&unit_});
    for (int h = 0; h < kQHeads; ++h) {
        Vector v{};
        for (int i = 0; i < kKv; ++i) v[U(i)] = i / kHd == h / kGroup ? 1 : 0;
        sim_.mem(amask_.slices[0])[U(amask_.base + h)] = v;
    }
    // Select codes: 2 (South-shifted) where i + w < 320, else 1 (North-shifted); every word in its own slice
    auto sel_word = [&](bool west, int w, std::vector<Buf>& dst) {
        std::vector<const Buf*> av;
        for (const Buf& b : dst) av.push_back(&b);
        Buf b = pool_word(west, av);
        Vector v;
        for (int i = 0; i < kLanes; ++i) v[U(i)] = i + w < kLanes ? 2 : 1;
        sim_.mem(b.slices[0])[U(b.base)] = v;
        dst.push_back(b);
    };
    sel_w_.reserve(kRot.size() + 1);
    sel_e_.reserve(2 * kRot.size());
    for (int w : kRot) {
        sel_word(true, w, sel_w_);
        sel_word(false, 2 * w, sel_e_);
        sel_word(false, 3 * w, sel_e_);
    }
    sel_word(true, kLastRot, sel_w_);

    // weights and the KV cache, layer by layer
    lt_.assign(U(nl), LayerTiles{});
    for (int l = 0; l < nl; ++l) {
        const LayerW& W = snet_.layers[U(l)];
        LayerTiles& T = lt_[U(l)];
        for (int j = 0; j < 3; ++j)
            for (int s = 0; s < 2; ++s)
                T.q[U(j)][U(s)] = tile(s == 0, false, [&](int r, Vector& v) {   // row (g, d) = query head 3g + j, lane d
                    if (r >= kKv) return;
                    const int h = kGroup * (r / kHd) + j, d = r % kHd;
                    for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.wq[U(h * kHd + d) * kDp + U(s * kLanes + c)]);
                });
        for (int s = 0; s < 2; ++s) {
            T.k[U(s)] = tile(s == 0, false, [&](int r, Vector& v) {
                if (r < kKv) for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.wk[U(r) * kDp + U(s * kLanes + c)]);
            });
            T.v[U(s)] = tile(s == 0, false, [&](int r, Vector& v) {
                if (r < kKv) for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.wv[U(r) * kDp + U(s * kLanes + c)]);
            });
        }
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 3; ++j)
                T.o[U(s)][U(j)] = tile((s == 0) == (j < 2), false, [&](int r, Vector& v) {   // column (g, d) = head 3g + j, lane d
                    const int out = s * kLanes + r;
                    for (int c = 0; c < kKv; ++c) v[U(c)] = b8(W.wo[U(out) * kDm + U((kGroup * (c / kHd) + j) * kHd + c % kHd)]);
                });
        for (int i = 0; i < 5; ++i)
            for (int s = 0; s < 2; ++s) {
                T.gate[U(i)][U(s)] = tile(s == 0, false, [&](int r, Vector& v) {
                    for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.gate[U(i * kLanes + r) * kDp + U(s * kLanes + c)]);
                });
                T.up[U(i)][U(s)] = tile(s == 0, false, [&](int r, Vector& v) {
                    for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.up[U(i * kLanes + r) * kDp + U(s * kLanes + c)]);
                });
            }
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < 5; ++i)
                T.down[U(s)][U(i)] = tile(i < 4 ? i % 2 == 0 : s == 0, false, [&](int r, Vector& v) {
                    for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(W.down[U(s * kLanes + r) * kFfp + U(i * kLanes + c)]);
                });
        // KV cache of tokens 0 .. C - 1; the new token's row and column are written by the program
        for (int j = 0; j < nT_; ++j) {
            T.K.push_back(tile(j % 2 == 0, true, [&](int r, Vector& v) {
                const int f = j * kLanes + r;
                if (f < C_) for (int c = 0; c < kKv; ++c) v[U(c)] = b8(W.kc[U(f) * kKv + U(c)]);
            }));
            T.Vt.push_back(tile(j % 2 == 0, true, [&](int r, Vector& v) {
                if (r >= kKv) return;
                for (int c = 0; c < kLanes; ++c) {
                    const int f = j * kLanes + c;
                    if (f < C_) v[U(c)] = b8(W.vc[U(f) * kKv + U(r)]);
                }
            }));
        }
        T.S = tile(false, true, [&](int r, Vector& v) {
            const int f = jl_ * kLanes + r;
            if (f < C_) for (int c = 0; c < kKv; ++c) v[U(c)] = b8(W.vc[U(f) * kKv + U(c)]);
        });
    }
    // LM head = the embedding table (tied): tile (jv, s) row r = token jv * 320 + r, input slab s
    for (int jv = 0; jv < kVocabP / kLanes; ++jv) {
        std::array<Tile, 2> h;
        for (int s = 0; s < 2; ++s)
            h[U(s)] = tile(s == 0, false, [&](int r, Vector& v) {
                const std::int8_t* e = &snet_.embed[U(jv * kLanes + r) * kDp + U(s * kLanes)];
                for (int c = 0; c < kLanes; ++c) v[U(c)] = b8(e[c]);
            });
        head_.push_back(h);
    }

    // the program: embedding row (read from the LM head tiles), the layers, final norm, LM head
    region(1);
    layer_now_ = -1;
    stage_ = "embed";
    Vec x = act2(true, 3);
    for (int s = 0; s < 2; ++s) {
        const Tile& t = head_[U(token / kLanes)][U(s)];
        const int r = token % kLanes;
        Buf row;
        row.slices = {t.slices[U(r % 16)]};
        row.bank = t.bank;
        row.base = t.at(r % 16) + r / 16;
        row.n = 1;
        Pipe P = pipe("embed " + std::to_string(s), 1);
        wr(P, rd(P, row), x[U(s)]);
        place(P);
    }
    keep("x0", x, -1);
    for (int l = 0; l < nl; ++l) layer(l, x);
    region(nl % 2);
    layer_now_ = nl;
    stage_ = "final norm";
    const Vec nf = norm("final norm", x, snet_.c_norm_f, 2);
    keep("nf", nf, nl);
    stage_ = "LM head";
    for (int jv = 0; jv < kVocabP / kLanes; ++jv) {
        const Buf lg = act(true, 4, 1);
        Pipe P = pipe("head " + std::to_string(jv), 1);
        const int a = abc(P, head_[U(jv)][0], rd(P, nf[0], jv % 2));
        const int b = abc(P, head_[U(jv)][1], rd(P, nf[1], jv % 2));
        wr32(P, vx(P, Opcode::VxmAdd, a, 4, b, 4, 4, 0), lg);
        place(P);
        logit_buf_.push_back(lg);
    }
    for (const llama::StageStat& st : stages)
        if (st.name == "LM head") logits_end = std::max(logits_end, st.last);
    if (std::getenv("LPU_TILEDBG")) {
        int cmax = 0, amax = 0;
        for (int g = 0; g < kMemSlices; ++g)
            if (Floorplan::mem_index(g) < kAct)
                for (int b = 0; b < 2; ++b) {
                    cmax = std::max(cmax, cptr_[U(g)][U(b)] - (b * kBankWords + 1));
                    amax = std::max(amax, ahigh_[U(g)][U(b)] - (b * kBankWords + 1 + kConstW));
                }
        std::fprintf(stderr, "constants use %d words per bank, activations %d (both regions), region peaks %d %d\n", cmax, amax,
                     region_peak_[0], region_peak_[1]);
    }
    // instruction text may go anywhere above the activations' high-water mark
    for (int g = 0; g < kMemSlices; ++g)
        if (Floorplan::mem_index(g) < kAct)
            for (int b = 0; b < 2; ++b) next_[U(g)][U(b)] = std::max(next_[U(g)][U(b)], ahigh_[U(g)][U(b)]);
}

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------
std::string SmolCompiler::compare(const Golden& G, Simulator& s, int* checked) const {
    std::string bad;
    *checked = 0;
    const int nl = static_cast<int>(snet_.layers.size()), F = C_ + 1;
    auto i8 = [&](int g, int a, int i) { return static_cast<int>(static_cast<std::int8_t>(s.mem(g)[U(a)][U(i)])); };
    auto report = [&](const std::string& name, std::size_t diff) {
        ++*checked;
        if (diff) bad += name + " (" + std::to_string(diff) + ") ";
    };
    for (const Kept& k : kept_) {
        if (reuse_ && k.layer < nl - 1) continue;   // its activation region was reused since
        const LayerTrace* T = k.layer >= 0 && k.layer < nl ? &G.layers[U(k.layer)] : nullptr;
        std::function<int(int, int)> want;
        const std::string& n = k.name;
        if (n == "x0") want = [&](int w, int i) { return G.x0[U(w * kLanes + i)]; };
        else if (n == "nf") want = [&](int w, int i) { return G.nf[U(w * kLanes + i)]; };
        else if (n == "n1") want = [=](int w, int i) { return T->n1[U(w * kLanes + i)]; };
        else if (n == "x1") want = [=](int w, int i) { return T->x1[U(w * kLanes + i)]; };
        else if (n == "n2") want = [=](int w, int i) { return T->n2[U(w * kLanes + i)]; };
        else if (n == "x2") want = [=](int w, int i) { return T->x2[U(w * kLanes + i)]; };
        else if (n == "g") want = [=](int w, int i) { return T->g[U(w * kLanes + i)]; };
        else if (n == "u") want = [=](int w, int i) { return T->u[U(w * kLanes + i)]; };
        else if (n == "h") want = [=](int w, int i) { return T->h[U(w * kLanes + i)]; };
        else if (n == "q8") want = [=](int w, int i) { return i < kKv ? T->q8[U((kGroup * (i / kHd) + w) * kHd + i % kHd)] : 0; };
        else if (n == "k8") want = [=](int, int i) { return i < kKv ? T->k8[U(i)] : 0; };
        else if (n == "mq") want = [=](int w, int i) { return i < kKv && i / kHd == w / kGroup ? T->q[U(w * kHd + i % kHd)] : 0; };
        else if (n == "a") want = [=](int w, int i) { return i < kKv && i / kHd == w / kGroup ? T->at[U(w * kHd + i % kHd)] : 0; };
        else if (n == "o") want = [=](int w, int i) { return i < kKv ? T->at[U((kGroup * (i / kHd) + w) * kHd + i % kHd)] : 0; };
        else if (n[0] == 'p') {
            const int j = std::stoi(n.substr(1));
            want = [=](int w, int i) { const int f = j * kLanes + i; return f < F ? T->p[U(w * F + f)] : 0; };
        } else if (n == "mx") {   // int32, byte plane b in slice b
            std::size_t diff = 0;
            for (int w = 0; w < k.b.n; ++w)
                for (int i = 0; i < kLanes; ++i) {
                    std::uint32_t u = 0;
                    for (int b = 0; b < 4; ++b) u |= static_cast<std::uint32_t>(s.mem(k.b.slices[U(b)])[U(k.b.base + w)][U(i)]) << (8 * b);
                    diff += static_cast<std::int32_t>(u) != T->smax[U(w)];
                }
            report(std::to_string(k.layer) + ".mx", diff);
            continue;
        } else continue;
        std::size_t diff = 0;
        for (int g : k.b.slices)
            for (int w = 0; w < k.b.n; ++w)
                for (int i = 0; i < kLanes; ++i) diff += i8(g, k.b.base + w, i) != want(w + k.off, i);
        report((k.layer >= 0 && k.layer < nl ? std::to_string(k.layer) + "." : "") + n + (k.off ? "@" + std::to_string(k.off) : ""), diff);
    }
    // KV tiles (never reused): the new K row, the staging row, the current chunk's V^T
    for (int l = 0; l < nl; ++l) {
        const LayerTrace& T = G.layers[U(l)];
        const LayerTiles& L = lt_[U(l)];
        const LayerW& W = snet_.layers[U(l)];
        auto row = [&](const Tile& t, int f, int i) { return i8(t.slices[U(f % 16)], t.at(f % 16) + f / 16, i); };
        std::size_t dk = 0, ds = 0, dv = 0;
        for (int i = 0; i < kLanes; ++i) {
            dk += row(L.K[U(jl_)], last_, i) != (i < kKv ? T.k[U(i)] : 0);
            ds += row(L.S, last_, i) != (i < kKv ? T.v8[U(i)] : 0);
        }
        for (int r = 0; r < kLanes; ++r)
            for (int c = 0; c < kLanes; ++c) {
                const int f = jl_ * kLanes + c;
                const int want = r >= kKv ? 0 : f < C_ ? W.vc[U(f) * kKv + U(r)] : f == C_ ? T.v8[U(r)] : 0;
                dv += row(L.Vt[U(jl_)], r, c) != want;
            }
        report(std::to_string(l) + ".k", dk);
        report(std::to_string(l) + ".v", ds);
        report(std::to_string(l) + ".vt", dv);
    }
    return bad;
}

std::size_t SmolCompiler::wrong_logits(const Golden& G, Simulator& s) const {
    std::size_t wrong = 0;
    for (std::size_t jv = 0; jv < logit_buf_.size(); ++jv) {
        const Buf& b = logit_buf_[jv];
        for (int i = 0; i < kLanes; ++i) {
            std::uint32_t u = 0;
            for (int k = 0; k < 4; ++k) u |= static_cast<std::uint32_t>(s.mem(b.slices[U(k)])[U(b.base)][U(i)]) << (8 * k);
            wrong += static_cast<std::int32_t>(u) != G.logits[jv * kLanes + U(i)];
        }
    }
    return wrong;
}

}  // namespace smol
}  // namespace lpu
