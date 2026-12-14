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
constexpr std::array<int, 4> kRotP = {1, 5, 25, 125};   // prefill max rounds: rotations by w, 2w, 3w, 4w
std::size_t U(int i) { return static_cast<std::size_t>(i); }
const llama::Net& no_net() { static const llama::Net n; return n; }   // the toy's Net is not used
std::uint8_t b8(int v) { return static_cast<std::uint8_t>(static_cast<std::int8_t>(v)); }
// Max tree over 320 lanes: round r rotates by w = kRot[r] on the West SXM and by 2w, 3w on the East
// one, so the window of lanes each lane has seen grows 1 -> 4 -> 16 -> 64 -> 256; a last rotation by
// 64 on the West SXM covers all 320.
constexpr std::array<int, 4> kRot = {1, 4, 16, 64};
constexpr int kLastRot = 64;
// V^T tiles hold rows 0 .. 191 (the 192 KV dims) in 12 words per slice, not 20: 40% of V^T is zero rows
// otherwise (a memory reason: 9 MB at 2048 tokens). LW reads the 12 words, then words 0 .. 7 again as rows
// 192 .. 319: those A.V output lanes are past 192 and the lane mask (amask_) zeroes them.
constexpr int kVtWords = (kKv + 15) / 16;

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
            if (Floorplan::mem_index(g) < kAct) next_[U(g)][U(b)] = lo + kConstW + 2 * reg_w_;   // instruction text goes above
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
            for (int b = 0; b < 2; ++b) {
                aptr_[U(g)][U(b)] = b * kBankWords + 1 + kConstW + r * reg_w_;
                auto& lv = live_[U(g)][U(b)];   // the region's buffers from two layers ago are all dead
                const int lo = aptr_[U(g)][U(b)], hi = lo + reg_w_;
                lv.erase(std::remove_if(lv.begin(), lv.end(), [&](const std::pair<int, int>& iv) { return iv.first >= lo && iv.first < hi; }),
                         lv.end());
            }
}

void SmolCompiler::free_act(const Buf& b) {
    if (!frees() || b.slices.empty()) return;
    for (int g : b.slices) {
        auto& lv = live_[U(g)][U(b.bank)];
        const auto it = std::find(lv.begin(), lv.end(), std::make_pair(b.base, b.base + b.n));
        if (it == lv.end()) throw std::runtime_error("smollm: freeing a buffer that is not live");
        lv.erase(it);
    }
    for (Kept& k : kept_)   // an intermediate kept for checking in these words may be overwritten now
        if (k.b.bank == b.bank && k.b.base < b.base + b.n && b.base < k.b.base + k.b.n)
            for (int g : k.b.slices)
                if (std::find(b.slices.begin(), b.slices.end(), g) != b.slices.end()) k.stale = true;
}

// bank >= 0 forces the bank (prefill: a pipeline that reads one buffer while it writes another on the
// same slices for n_ cycles needs them in different banks).
Buf SmolCompiler::act(bool west, int copies, int n, const std::vector<const Buf*>& avoid, int bank) {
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
    if (bank >= 0) b.bank = bank;
    b.n = n;
    const int limit = b.bank * kBankWords + 1 + kConstW + (reuse_ ? (cur_region_ + 1) * reg_w_ : 2 * reg_w_);
    if (frees()) {   // first fit below every live buffer of these slices
        b.base = limit - reg_w_;
        for (bool moved = true; moved;) {
            moved = false;
            for (int g : b.slices)
                for (const auto& iv : live_[U(g)][U(b.bank)])
                    if (iv.first < b.base + n && b.base < iv.second) { b.base = iv.second; moved = true; }
        }
        for (int g : b.slices) {
            use_[U(g)]++;
            live_[U(g)][U(b.bank)].push_back({b.base, b.base + n});
        }
    } else {
        for (int g : b.slices) { b.base = std::max(b.base, aptr_[U(g)][U(b.bank)]); use_[U(g)]++; }
    }
    if (b.base + n > limit) throw std::runtime_error("smollm: activation region full");
    region_peak_[U(cur_region_)] = std::max(region_peak_[U(cur_region_)], b.base + n - (limit - reg_w_));
    for (int g : b.slices) {
        aptr_[U(g)][U(b.bank)] = b.base + n;
        ahigh_[U(g)][U(b.bank)] = std::max(ahigh_[U(g)][U(b.bank)], b.base + n);
    }
    runtime_words += static_cast<std::uint64_t>(n) * b.slices.size();
    return b;
}

SmolCompiler::Vec SmolCompiler::act2(bool west, int copies, const std::vector<const Buf*>& avoid, std::array<int, 2> bank) {
    Vec v;
    v[0] = act(west, copies, n_, avoid, bank[0]);   // n_ tokens, one word each
    std::vector<const Buf*> a1 = avoid;
    a1.push_back(&v[0]);
    v[1] = act(west, copies, n_, a1, bank[1]);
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
Tile SmolCompiler::tile(bool west, bool runtime, const std::function<void(int, Vector&)>& row, int words) {
    // every slice of the hemisphere offers its emptier bank; take the 16 slices with the most room
    // Activation slices take tiles only when the model does not fit without them (act_tiles_), and then
    // drain at the same rate as the others (a tile needs 16 slices of one side, a side has 8 activation
    // slices, so they cannot be kept for last); KV tiles, which the program
    // writes, never share a slice with a constant (a pipeline may not read and write one bank at once).
    struct Slot { int g, bank, base, free; bool act; };
    std::vector<Slot> slots;
    std::vector<int> busy;
    for (const Buf* c : {&cos_, &sin_, &gmask_[0], &gmask_[1], &gmask_[2], &bias_, &unit_, &amask_, &cos_tab_, &sin_tab_, &tri_, &cosp_,
                         &sinp_, &cmp_, &cm_tab_})
        busy.insert(busy.end(), c->slices.begin(), c->slices.end());
    for (int i = 0; i < kMemPerHem; ++i) {
        const int g = Floorplan::mem_global(west, i);
        const bool in_act = i < kAct;
        if (runtime && std::find(busy.begin(), busy.end(), g) != busy.end()) continue;
        if (runtime && in_act && prefill_) continue;   // prefill writes n_ rows while it reads activations there
        Slot best{g, -1, 0, -1, in_act};
        for (int b = 0; b < 2; ++b) {
            const int fr = (b + 1) * kBankWords - next_[U(g)][U(b)];
            if (fr >= words && fr > best.free) best = {g, b, next_[U(g)][U(b)], fr, in_act};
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
    t.words = words;   // < 20: a short tile, rows 0 .. 16 words - 1; LW reads its words over and over (rows alias)
    t.id = next_tile_++;
    for (int s = 0; s < 16; ++s) {
        const Slot& sl = slots[U(s)];
        t.slices.push_back(sl.g);
        t.bases.push_back(sl.base);
        next_[U(sl.g)][U(sl.bank)] = sl.base + words;
    }
    t.bank = slots[0].bank;
    t.base = t.bases[0];
    for (int f = 0; f < 16 * words; ++f) {
        Vector v{};
        row(f, v);
        sim_.mem(t.slices[U(f % 16)])[U(t.at(f % 16) + f / 16)] = v;
    }
    (runtime ? kv_words : weight_words) += static_cast<std::uint64_t>(16 * words);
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

// Vector (3g + j) n + t (query head 3g + j of token t, masked to group g) = word j n + t of group g's
// buffer: one edge fed by three reads, each covering a third of the 9n vectors.
int SmolCompiler::rd_heads(Pipe& P, const std::array<Buf, 3>& mq, int pref, int grp) {
    const int e = P.p.add_edge(1);
    for (int g = grp < 0 ? 0 : grp; g < (grp < 0 ? 3 : grp + 1); ++g) {
        const Buf& b = mq[U(g)];
        int sl = -1;
        for (std::size_t k = 0; k < b.slices.size() && sl < 0; ++k) {
            const int c = b.slices[(static_cast<std::size_t>(pref) + k) % b.slices.size()];
            if (std::find(P.rd.begin(), P.rd.end(), c) == P.rd.end()) sl = c;
        }
        if (sl < 0) throw std::runtime_error("smollm: pipeline " + P.p.name + " needs another replica of the masked q");
        P.rd.push_back(sl);
        P.p.produce(P.p.add_op(mem_read(sl, b.base, 3 * n_, grp < 0 ? 3 * n_ * g : 0)), e, 0, 1);
    }
    return e;
}

// Rows off .. off + n_ - 1 of b, reps times over (vector r n_ + m = row off + m): one edge, reps reads.
int SmolCompiler::rd_rep(Pipe& P, const Buf& b, int off, int reps) {
    const int g = b.slices[0];
    if (std::find(P.rd.begin(), P.rd.end(), g) != P.rd.end()) throw std::runtime_error("smollm: pipeline " + P.p.name + " reads a table from a slice it already reads");
    P.rd.push_back(g);
    const int e = P.p.add_edge(1);
    for (int r = 0; r < reps; ++r) P.p.produce(P.p.add_op(mem_read(g, b.base + off, n_, r * n_)), e, 0, 1);
    return e;
}

// Word w of b for vectors w n_ .. w n_ + n_ - 1 (address stride 0 in each read).
int SmolCompiler::rd_words(Pipe& P, const Buf& b, int words) {
    const int g = b.slices[0];
    if (std::find(P.rd.begin(), P.rd.end(), g) != P.rd.end()) throw std::runtime_error("smollm: pipeline " + P.p.name + " reads a constant from a slice it already reads");
    P.rd.push_back(g);
    const int e = P.p.add_edge(1);
    for (int w = 0; w < words; ++w) {
        POp o = mem_read(g, b.base + w, n_, w * n_);
        o.stride = 0;
        o.label = "read const";
        P.p.produce(P.p.add_op(o), e, 0, 1);
    }
    return e;
}

// n words in `copies` tile slices of one side (one base address), bump-allocated for good.
Buf SmolCompiler::pool_buf(bool west, int copies, int n, const std::vector<const Buf*>& avoid) {
    const int bank = flip_++ % 2;
    std::vector<int> cand;
    for (int i = kAct; i < kMemPerHem; ++i) {
        const int g = Floorplan::mem_global(west, i);
        bool skip = false;
        for (const Buf* b : avoid) skip = skip || std::find(b->slices.begin(), b->slices.end(), g) != b->slices.end();
        if (!skip) cand.push_back(g);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return next_[U(a)][U(bank)] < next_[U(b)][U(bank)]; });
    if (static_cast<int>(cand.size()) < copies) throw std::runtime_error("smollm: not enough tile slices for a buffer");
    Buf b;
    b.slices.assign(cand.begin(), cand.begin() + copies);
    b.bank = bank;
    b.n = n;
    for (int g : b.slices) b.base = std::max(b.base, next_[U(g)][U(bank)]);
    if (b.base + n > (bank + 1) * kBankWords) throw std::runtime_error("smollm: MEM full (buffer)");
    for (int g : b.slices) next_[U(g)][U(bank)] = b.base + n;
    aux_words += static_cast<std::uint64_t>(n) * b.slices.size();
    return b;
}

// Per-vector maximum over the 320 lanes of the int32 edge m, left in every lane. The VXM drives one
// direction per result, so the value both SXMs need is computed twice.
int SmolCompiler::max_tree(Pipe& P, int m) {
    int mw = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN), me = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN);
    for (std::size_t r = 0; r < kRot.size(); ++r) {
        const int w = kRot[r];
        const int a = vx(P, Opcode::VxmMax, rotate(P, mw, 0, true, 1, nullptr), 4, rotate(P, mw, w, true, 0, &sel_w_[r]), 4, 4, 0);
        const int b = vx(P, Opcode::VxmMax, rotate(P, me, 2 * w, false, 0, &sel_e_[2 * r]), 4,
                         rotate(P, me, 3 * w, false, 1, &sel_e_[2 * r + 1]), 4, 4, 0);
        mw = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
        if (r + 1 < kRot.size()) me = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
    }
    return vx(P, Opcode::VxmMax, rotate(P, mw, 0, true, 1, nullptr), 4, rotate(P, mw, kLastRot, true, 0, &sel_w_[kRot.size()]), 4, 4, 0);
}

// Prefill: the per-vector maximum over 320 lanes of the int32 vectors in tree_[0] (both replicas), into
// out. Round r takes the max of the vector and its rotations by w, 2w (West SXM), 3w, 4w (East SXM), w =
// 1, 5, 25, 125, so the window of lanes each lane has seen grows 1 -> 5 -> 25 -> 125 -> 625 >= 320. One
// pipeline per round (a round uses every shifter set once; with 3 n_ to 9 n_ vectors a pipeline cannot reuse
// one); replica 1 gives the unrotated copy, which meets the rotated ones without waiting.
void SmolCompiler::max_rounds(const std::string& pre, const Buf& out) {
    for (std::size_t r = 0; r < kRotP.size(); ++r) {
        const std::array<Buf, 2>& in = tree_[r % 2];
        Pipe P = pipe(pre + "max " + std::to_string(r), kQHeads / attn_groups * n_);
        const int m = rd32(P, in[0]);
        const int mw = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN), me = vx(P, Opcode::VxmMax, m, 4, -1, 0, 4, INT32_MIN);
        const int w = kRotP[r];
        const Buf* sel = &sel_p_[4 * r];
        const int a = vx(P, Opcode::VxmMax, rotate(P, mw, w, true, 0, sel), 4, rotate(P, mw, 2 * w % kLanes, true, 1, sel + 1), 4, 4, 0);
        const int b = vx(P, Opcode::VxmMax, rotate(P, me, 3 * w % kLanes, false, 0, sel + 2), 4,
                         rotate(P, me, 4 * w % kLanes, false, 1, sel + 3), 4, 4, 0);
        const int y = vx(P, Opcode::VxmMax, vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0), 4, rd32(P, in[1]), 4, 4, 0);
        if (r + 1 < kRotP.size()) {
            for (const Buf& o : tree_[(r + 1) % 2]) wr32(P, y, o);
        } else {   // and max - bias, so the softmax of the current chunk's keys needs no mask (s + bias - m = s - (m - bias))
            wr32(P, y, out);
            if (periodic) {   // two masked copies: their own pipeline (this one has no streams left)
                place(P);
                Pipe Q = pipe(pre + "max masks", kQHeads / attn_groups * n_);
                const int m = rd32(Q, out);   // the current chunk's tile: keys not written yet; the pass tile: the triangle
                const int bc = vx(Q, Opcode::VxmMul, rd_const(Q, cmp_), 1, -1, 0, 4, llama::kMaskBias / -64);
                wr32(Q, vx(Q, Opcode::VxmSub, m, 4, bc, 4, 4, 0), mxb_);
                const int bt = vx(Q, Opcode::VxmMul, rd_rep(Q, tri_, 0, kQHeads / attn_groups), 1, -1, 0, 4, llama::kMaskBias / -64);
                wr32(Q, vx(Q, Opcode::VxmSub, m, 4, bt, 4, 4, 0), mxp_);
                place(Q);
                return;
            } else {
                const int bias = vx(P, Opcode::VxmMul, rd_rep(P, tri_, last_, kQHeads / attn_groups), 1, -1, 0, 4, llama::kMaskBias / -64);
                wr32(P, vx(P, Opcode::VxmSub, y, 4, bias, 4, 4, 0), mxb_);
            }
        }
        place(P);
    }
}

int SmolCompiler::rd32c(Pipe& P, const Buf& b) {
    const int e = P.p.add_edge(4);
    for (int k = 0; k < 4; ++k) {
        const int g = b.slices[U(k)];
        if (std::find(P.rd.begin(), P.rd.end(), g) != P.rd.end()) throw std::runtime_error("smollm: pipeline " + P.p.name + " reads two buffers from one slice");
        P.rd.push_back(g);
        POp o = mem_read(g, b.base, P.n, 0);
        o.stride = 0;
        o.label = "read const";
        P.p.produce(P.p.add_op(o), e, k, 1);
    }
    return e;
}

void SmolCompiler::wr32r(Pipe& P, int e, const Buf& b, int m0, int n) {
    for (int k = 0; k < 4; ++k) {
        POp o;
        o.queue = q_mem_write(b.slices[U(k)]);
        o.ins.in.opcode = Opcode::MemWrite;
        o.mk = MemKind::WriteSeq;
        o.mem_g = b.slices[U(k)];
        o.addr0 = b.base;
        o.n = n;
        o.m0 = m0;
        o.kind = 'W';
        o.label = "write";
        P.p.consume(P.p.add_op(o), 0, e, k, 1);
    }
}

// On-chip argmax of the logits in lvl_[0] (vocab slab jv in word jv % 77 of side jv / 77), as the VXM
// has only add, sub, mul, max and convert on integers (no compare or select):
//  1. G = the largest logit: a lane-wise max over the slabs (a tree: level k + 1 = the max of level k's
//     West and East buffers, its first half written West and its second half East; with an odd count
//     the halves overlap by one word, which a max does not mind), then the SXM rotation tree over 320 lanes.
//  2. key = 2^30 t - 320 (jv - 77), t = max(logit - G, -1): 0 where the logit is G, -1 elsewhere. The
//     same tree; the lane's index is subtracted after it (it does not depend on jv), then the rotation
//     tree: the largest key is -(index - 24640) for the smallest index holding G, so ties go to the first.
//  3. token = 24640 - max key, int32 in every lane. Padding lanes hold -2^30 and never win: |logit| < 2^24.
void SmolCompiler::argmax_tail() {
    stage_ = "argmax";
    const int K = static_cast<int>(lvl_.size());
    auto round = [&](int k, const std::string& name) {   // level k -> level k + 1
        const int n = lvl_n_[U(k)], h = lvl_n_[U(k + 1)];
        Pipe P = pipe(name + " " + std::to_string(k), n);
        const int x = rd32(P, lvl_[U(k)][0]), y = rd32(P, lvl_[U(k)][1]);
        wr32r(P, vx(P, Opcode::VxmMax, x, 4, y, 4, 4, 0), lvl_[U(k + 1)][0], 0, h);   // the VXM drives one direction per result
        wr32r(P, vx(P, Opcode::VxmMax, x, 4, y, 4, 4, 0), lvl_[U(k + 1)][1], n - h, h);
        place(P);
    };
    // 1. the largest logit
    for (int k = 0; k + 1 < K; ++k) round(k, "argmax max");
    {
        Pipe P = pipe("argmax max tree", 1);
        const int m = vx(P, Opcode::VxmMax, rd32(P, lvl_[U(K - 1)][0]), 4, rd32(P, lvl_[U(K - 1)][1]), 4, 4, 0);
        wr32(P, max_tree(P, m), gmax_);
        place(P);
    }
    // 2. keys of level 0, folded once into level 1
    {
        const int n = lvl_n_[0], h = lvl_n_[1];
        Pipe P = pipe("argmax key", n);
        const int g = rd32c(P, gmax_);
        std::array<int, 2> key{};
        for (int s = 0; s < 2; ++s) {
            const int d = vx(P, Opcode::VxmSub, rd32(P, lvl_[0][U(s)]), 4, g, 4, 4, 0);
            const int t = vx(P, Opcode::VxmMax, d, 4, -1, 0, 4, -1);
            const int j = vx(P, Opcode::VxmMul, rd(P, jvc_[U(s)]), 1, -1, 0, 4, kLanes);
            key[U(s)] = vx(P, Opcode::VxmSub, vx(P, Opcode::VxmMul, t, 4, -1, 0, 4, 1 << 30), 4, j, 4, 4, 0);
        }
        wr32r(P, vx(P, Opcode::VxmMax, key[0], 4, key[1], 4, 4, 0), lvl_[1][0], 0, h);
        wr32r(P, vx(P, Opcode::VxmMax, key[0], 4, key[1], 4, 4, 0), lvl_[1][1], n - h, h);
        place(P);
    }
    for (int k = 1; k + 1 < K; ++k) round(k, "argmax key max");
    // 3. minus the lane index, the rotation tree, the token
    {
        Pipe P = pipe("argmax token", 1);
        const int m = vx(P, Opcode::VxmMax, rd32(P, lvl_[U(K - 1)][0]), 4, rd32(P, lvl_[U(K - 1)][1]), 4, 4, 0);
        const int lane = vx(P, Opcode::VxmAdd, vx(P, Opcode::VxmMul, rd_const(P, lq_), 1, -1, 0, 4, 64), 4, rd_const(P, lr_), 1, 4, 0);
        const int best = max_tree(P, vx(P, Opcode::VxmSub, m, 4, lane, 4, 4, 0));
        const int base = vx(P, Opcode::VxmMul, rd_const(P, one_), 1, -1, 0, 4, (kVocabP / kLanes / 2) * kLanes);
        wr32(P, vx(P, Opcode::VxmSub, base, 4, best, 4, 4, 0), tok_);
        place(P);
    }
}

int SmolCompiler::read_token(Simulator& s) const {
    int tok = -2;
    for (int i = 0; i < kLanes; ++i) {
        std::uint32_t u = 0;
        for (int k = 0; k < 4; ++k) u |= static_cast<std::uint32_t>(s.mem(tok_.slices[U(k)])[U(tok_.base)][U(i)]) << (8 * k);
        const int v = static_cast<std::int32_t>(u);
        if (tok == -2) tok = v;
        else if (v != tok) return -1;
    }
    return tok;
}

// RMSNorm of a 2-slab vector. Per lane u = -(x0^2 + x1^2) lies in [-32768, 0], so its high digit
// round(u / 256) lies in [-128, 0] and fits int8: sum u = 256 * sum hi + sum lo (lo = byte 0 of u), two
// ABCs on all-ones tiles. Each digit gets its own reads of x: a stream cannot wait.
SmolCompiler::Vec SmolCompiler::norm(const std::string& name, const Vec& x, float c, int copies) {
    const Vec out = act2(false, copies, {&x[0], &x[1]});
    Pipe P = pipe(name, n_);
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

void SmolCompiler::layer(int l, Vec& x, int reg) {
    const LayerW& L = snet_.layers[U(l)];
    LayerTiles& T = lt_[U(l)];
    region(reg);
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
    const Buf q8 = act(true, 2, 3 * n_), k8 = act(true, 2, n_);   // q8 word j n + t = Q word j of token t
    for (int j = 0; j < 3; ++j) {
        Pipe P = pipe(pre + "q" + std::to_string(j), n_);
        wr(P, requant(P, proj2(P, T.q[U(j)], n1, j % 2), L.rq, nullptr), view(q8, j * n_, n_));
        place(P);
    }
    {
        Pipe P = pipe(pre + "k", n_);
        wr(P, requant(P, proj2(P, T.k, n1, 1), L.rk, nullptr), k8);
        place(P);
    }
    {
        Pipe P = pipe(pre + "v", n_);
        wr_tile(P, requant(P, proj2(P, T.v, n1, 0), L.rv, nullptr), periodic ? T.Sp : T.S, periodic ? 0 : last_);
        place(P);
    }
    keep("q8", q8, l);
    keep("k8", k8, l);
    free_act(n1);

    // RoPE: rot(q) = ABC on the permutation tile, exact in int32, saturated to int8 by the convert
    stage_ = "rope";
    std::array<Buf, 3> mq;   // group g: words j = 0..2 = query head 3g + j masked to group g's lanes
    for (int g = 0; g < 3; ++g) {
        std::vector<const Buf*> av;
        for (int k = 0; k < g; ++k) av.push_back(&mq[U(k)]);
        if (n_ > 1) {   // prefill: the A.V pipeline reads mq and amask; rope q reads q8 while it writes mq
            av.push_back(&amask_);
            av.push_back(&q8);
        }
        mq[U(g)] = act(true, 1, 3 * n_, av);
    }
    // cos and sin of the tokens' positions: one word (decode), or rows t0_ .. of the tables, once per
    // Q word (reps = 3) or once (K)
    auto trig = [&](Pipe& P, const Buf& word, const Buf& table, int reps) {
        if (n_ == 1) return rd_const(P, word);
        if (periodic) {   // the prologue copied this pass's rows to fixed words
            const Buf& fixed = &table == &cos_tab_ ? cosp_ : sinp_;
            return reps == 1 ? rd(P, fixed) : rd_rep(P, fixed, 0, reps);
        }
        return reps == 1 ? rd(P, table, 0, t0_) : rd_rep(P, table, t0_, reps);
    };
    auto rope = [&](Pipe& P, const Buf& src, int reps) {
        const int a = rd(P, src, 0), b = rd(P, src, 1);
        const int rb = vx(P, Opcode::VxmConvert, abc(P, perm_, b), 4, -1, 0, 1, 0);
        const int ca = vx(P, Opcode::VxmMul, a, 1, trig(P, cos_, cos_tab_, reps), 1, 4, 0);
        const int sb = vx(P, Opcode::VxmMul, rb, 1, trig(P, sin_, sin_tab_, reps), 1, 4, 0);
        return vx(P, Opcode::VxmConvert, vx(P, Opcode::VxmAdd, ca, 4, sb, 4, 4, 0), 4, -1, 0, 1, 7);
    };
    {
        Pipe P = pipe(pre + "rope q", 3 * n_);
        const int qr = rope(P, q8, 3);
        for (int g = 0; g < 3; ++g)   // masked to KV group g: head 3g + j
            wr(P, vx(P, Opcode::VxmMul, qr, 1, rd_const(P, gmask_[U(g)]), 1, 1, 0), mq[U(g)]);
        place(P);
    }
    {
        Pipe P = pipe(pre + "rope k", n_);
        wr_tile(P, rope(P, k8, 1), periodic ? kp(T) : T.K[U(jl_)], periodic ? 0 : last_);
        place(P);
    }
    free_act(q8);
    free_act(k8);
    for (int g = 0; g < 3; ++g) keep("mq", mq[U(g)], l, 3 * g);
    Buf abuf;
    if (n_ > 1) {
        abuf = attention_prefill(l, mq);
        for (const Buf& b : mq) free_act(b);
    } else {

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
        wr32(P, max_tree(P, m), mx);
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
    abuf = act(true, 3, kQHeads, {&amask_});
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
    }   // decode attention
    keep("a", abuf, l);

    // merge heads j, 3 + j, 6 + j (disjoint lanes) into word j; O projection with the residual
    stage_ = "merge,o";
    const Buf o = act(false, 3, 3 * n_, {&abuf});   // word j n + t
    {
        Pipe P = pipe(pre + "merge", 3 * n_);
        int s = vx(P, Opcode::VxmAdd, rd(P, view(abuf, 0, 3 * n_)), 1, rd(P, view(abuf, 3 * n_, 3 * n_)), 1, 4, 0);
        s = vx(P, Opcode::VxmAdd, s, 4, rd(P, view(abuf, 6 * n_, 3 * n_)), 1, 4, 0);
        wr(P, vx(P, Opcode::VxmConvert, s, 4, -1, 0, 1, 0), o);
        place(P);
    }
    free_act(abuf);
    const bool many = n_ > 1;   // prefill: the residual read and the result write overlap for n_ cycles
    const Vec x1 = act2(true, 3, {}, many ? std::array<int, 2>{1 - x[0].bank, 1 - x[1].bank} : std::array<int, 2>{-1, -1});
    for (int s = 0; s < 2; ++s) {
        Pipe P = pipe(pre + "o" + std::to_string(s), n_);
        int acc = -1;
        for (int j = 0; j < 3; ++j) {
            const int y = abc(P, T.o[U(s)][U(j)], rd(P, view(o, j * n_, n_), j));
            acc = acc < 0 ? y : vx(P, Opcode::VxmAdd, acc, 4, y, 4, 4, 0);
        }
        wr(P, requant(P, acc, L.ro, &x[U(s)]), x1[U(s)]);
        place(P);
    }
    keep("o", o, l);
    keep("x1", x1, l);
    free_act(o);

    stage_ = "norm2";
    const Vec n2 = norm(pre + "norm2", x1, L.c_norm2, 2);
    keep("n2", n2, l);

    stage_ = "gate,up";
    const Buf gb = act(true, 2, 5 * n_), ub = act(true, 1, 5 * n_, {&gb});   // word i n + t
    for (int i = 0; i < 5; ++i) {
        Pipe P = pipe(pre + "gate,up " + std::to_string(i), n_);
        wr(P, requant(P, proj2(P, T.gate[U(i)], n2, 0), L.rgate, nullptr), view(gb, i * n_, n_));
        wr(P, requant(P, proj2(P, T.up[U(i)], n2, 1), L.rup, nullptr), view(ub, i * n_, n_));
        place(P);
    }
    keep("g", gb, l);
    keep("u", ub, l);
    free_act(n2);

    stage_ = "SwiGLU";
    const Buf hb = act(false, 4, 5 * n_, {&gb, &ub});
    {
        Pipe P = pipe(pre + "swiglu", 5 * n_);
        int a = fx(P, Opcode::VxmMul, i2f(P, rd(P, gb, 0), 1), -1, L.c_tanh);
        a = fx(P, Opcode::VxmAdd, fx(P, Opcode::VxmTanh, a), -1, 1.0f);
        int b = vx(P, Opcode::VxmMul, rd(P, gb, 1), 1, rd(P, ub), 1, 4, 0);
        b = fx(P, Opcode::VxmMul, i2f(P, b, 4), -1, L.c_glu);
        wr(P, f2i8(P, fx(P, Opcode::VxmMul, a, b)), hb);
        place(P);
    }
    keep("h", hb, l);
    free_act(gb);
    free_act(ub);

    // down: 5 input slabs = 4 ABCs, an int32 partial sum in MEM, then the fifth with the residual
    stage_ = "down";
    const Vec x2 = act2(true, 3, {}, many ? std::array<int, 2>{1 - x1[0].bank, 1 - x1[1].bank} : std::array<int, 2>{-1, -1});
    for (int s = 0; s < 2; ++s) {
        const Buf part2 = act(true, 4, n_, {&x1[U(s)]}, many ? x1[U(s)].bank : -1);
        {
            Pipe P = pipe(pre + "down" + std::to_string(s) + "a", n_);
            int acc = -1;
            for (int i = 0; i < 4; ++i) {
                const int y = abc(P, T.down[U(s)][U(i)], rd(P, view(hb, i * n_, n_), i));
                acc = acc < 0 ? y : vx(P, Opcode::VxmAdd, acc, 4, y, 4, 4, 0);
            }
            wr32(P, acc, part2);
            place(P);
        }
        Pipe P = pipe(pre + "down" + std::to_string(s) + "b", n_);
        const int acc = vx(P, Opcode::VxmAdd, rd32(P, part2), 4, abc(P, T.down[U(s)][4], rd(P, view(hb, 4 * n_, n_))), 4, 4, 0);
        wr(P, requant(P, acc, L.rdown, &x1[U(s)]), x2[U(s)]);
        place(P);
        free_act(part2);
    }
    keep("x2", x2, l);
    free_act(hb);
    free_act(x1);
    x = x2;
}

void SmolCompiler::setup(int cache) {
    const int nl = static_cast<int>(snet_.layers.size());
    for (int g = 0; g < kMemSlices; ++g)   // tiles and instruction text go above the activation regions
        if (Floorplan::mem_index(g) < kAct)
            for (int b = 0; b < 2; ++b) next_[U(g)][U(b)] = b * kBankWords + 1 + kConstW + 2 * reg_w_;
    // Tiles needed: 3 constant, per layer 46 weight + K and V^T per chunk + staging, 308 LM head. The 72
    // non-activation slices hold 1,836 tiles; keep a margin for the select words and the instruction text.
    const int need = 3 + nl * (46 + 2 * nT_ + 1) + kVocabP / kLanes * 2;
    act_tiles_ = need > (prefill_ ? 1760 : 1800);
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
    if (!prefill_) {   // decode: cos and sin of position C, the causal bias of the new token
        cos_ = word(cnst(false, 1), [&](int i) { return i < kKv ? snet_.cos8[U(i % kHd)] : 0; });
        sin_ = word(cnst(false, 1, {&cos_}), [&](int i) { return i < kKv ? snet_.sin8[U(i % kHd)] : 0; });
    }
    for (int g = 0; g < 3; ++g) {
        std::vector<const Buf*> av{&cos_, &sin_};
        for (int k = 0; k < g; ++k) av.push_back(&gmask_[U(k)]);
        gmask_[U(g)] = word(cnst(false, 1, av), [g](int i) { return i / kHd == g && i < kKv ? 1 : 0; });
    }
    if (!prefill_) bias_ = word(cnst(false, 1), [&](int i) { return jl_ * kLanes + i > C_ ? -64 : 0; });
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
    if (argmax) {   // argmax constants (see argmax_tail): East jvc_[0], jvc_[1], lq_, lr_ in four slices; West padw_, one_
        auto cwords = [&](Buf b, const std::function<int(int, int)>& lane) {
            for (int w = 0; w < b.n; ++w) {
                Vector v{};
                for (int i = 0; i < kLanes; ++i) v[U(i)] = b8(lane(w, i));
                sim_.mem(b.slices[0])[U(b.base + w)] = v;
            }
            return b;
        };
        constexpr int kHalf = kVocabP / kLanes / 2;   // 77 vocab slabs per half
        jvc_[0] = cwords(cnst(false, kHalf), [](int w, int) { return w - kHalf; });
        jvc_[1] = cwords(cnst(false, kHalf, {&jvc_[0]}), [](int w, int) { return w; });
        lq_ = cwords(cnst(false, 1, {&jvc_[0], &jvc_[1]}), [](int, int i) { return i / 64; });
        lr_ = cwords(cnst(false, 1, {&jvc_[0], &jvc_[1], &lq_}), [](int, int i) { return i % 64; });
        padw_ = cwords(cnst(true, 1), [](int, int i) { return (kVocabP / kLanes - 1) * kLanes + i >= kVocab ? 1 : 0; });
        one_ = cwords(cnst(true, 1, {&padw_}), [](int, int) { return 1; });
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
    if (prefill_) {   // RoPE rows per position, the causal bias rows, two int32 scratch buffers
        std::vector<const Buf*> av;
        for (const Buf& b : sel_w_) av.push_back(&b);
        for (const Buf& b : sel_e_) av.push_back(&b);
        Mat c8, s8;
        rope_tables(npos_, &c8, &s8);
        auto table = [&](Buf& dst, int n, const std::function<int(int, int)>& lane) {
            dst = pool_buf(true, 1, n, av);
            av.push_back(&dst);
            for (int r = 0; r < n; ++r) {
                Vector v{};
                for (int i = 0; i < kLanes; ++i) v[U(i)] = b8(lane(r, i));
                sim_.mem(dst.slices[0])[U(dst.base + r)] = v;
            }
        };
        table(cos_tab_, npos_, [&](int t, int i) { return i < kKv ? c8[U(t * kHd + i % kHd)] : 0; });
        table(sin_tab_, npos_, [&](int t, int i) { return i < kKv ? s8[U(t * kHd + i % kHd)] : 0; });
        table(tri_, kLanes, [](int r, int i) { return i > r ? -64 : 0; });   // row r: keys after token r
        for (Buf& b : scratch_) {
            b = pool_buf(false, 4, kQHeads / attn_groups * n_max_, av);
            av.push_back(&b);
        }
        for (auto& tb : tree_)   // West: the East tile slices hold the Select words, scratch, mxb and r2
            for (Buf& b : tb) {
                b = pool_buf(true, 4, kQHeads / attn_groups * n_max_, av);
                av.push_back(&b);
            }
        if (periodic) {   // the prologue's fixed copies, and the chunk mask table (row r: keys r .. 319 not written yet)
            for (Buf* b : {&cosp_, &sinp_}) {
                *b = pool_buf(true, 1, n_max_, av);
                av.push_back(b);
            }
            cmp_ = pool_buf(true, 1, 1, av);
            av.push_back(&cmp_);
            table(cm_tab_, kLanes, [](int r, int i) { return i >= r ? -64 : 0; });
        }
        for (Buf* b : {&mxb_, &mxp_, &r2_}) {
            if (b == &mxp_ && !periodic) continue;   // the pass tile's masked max: periodic only
            *b = pool_buf(false, 4, kQHeads / attn_groups * n_max_, av);
            av.push_back(b);
        }
        // a round's four Select words in four slices of their own (none of the tree buffers')
        sel_p_.reserve(4 * kRotP.size());
        for (int w : kRotP) {
            std::vector<const Buf*> a2 = av;
            for (int k = 1; k <= 4; ++k) {
                const int sh = k * w % kLanes;
                Buf b = pool_word(k <= 2, a2);
                Vector v;
                for (int i = 0; i < kLanes; ++i) v[U(i)] = i + sh < kLanes ? 2 : 1;
                sim_.mem(b.slices[0])[U(b.base)] = v;
                sel_p_.push_back(b);
                a2.push_back(&sel_p_.back());
            }
        }
    }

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
                if (f < cache) for (int c = 0; c < kKv; ++c) v[U(c)] = b8(W.kc[U(f) * kKv + U(c)]);
            }));
            T.Vt.push_back(tile(j % 2 == 0, true, [&](int r, Vector& v) {
                for (int c = 0; c < kLanes; ++c) {
                    const int f = j * kLanes + c;
                    if (f < cache) v[U(c)] = b8(W.vc[U(f) * kKv + U(r)]);
                }
            }, kVtWords));
        }
        T.S = tile(false, true, [&](int r, Vector& v) {
            const int f = jl_ * kLanes + r;
            if (f < cache) for (int c = 0; c < kKv; ++c) v[U(c)] = b8(W.vc[U(f) * kKv + U(c)]);
        });
        if (prefill_ && periodic) {   // the pass's own K and V rows (short tiles), and V^T of them
            int words = 1;
            while (16 * words < n_max_ || kSuperlanes % words) ++words;
            auto zero = [](int, Vector&) {};
            for (int sd = 0; sd < 2; ++sd) T.Kp[U(sd)] = tile(sd == 0, true, zero, words);
            T.Sp = tile(true, true, zero, words);    // West: the S copy writes East
            // V^T of the pass rows lives only inside one layer's attention: one pair serves all layers
            // (memory: 2 tiles instead of 2 per layer, 6 MB at 30 layers; the scheduler orders the reuse)
            if (l > 0) {
                for (int sd = 0; sd < 2; ++sd) T.Vp[U(sd)] = lt_[0].Vp[U(sd)];
            } else {
                for (int sd = 0; sd < 2; ++sd) T.Vp[U(sd)] = tile(sd == 0, true, zero, kVtWords);
            }
        }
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

}

void SmolCompiler::compile(int token) {
    const int nl = static_cast<int>(snet_.layers.size());
    C_ = snet_.ctx;
    nT_ = C_ / kLanes + 1;
    jl_ = C_ / kLanes;
    last_ = C_ % kLanes;
    n_ = 1;          // one token per pipeline
    t0_ = C_;
    pass_ = 0;
    if (token < 0 || token >= kVocab) throw std::runtime_error("smollm: token out of range");
    setup(C_);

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
    for (int l = 0; l < nl; ++l) layer(l, x, l % 2);
    region(nl % 2);
    finish(x);
}

void SmolCompiler::finish(const Vec& x) {
    const int nl = static_cast<int>(snet_.layers.size());
    layer_now_ = nl;
    stage_ = "final norm";
    const Vec nf = norm("final norm", x, snet_.c_norm_f, 2);
    keep("nf", nf, nl);
    stage_ = "LM head";
    if (argmax) {   // the logits go straight into the argmax's level-0 buffers
        constexpr int kHalf = kVocabP / kLanes / 2;
        lvl_n_ = {kHalf};
        while (lvl_n_.back() > 1) lvl_n_.push_back((lvl_n_.back() + 1) / 2);   // 77 39 20 10 5 3 2 1
        lvl_.assign(lvl_n_.size(), {});
        for (std::size_t k = 0; k < lvl_n_.size(); ++k) {   // level k in bank k % 2: a round reads one bank, writes the other
            lvl_[k][0] = act(true, 4, lvl_n_[k], {&one_}, static_cast<int>(k % 2));
            lvl_[k][1] = act(false, 4, lvl_n_[k], {&jvc_[0], &jvc_[1], &lq_, &lr_}, static_cast<int>(k % 2));
        }
        gmax_ = act(true, 4, 1, {&lvl_[0][0]}, 0);   // read by "argmax key" with level 0 (bank 0) while it writes level 1 (bank 1)
        lg_last_ = act(true, 4, 1);
        tok_ = act(true, 4, 1);
        for (int jv = 0; jv < kVocabP / kLanes; ++jv) {
            Pipe P = pipe("head " + std::to_string(jv), 1);
            const int a = abc(P, head_[U(jv)][0], rd(P, nf[0], jv % 2));
            const int b = abc(P, head_[U(jv)][1], rd(P, nf[1], jv % 2));
            const Buf dst = view(lvl_[0][jv / kHalf], jv % kHalf, 1);
            if (jv + 1 < kVocabP / kLanes) {
                wr32(P, vx(P, Opcode::VxmAdd, a, 4, b, 4, 4, 0), dst);
                logit_buf_.push_back(dst);
            } else {   // the last slab: the logits as they are (for the check), and with the padding lanes at -2^30
                wr32(P, vx(P, Opcode::VxmAdd, a, 4, b, 4, 4, 0), lg_last_);
                const int pad = vx(P, Opcode::VxmMul, rd_const(P, padw_), 1, -1, 0, 4, -(1 << 30));
                wr32(P, vx(P, Opcode::VxmAdd, vx(P, Opcode::VxmAdd, a, 4, b, 4, 4, 0), 4, pad, 4, 4, 0), dst);
                logit_buf_.push_back(lg_last_);
            }
            place(P);
        }
    }
    for (int jv = 0; jv < (argmax ? 0 : kVocabP / kLanes); ++jv) {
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
    if (argmax) {
        argmax_tail();
        for (const llama::StageStat& st : stages)
            if (st.name == "argmax") token_end = std::max(token_end, st.last);
    }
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
// Prefill
// ---------------------------------------------------------------------------------------------
// Attention of the pass's n_ tokens against keys 0 .. t0_ + n_ - 1: tiles j = 0 .. jl_ (the current
// chunk last). Pipelines carry nv = 9 n_ vectors, vector h n_ + m = head h of token t0_ + m. Scores are
// recomputed in each of three sweeps instead of being stored (9 n_ int32 words per tile):
//   1  scores, lane-wise max across tiles (int32 scratch), the rotation tree on the last tile -> mx
//   2  e = exp((s - mx) c_score) in 15-bit fixed point, its two int8 digits summed on the ones tiles
//      in the same pipeline, accumulated across tiles; the last tile turns the sum into r^2 (fp32)
//   3  p = sat8(round(f(e) r^2 128)), ABC on the V^T tile, accumulated across tiles; the last tile
//      requantizes and masks head h to its group's lanes.
// Key f > t of the current chunk gets kMaskBias from row t % 320 of the triangle table, so its e is 0;
// V^T columns of tokens not written yet (stale staging rows) are multiplied by that 0.
Buf SmolCompiler::attention_prefill(int l, const std::array<Buf, 3>& mq) {
    const LayerW& L = snet_.layers[U(l)];
    LayerTiles& T = lt_[U(l)];
    const std::string pre = std::to_string(l) + ".";
    const int ng = attn_groups, hp = kQHeads / ng;   // passes over the heads, heads per pass
    const int nv = hp * n_;

    stage_ = "V^T";
    {
        Pipe P = pipe(pre + "V^T", kKv);
        wr_tile(P, vx(P, Opcode::VxmConvert, abc(P, T.S, rd(P, unit_)), 4, -1, 0, 1, 0), T.Vt[U(jl_)], 0);
        place(P);
    }
    if (periodic) {   // V^T of this pass's own rows
        Pipe P = pipe(pre + "V^T pass", kKv);
        wr_tile(P, vx(P, Opcode::VxmConvert, abc(P, T.Sp, rd(P, unit_)), 4, -1, 0, 1, 0), vp(T), 0);
        place(P);
    }
    // tiles j = 0 .. jt: the chunks' K and V^T, and (periodic) this pass's own as the last one
    const int jt = periodic ? jl_ + 1 : jl_;
    auto ktile = [&](int j) -> const Tile& { return j <= jl_ ? T.K[U(j)] : kp(T); };
    auto vtile = [&](int j) -> const Tile& { return j <= jl_ ? T.Vt[U(j)] : vp(T); };
    const Buf abuf = act(true, 3, kQHeads * n_, {&amask_, &mq[0], &mq[1], &mq[2]});
    // ng passes of hp heads (hp n vectors) each. With one KV group (3 heads) per pass the score, max and sum
    // buffers hold 3n words, not 9n, but the groups share them and run one after another (about a third
    // more attention time at 400 tokens): used only when the 9-head buffers do not fit. Pass g's output is
    // words g hp n .. (g + 1) hp n - 1 of abuf (head-major, as with all 9 at once).
    for (int g = 0; g < ng; ++g) {
        const std::string pg = ng == 1 ? pre : pre + "g" + std::to_string(g) + ".";
        auto score = [&](Pipe& P, int j, int pref) {   // the masked score (sweep 1); sweeps 2, 3 take the raw one
            int s = abc(P, ktile(j), rd_heads(P, mq, pref, ng == 1 ? -1 : g));
            if (j >= jl_ && pref == 0) {
                int bias;
                if (!periodic) bias = vx(P, Opcode::VxmMul, rd_rep(P, tri_, last_, hp), 1, -1, 0, 4, llama::kMaskBias / -64);
                else if (j == jl_) bias = vx(P, Opcode::VxmMul, rd_const(P, cmp_), 1, -1, 0, 4, llama::kMaskBias / -64);
                else bias = vx(P, Opcode::VxmMul, rd_rep(P, tri_, 0, hp), 1, -1, 0, 4, llama::kMaskBias / -64);
                s = vx(P, Opcode::VxmAdd, s, 4, bias, 4, 4, 0);
            }
            return s;
        };
        const Buf mx = act(false, 4, nv);
        auto expo = [&](Pipe& P, int s, int j) {   // int32 e
            const int diff = vx(P, Opcode::VxmSub, s, 4, rd32(P, j == jl_ ? mxb_ : j > jl_ ? mxp_ : mx), 4, 4, 0);
            int y = fx(P, Opcode::VxmMul, i2f(P, diff, 4), -1, L.c_score);
            y = fx(P, Opcode::VxmExp, y);
            y = fx(P, Opcode::VxmMul, y, -1, kExpScale);
            return vx(P, Opcode::VxmConvert, y, 4, -1, 0, 4, 0, DataType::Fp32, DataType::Int32);
        };
        auto prev = [&](int j) { return scratch_[U((j + 1) % 2)]; };   // tile j reads what tile j - 1 wrote
        auto next = [&](int j) { return scratch_[U(j % 2)]; };

        stage_ = "scores+max";
        for (int j = 0; j <= jt; ++j) {
            Pipe P = pipe(pg + "scores " + std::to_string(j), nv);
            const int m0 = j > 0 ? rd32(P, prev(j)) : -1;
            const int s = score(P, j, 0);
            const int m = m0 < 0 ? s : vx(P, Opcode::VxmMax, m0, 4, s, 4, 4, 0);
            if (j < jt) {
                wr32(P, m, next(j));
            } else {
                for (const Buf& o : tree_[0]) wr32(P, m, o);
            }
            place(P);
        }
        max_rounds(pg, mx);
        keep("mx", mx, l, hp * g);

        // e = 256 hi + lo: hi = round(e / 256) (<= 127), lo = byte 0 of e. hi takes 1 VXM cycle before its
        // ABC and 2 after (x 256), lo 3 before (byte 0, then a max that changes nothing), so both sums meet.
        stage_ = "softmax";
        const Buf& r2 = r2_;
        for (int j = 0; j <= jt; ++j) {
            Pipe P = pipe(pg + "sum " + std::to_string(j), nv);
            const int e = expo(P, score(P, j, 1), j);
            const int hi = vx(P, Opcode::VxmConvert, e, 4, -1, 0, 1, 8);
            const int lo = vx(P, Opcode::VxmMax, vx(P, Opcode::VxmMul, e, 4, -1, 0, 1, 1), 1, -1, 0, 1, -128);
            const int sh = vx(P, Opcode::VxmMul, abc(P, ones_w_, hi), 4, -1, 0, 4, 256);
            int s = vx(P, Opcode::VxmAdd, sh, 4, abc(P, ones_e_, lo), 4, 4, 0);
            if (j > 0) s = vx(P, Opcode::VxmAdd, s, 4, rd32(P, prev(j)), 4, 4, 0);
            wr32(P, s, next(j));
            place(P);
        }
        {   // r^2 = rsqrt(max(sum, 1))^2 in fp32 (its own pipeline: the sum pipeline has no streams left)
            Pipe P = pipe(pg + "r2", nv);
            int s = vx(P, Opcode::VxmMax, rd32(P, next(jt)), 4, -1, 0, 4, 1);
            s = fx(P, Opcode::VxmRsqrt, i2f(P, s, 4));
            wr32(P, fx(P, Opcode::VxmMul, s, s), r2);
            place(P);
        }

        stage_ = "A.V";
        Buf ab = abuf, am = amask_;   // this pass's part of the output, and its heads' lane masks
        ab.base += nv * g;
        ab.n = nv;
        am.base += hp * g;
        for (int j = 0; j <= jt; ++j) {
            Pipe P = pipe(pg + "A.V " + std::to_string(j), nv);
            const int a0 = j > 0 ? rd32(P, prev(j)) : -1;
            int y = fx(P, Opcode::VxmMul, i2f(P, expo(P, score(P, j, 2), j), 4), rd32(P, r2));
            y = fx(P, Opcode::VxmMul, y, -1, 128.0f);
            y = abc(P, vtile(j), f2i8(P, y));
            const int acc = a0 < 0 ? y : vx(P, Opcode::VxmAdd, a0, 4, y, 4, 4, 0);
            if (j < jt || jt > 0) {   // with a partial sum to add, the requant does not fit in the streams left
                wr32(P, acc, next(j));
            } else {
                wr(P, vx(P, Opcode::VxmMul, requant(P, acc, L.rat, nullptr), 1, rd_words(P, am, hp), 1, 1, 0), ab);
            }
            place(P);
        }
        if (jt > 0) {
            Pipe P = pipe(pg + "A.V out", nv);
            wr(P, vx(P, Opcode::VxmMul, requant(P, rd32(P, next(jt)), L.rat, nullptr), 1, rd_words(P, am, hp), 1, 1, 0), ab);
            place(P);
        }
        free_act(mx);
    }
    return abuf;
}

// Rows 0 .. n_ - 1 of src to rows row0 .. of dst: one read per row into one edge, one write per row. src and
// dst are on opposite sides, so every write is on one side of every read (hops that line up).
void SmolCompiler::copy_rows(const std::string& name, const Tile& src, const Tile& dst, int row0) {
    Pipe P = pipe(name, n_);
    const int e = P.p.add_edge(1);
    for (int m = 0; m < n_; ++m) P.p.produce(P.p.add_op(mem_read(src.slices[U(m % 16)], src.at(m % 16) + m / 16, 1, m)), e, 0, 1);
    wr_tile(P, e, dst, row0);
    place(P);
}

// V^T of chunk jl_ in every layer, from its V rows in S (periodic prefill)
void SmolCompiler::vt_rebuild(int nl) {
    stage_ = "V^T";
    for (int l = 0; l < nl; ++l) {
        LayerTiles& T = lt_[U(l)];
        Pipe P = pipe(std::to_string(l) + ".V^T", kKv);
        wr_tile(P, vx(P, Opcode::VxmConvert, abc(P, T.S, rd(P, unit_)), 4, -1, 0, 1, 0), T.Vt[U(jl_)], 0);
        place(P);
    }
}

void SmolCompiler::compile_prefill(const std::vector<int>& tokens, int tc, int reg_w) {
    const int nl = static_cast<int>(snet_.layers.size());
    const int N = static_cast<int>(tokens.size());
    if (N < 1) throw std::runtime_error("smollm: empty prompt");
    if (tc < 1 || kLanes % tc) throw std::runtime_error("smollm: the chunk must divide 320");
    for (int t : tokens)
        if (t < 0 || t >= kVocab) throw std::runtime_error("smollm: token out of range");
    prefill_ = true;
    npos_ = N;
    n_max_ = std::min(tc, N);
    C_ = 0;
    nT_ = (N - 1) / kLanes + 1;
    jl_ = last_ = 0;
    n_ = n_max_;
    // activation region: measured peak 19 tc words per bank when every buffer lives to the end of its layer
    // (--no-reuse), 9 tc when buffers are freed after their last reader (the attention output, 9 heads,
    // is the largest); LPU_TILEDBG, tc = 8 .. 80. Plus a margin.
    reg_w_ = reg_w > 0 ? reg_w : (reuse_ ? 9 : 19) * n_max_ + 32;
    if (1 + kConstW + 2 * reg_w_ > kBankWords)
        throw std::runtime_error("smollm: two activation regions of " + std::to_string(reg_w_) + " words do not fit in a bank (try a smaller chunk)");
    setup(0);

    const int passes = (N + tc - 1) / tc;
    Vec x;
    for (int p = 0; p < passes; ++p) {
        t0_ = p * tc;
        n_ = std::min(tc, N - t0_);
        pass_ = p;
        jl_ = t0_ / kLanes;
        last_ = t0_ % kLanes;
        if (periodic) {   // the same schedule every pass: no overlap with the previous one, the same state
            sch_.floor = sch_.makespan();
            for (PlaneState& ps : planes_) ps.tile = -1;
            flip_ = 0;
            std::fill(use_.begin(), use_.end(), 0);
        }
        // embedding rows from the LM head tiles: one read per token into one edge
        region(periodic ? 1 : (p * nl + 1) % 2);
        layer_now_ = -1;
        stage_ = "embed";
        // The reads of one edge come from many slices of the tile's side, so the edge is written on the
        // other side (all its consumers on one side of all its producers, at hops that line up): slab 1's
        // tiles are East, x is West; slab 0's tiles are West, so slab 0 goes through one East word first.
        x = act2(true, 3);
        const Buf tmp = act(false, 1, n_);
        for (int s = 0; s < 2; ++s) {
            Pipe P = pipe("embed " + std::to_string(s), n_);
            const int e = P.p.add_edge(1);
            for (int m = 0; m < n_; ++m) {
                const int tok = tokens[U(t0_ + m)], r = tok % kLanes;
                const Tile& t = head_[U(tok / kLanes)][U(s)];
                P.p.produce(P.p.add_op(mem_read(t.slices[U(r % 16)], t.at(r % 16) + r / 16, 1, m)), e, 0, 1);
            }
            wr(P, e, s == 0 ? tmp : x[U(s)]);
            place(P);
        }
        {
            Pipe P = pipe("embed copy", n_);
            wr(P, rd(P, tmp), x[0]);
            place(P);
        }
        keep("x0", x, -1);
        if (periodic) {   // the rest of the prologue: this pass's RoPE rows and chunk mask to fixed words
            stage_ = "prologue";
            for (const auto& [src, dst] : {std::pair<const Buf*, const Buf*>{&cos_tab_, &cosp_}, {&sin_tab_, &sinp_}}) {
                Pipe P = pipe("rope rows", n_);
                wr(P, rd(P, *src, 0, t0_), *dst);
                place(P);
            }
            Pipe P = pipe("chunk mask", 1);
            wr(P, rd(P, cm_tab_, 0, last_), cmp_);
            place(P);
        }
        // a gap between the per-pass code and the shared body, for the refills of either (Ifetch zones)
        constexpr std::int64_t kGap = 100;
        if (periodic) {   // the body (the 30 layers) starts at a fixed cycle after the token-specific prologue
            sch_.floor = sch_.makespan() + kGap;
            for (PlaneState& ps : planes_) ps.tile = -1;
            pass_base.push_back(sch_.floor);
        }
        for (int l = 0; l < nl; ++l) layer(l, x, periodic ? l % 2 : (p * nl + l) % 2);
        if (periodic) {   // epilogue: this pass's K and V rows into the cache (the next body rebuilds V^T)
            pass_end.push_back(sch_.makespan());
            sch_.floor = pass_end.back() + kGap;   // not backfilled into the body
            // pass 0 starts from a cold machine and the last pass may be short: their bodies are their own
            pass_tid.push_back(p > 0 && n_ == tc ? jl_ : -1);
            stage_ = "epilogue";
            for (int l = 0; l < nl; ++l) {
                LayerTiles& T = lt_[U(l)];
                copy_rows(std::to_string(l) + ".K rows", kp(T), T.K[U(jl_)], last_);
                copy_rows(std::to_string(l) + ".V rows", T.Sp, T.S, last_);
            }
            // the chunk is full: its V^T now, since the next body rebuilds the next chunk's
            if (last_ + n_ == kLanes && p + 1 < passes) vt_rebuild(nl);
        }
    }
    if (periodic) vt_rebuild(nl);   // V^T of the last chunk, so the cache is complete for decode
    // the last token: final norm and LM head, as in decode
    region(periodic ? nl % 2 : (passes * nl) % 2);
    if (periodic) sch_.floor = sch_.makespan();
    const Vec xl = {view(x[0], n_ - 1, 1), view(x[1], n_ - 1, 1)};
    t0_ = N - 1;
    n_ = 1;
    finish(xl);
    sch_.floor = 0;   // the Ifetch planner places refills anywhere
}

std::string SmolCompiler::compare_prefill(const PrefillGolden& G, Simulator& s, int* checked) const {
    std::string bad;
    *checked = 0;
    const int nl = static_cast<int>(snet_.layers.size()), N = npos_;
    int last_pass = 0;
    for (const Kept& k : kept_) last_pass = std::max(last_pass, k.pass);
    auto i8 = [&](int g, int a, int i) { return static_cast<int>(static_cast<std::int8_t>(s.mem(g)[U(a)][U(i)])); };
    auto report = [&](const std::string& name, std::size_t diff) {
        ++*checked;
        if (diff) bad += name + " (" + std::to_string(diff) + ") ";
    };
    for (const Kept& k : kept_) {
        // with reuse, only the last pass's last layer (and the final norm) still hold their data
        if (reuse_ && !(k.name == "nf" || (k.pass == last_pass && k.layer == nl - 1))) continue;
        if (k.stale) continue;   // freed after its last use, its words reused
        const PrefillLayer* T = k.layer >= 0 && k.layer < nl ? &G.layers[U(k.layer)] : nullptr;
        if (T && T->n1.empty()) continue;   // trace not kept for this layer
        const int t0 = k.t0, n = k.n, off = k.off;
        std::function<int(int, int)> want;   // (word, lane)
        const std::string& nm = k.name;
        auto row640 = [&](const Mat& M) { return [&M, t0, off](int w, int i) { return M[U((t0 + w) * kDp + off * kLanes + i)]; }; };
        if (nm == "x0") want = row640(G.x0);
        else if (nm == "nf") want = [&](int, int i) { return G.nf[U(off * kLanes + i)]; };
        else if (nm == "n1") want = row640(T->n1);
        else if (nm == "x1") want = row640(T->x1);
        else if (nm == "n2") want = row640(T->n2);
        else if (nm == "x2") want = row640(T->x2);
        else if (nm == "g" || nm == "u" || nm == "h") {
            const Mat& M = nm == "g" ? T->g : nm == "u" ? T->u : T->h;
            want = [&M, t0, n](int w, int i) { return M[U((t0 + w % n) * kFfp + (w / n) * kLanes + i)]; };
        } else if (nm == "q8") {
            want = [=](int w, int i) { return i < kKv ? T->q8[U((t0 + w % n) * kDm + (kGroup * (i / kHd) + w / n) * kHd + i % kHd)] : 0; };
        } else if (nm == "k8") {
            want = [=](int w, int i) { return i < kKv ? T->k8[U((t0 + w) * kKv + i)] : 0; };
        } else if (nm == "mq") {   // off = 3 g
            want = [=](int w, int i) {
                const int h = off + w / n;
                return i < kKv && i / kHd == h / kGroup ? T->q[U((t0 + w % n) * kDm + h * kHd + i % kHd)] : 0;
            };
        } else if (nm == "a") {
            want = [=](int w, int i) {
                const int h = w / n;
                return i < kKv && i / kHd == h / kGroup ? T->at[U((t0 + w % n) * kDm + h * kHd + i % kHd)] : 0;
            };
        } else if (nm == "o") {
            want = [=](int w, int i) { return i < kKv ? T->at[U((t0 + w % n) * kDm + (kGroup * (i / kHd) + w / n) * kHd + i % kHd)] : 0; };
        } else if (nm == "mx") {   // int32, byte plane b in slice b
            std::size_t diff = 0;
            for (int w = 0; w < k.b.n; ++w)
                for (int i = 0; i < kLanes; ++i) {
                    std::uint32_t u = 0;
                    for (int b = 0; b < 4; ++b) u |= static_cast<std::uint32_t>(s.mem(k.b.slices[U(b)])[U(k.b.base + w)][U(i)]) << (8 * b);
                    diff += static_cast<std::int32_t>(u) != T->smax[U((t0 + w % n) * kQHeads + k.off + w / n)];
                }
            report(std::to_string(k.layer) + ".mx", diff);
            continue;
        } else continue;
        std::size_t diff = 0;
        for (int g : k.b.slices)
            for (int w = 0; w < k.b.n; ++w)
                for (int i = 0; i < kLanes; ++i) diff += i8(g, k.b.base + w, i) != want(w, i);
        report((k.layer >= 0 && k.layer < nl ? std::to_string(k.layer) + "." : "") + nm + (off ? "@" + std::to_string(off) : "") + " t" +
                   std::to_string(t0),
               diff);
    }
    // the KV cache the program wrote: K rows (zero past the prompt), V^T rows of the prompt's columns
    for (int l = 0; l < nl; ++l) {
        const PrefillLayer& T = G.layers[U(l)];
        const LayerTiles& L = lt_[U(l)];
        auto row = [&](const Tile& t, int f, int i) { return i8(t.slices[U(f % 16)], t.at(f % 16) + f / 16, i); };
        std::size_t dk = 0, dv = 0;
        for (int j = 0; j < nT_; ++j)
            for (int r = 0; r < kLanes; ++r) {
                const int f = j * kLanes + r;
                for (int i = 0; i < kLanes; ++i) {
                    dk += row(L.K[U(j)], r, i) != (f < N && i < kKv ? T.k[U(f * kKv + i)] : 0);
                    if (f < N && i < kKv) dv += row(L.Vt[U(j)], i, r) != T.v[U(f * kKv + i)];   // rows past 192: not stored (short tile)
                }
            }
        report(std::to_string(l) + ".K", dk);
        report(std::to_string(l) + ".Vt", dv);
    }
    return bad;
}

std::size_t SmolCompiler::wrong_logits(const std::vector<std::int32_t>& want, Simulator& s) const {
    std::size_t wrong = 0;
    for (std::size_t jv = 0; jv < logit_buf_.size(); ++jv) {
        const Buf& b = logit_buf_[jv];
        for (int i = 0; i < kLanes; ++i) {
            std::uint32_t u = 0;
            for (int k = 0; k < 4; ++k) u |= static_cast<std::uint32_t>(s.mem(b.slices[U(k)])[U(b.base)][U(i)]) << (8 * k);
            wrong += static_cast<std::int32_t>(u) != want[jv * kLanes + U(i)];
        }
    }
    return wrong;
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
        for (int r = 0; r < kKv; ++r)   // rows past 192: not stored (short tile)
            for (int c = 0; c < kLanes; ++c) {
                const int f = jl_ * kLanes + c;
                const int want = f < C_ ? W.vc[U(f) * kKv + U(r)] : f == C_ ? T.v8[U(r)] : 0;
                dv += row(L.Vt[U(jl_)], r, c) != want;
            }
        report(std::to_string(l) + ".k", dk);
        report(std::to_string(l) + ".v", ds);
        report(std::to_string(l) + ".vt", dv);
    }
    return bad;
}

std::size_t SmolCompiler::wrong_logits(const Golden& G, Simulator& s) const { return wrong_logits(G.logits, s); }

}  // namespace smol
}  // namespace lpu
