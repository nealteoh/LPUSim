// llama.cpp - see llama.h.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace lpu {
namespace llama {

using namespace lpu::sim;
using namespace lpu::sched;

namespace {
std::size_t U(int i) { return static_cast<std::size_t>(i); }
std::int32_t fbits(float f) { std::int32_t i; std::memcpy(&i, &f, 4); return i; }

POp mem_op(bool write, int g, int addr, int n, int m0) {
    POp o;
    o.queue = write ? q_mem_write(g) : q_mem_read(g);
    o.ins.in.opcode = write ? Opcode::MemWrite : Opcode::MemRead;
    o.mk = write ? MemKind::WriteSeq : MemKind::ReadSeq;
    o.mem_g = g;
    o.addr0 = addr;
    o.n = n;
    o.m0 = m0;
    o.kind = write ? 'W' : 'R';
    o.label = write ? "write" : "read";
    return o;
}
// MEM slice index ranges per hemisphere (0 = next to the VXM)
constexpr int kDynLo = 0, kDynHi = 11;        // activations
constexpr int kRtLo = 12;                     // 12..27: run-time tiles and small constants
constexpr int kWeightLo = 28;                 // 28..43: static weight tiles
// Softmax max tree: round j rotates the scores by w = kRot[j] lanes on the West SXM and by 2w and
// 3w on the East one, so the window of keys a lane has seen grows 1 -> 4 -> 16 -> 64 = kT.
constexpr std::array<int, 3> kRot = {1, 4, 16};
static_assert(kT == 64 && kHeadDim == kT, "the rotation amounts cover a 64-lane head");
}  // namespace

LlamaCompiler::LlamaCompiler(const Net& net, Simulator& loader, Scheduler& sch, const Floorplan& fp)
    : net_(net), sim_(loader), sch_(sch), fp_(fp), use_(kMemSlices, 0) {
    for (auto& s : next_) s = {1, kBankWords + 1};   // word 0 of each bank stays zero (Gather zero word)
}

// ---------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------
// LPU_MEMMAP=1 logs every MEM allocation to stderr: "memmap,<stage>,<kind>,<side>,<words>" (words summed over
// replicas and slices), so a run's footprint can be split by tensor (scripts/smollm_memmap.py).
static void memmap_log(const std::string& stage, const char* kind, bool west, std::uint64_t words) {
    static const bool on = std::getenv("LPU_MEMMAP") != nullptr;
    if (on) std::fprintf(stderr, "memmap,%s,%s,%s,%llu\n", stage.empty() ? "setup" : stage.c_str(), kind,
                         west ? "W" : "E", static_cast<unsigned long long>(words));
}

Buf LlamaCompiler::alloc(Kind k, bool west, int copies, int n, const std::vector<const Buf*>& avoid) {
    const int lo = k == Dyn ? kDynLo : kRtLo, hi = k == Dyn ? kDynHi : kRtLo + 15;
    std::vector<int> cand;
    for (int i = lo; i <= hi; ++i) {
        const int g = Floorplan::mem_global(west, i);
        bool skip = false;
        for (const Buf* b : avoid) skip = skip || std::find(b->slices.begin(), b->slices.end(), g) != b->slices.end();
        if (!skip) cand.push_back(g);
    }
    if (static_cast<int>(cand.size()) < copies) throw std::runtime_error("llama: not enough MEM slices for a buffer");
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_[U(a)] < use_[U(b)]; });
    Buf b;
    b.slices.assign(cand.begin(), cand.begin() + copies);
    b.bank = flip_++ % 2;
    b.n = n;
    for (int g : b.slices) { b.base = std::max(b.base, next_[U(g)][U(b.bank)]); use_[U(g)]++; }
    if (b.base + n > (b.bank + 1) * kBankWords) throw std::runtime_error("llama: MEM bank full");
    for (int g : b.slices) next_[U(g)][U(b.bank)] = b.base + n;
    (k == Dyn ? runtime_words : aux_words) += static_cast<std::uint64_t>(n) * b.slices.size();
    memmap_log(stage_, k == Dyn ? "activation" : "constant", west, static_cast<std::uint64_t>(n) * b.slices.size());
    return b;
}

Tile LlamaCompiler::alloc_tile(bool runtime, bool west, int words) {
    Tile t;
    t.west = west;
    t.words = words;
    t.id = next_tile_++;
    t.bank = flip_++ % 2;
    const int lo = runtime ? kRtLo : kWeightLo;
    for (int i = 0; i < 16; ++i) t.slices.push_back(Floorplan::mem_global(west, lo + i));
    for (int g : t.slices) t.base = std::max(t.base, next_[U(g)][U(t.bank)]);
    if (t.base + words > (t.bank + 1) * kBankWords) throw std::runtime_error("llama: MEM bank full (tile)");
    for (int g : t.slices) next_[U(g)][U(t.bank)] = t.base + words;
    (runtime ? runtime_words : weight_words) += static_cast<std::uint64_t>(16 * words);
    memmap_log(stage_, runtime ? "runtime_tile" : "weight_tile", west, static_cast<std::uint64_t>(16 * words));
    return t;
}

Buf LlamaCompiler::load_buf(const Mat& m, bool west, int copies) {
    const int n = static_cast<int>(m.size()) / kLanes;
    Buf b = alloc(Aux, west, copies, n);
    for (int r = 0; r < n; ++r) {
        Vector v;
        for (int i = 0; i < kLanes; ++i) v[U(i)] = static_cast<std::uint8_t>(m[U(r * kLanes + i)]);
        for (int g : b.slices) sim_.mem(g)[U(b.base + r)] = v;
    }
    return b;
}

Tile LlamaCompiler::load_tile(const Mat& w, int row0, int rows, int col0, int cols, int stride, bool west) {
    Tile t = alloc_tile(false, west);
    for (int f = 0; f < kLanes; ++f) {
        Vector v{};
        if (f < rows)
            for (int i = 0; i < cols; ++i) v[U(i)] = static_cast<std::uint8_t>(w[U((row0 + f) * stride + col0 + i)]);
        sim_.mem(t.slices[U(f % 16)])[U(t.base + f / 16)] = v;
    }
    return t;
}

bool LlamaCompiler::alloc_text(int g, int words, int* bank, int* base, bool commit, int only_bank) {
    for (int b : {1, 0}) {
        if (only_bank >= 0 && b != only_bank) continue;
        int& nx = next_[U(g)][U(b)];
        if (nx + words > (b + 1) * kBankWords) continue;
        *bank = b;
        *base = nx;
        if (commit) { nx += words; text_words += static_cast<std::uint64_t>(words); }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Pipeline building
// ---------------------------------------------------------------------------------------------
LlamaCompiler::Pipe LlamaCompiler::pipe(const std::string& name, int n) {
    Pipe P;
    P.p.name = name;
    P.n = n;
    return P;
}

int LlamaCompiler::rd(Pipe& P, const Buf& b, int pref, int off) {
    int g = -1;
    for (std::size_t k = 0; k < b.slices.size() && g < 0; ++k) {
        const int c = b.slices[(static_cast<std::size_t>(pref) + k) % b.slices.size()];
        if (std::find(P.rd.begin(), P.rd.end(), c) == P.rd.end()) g = c;
    }
    if (g < 0) throw std::runtime_error("llama: pipeline " + P.p.name + " needs another replica");
    P.rd.push_back(g);
    const int id = P.p.add_op(mem_op(false, g, b.base + off, P.n, 0));
    const int e = P.p.add_edge(1);
    P.p.produce(id, e, 0, 1);
    return e;
}

// The same word for every vector of the pipeline (address stride 0).
int LlamaCompiler::rd_const(Pipe& P, const Buf& b) {
    const int g = b.slices[0];
    if (std::find(P.rd.begin(), P.rd.end(), g) != P.rd.end())
        throw std::runtime_error("llama: pipeline " + P.p.name + " reads a constant from a slice it already reads");
    P.rd.push_back(g);
    POp o = mem_op(false, g, b.base, P.n, 0);
    o.stride = 0;
    o.label = "read const";
    const int id = P.p.add_op(o);
    const int e = P.p.add_edge(1);
    P.p.produce(id, e, 0, 1);
    return e;
}

// int32 buffer: byte plane k lives in slice k.
int LlamaCompiler::rd32(Pipe& P, const Buf& b) {
    const int e = P.p.add_edge(4);
    for (int k = 0; k < 4; ++k) {
        const int g = b.slices[U(k)];
        if (std::find(P.rd.begin(), P.rd.end(), g) != P.rd.end())
            throw std::runtime_error("llama: pipeline " + P.p.name + " reads two buffers from one slice");
        P.rd.push_back(g);
        P.p.produce(P.p.add_op(mem_op(false, g, b.base, P.n, 0)), e, k, 1);
    }
    return e;
}
void LlamaCompiler::wr32(Pipe& P, int e, const Buf& b) {
    for (int k = 0; k < 4; ++k) P.p.consume(P.p.add_op(mem_op(true, b.slices[U(k)], b.base, P.n, 0)), 0, e, k, 1);
}

// One SXM instruction per vector on unit `role` of the West or East SXM. in[0..2] are data edges
// of `width` streams, in[3] a one-stream selection edge; -1 = operand not used.
int LlamaCompiler::sx(Pipe& P, bool west, int role, Opcode op, int imm, const std::array<int, 4>& in, int width) {
    POp o;
    o.queue = q_sxm_unit(west, role);
    o.ins.in.opcode = op;
    o.ins.in.imm = imm;
    o.n = P.n;
    o.kind = 'S';
    o.label = opcode_name(op);
    const int id = P.p.add_op(o);
    for (int k = 0; k < 4; ++k)
        if (in[U(k)] >= 0) P.p.consume(id, k, in[U(k)], 0, k == 3 ? 1 : width);
    const int e = P.p.add_edge(width);
    P.p.produce(id, e, 0, width);
    return e;
}

// The int32 vector on edge e, rotated by w lanes inside each head: lane (h, f) gets lane
// (h, (f + w) % 64). One shifter set (0 = A, 1 = B) makes the South-shifted (by w) and
// North-shifted (by 64 - w) copies and its Select takes whichever stays inside the head (the codes
// in `sel`), as in Fig. 8. w = 0 passes the vector through unrotated with the same delay, so it is
// back at the VXM in the same cycle as a rotated one.
int LlamaCompiler::head_rotate(Pipe& P, int e, int w, bool west, int set, const Buf* sel) {
    const int n = sx(P, west, kSxmNorthA + set, Opcode::SxmShiftNorth, w ? kT - w : 0, {e, -1, -1, -1}, 4);
    if (!w) return sx(P, west, kSxmSelA + set, Opcode::SxmSelect, 0, {n, -1, -1, -1}, 4);
    const int s = sx(P, west, kSxmSouthA + set, Opcode::SxmShiftSouth, w, {e, -1, -1, -1}, 4);
    return sx(P, west, kSxmSelA + set, Opcode::SxmSelect, 0, {-1, n, s, rd_const(P, *sel)}, 4);
}

int LlamaCompiler::vx(Pipe& P, Opcode op, int ea, int wa, int eb, int wb, int wout, std::int32_t imm, DataType in,
                      DataType out, int suba) {
    POp o;
    o.queue = -1;
    o.ins.in.opcode = op;
    o.ins.in.imm = imm;
    o.ins.in.dtype = in;
    o.ins.in.dst_dtype = out;
    o.n = P.n;
    o.kind = 'V';
    o.label = opcode_name(op);
    const int id = P.p.add_op(o);
    P.p.consume(id, 0, ea, suba, wa);
    if (eb >= 0) P.p.consume(id, 1, eb, 0, wb);
    const int e = P.p.add_edge(wout);
    P.p.produce(id, e, 0, wout);
    return e;
}
int LlamaCompiler::fx(Pipe& P, Opcode op, int ea, int eb, float imm) {
    return vx(P, op, ea, 4, eb, eb >= 0 ? 4 : 0, 4, fbits(imm), DataType::Fp32, DataType::Fp32);
}
int LlamaCompiler::i2f(Pipe& P, int e, int w) {
    return vx(P, Opcode::VxmConvert, e, w, -1, 0, 4, 0, DataType::Int32, DataType::Fp32);
}
int LlamaCompiler::f2i8(Pipe& P, int e) {
    return vx(P, Opcode::VxmConvert, e, 4, -1, 0, 1, 0, DataType::Fp32, DataType::Int8);
}

// One ABC of every pipeline vector on tile t; loads the tile first if no plane of its side holds it.
int LlamaCompiler::abc(Pipe& P, const Tile& t, int e, int sub) {
    int pl = -1;
    for (int c = t.west ? 0 : 2; c < (t.west ? 2 : 4); ++c) {
        bool used = false;
        for (const AbcUse& a : P.abcs) used = used || a.plane == c;
        if (used) continue;
        const PlaneState &a = planes_[U(c)];
        if (pl < 0) { pl = c; continue; }
        const PlaneState &b = planes_[U(pl)];
        const bool hit = a.tile == t.id, best_hit = b.tile == t.id;
        if (hit != best_hit ? hit : a.abc_end < b.abc_end) pl = c;
    }
    if (pl < 0) throw std::runtime_error("llama: pipeline " + P.p.name + " needs more planes");
    PlaneState& ps = planes_[U(pl)];
    std::int64_t lw_end = -1;
    const bool load = ps.tile != t.id;
    if (load) {
        Pipeline lw;
        lw.name = P.p.name + " LW";
        const int e16 = lw.add_edge(16);
        for (int s = 0; s < 16; ++s)
            for (int r = 0; r < kSuperlanes; r += t.words) {   // a short tile's last read may be cut (rows alias)
                const int id = lw.add_op(mem_op(false, t.slices[U(s)], t.at(s), std::min(t.words, kSuperlanes - r), r));
                lw.produce(id, e16, s, 1);
            }
        POp o;
        o.queue = q_mxm_lw(pl);
        o.ins.in.opcode = Opcode::MxmLoadWeights;
        o.ins.in.unit = static_cast<std::uint8_t>(pl);
        o.n = kSuperlanes;
        o.kind = 'L';
        o.label = "LW";
        o.min_issue = ps.w_ready;
        const int lid = lw.add_op(o);
        lw.consume(lid, 0, e16, 0, 16);
        sch_.place(lw);
        note(lw, false);
        lw_end = lw.ops[U(lid)].start + kSuperlanes - 1 + sch_.lat().mxm_lw.d_func;
        ps.tile = t.id;
    }
    POp a;
    a.queue = q_mxm_abc(pl);
    a.ins.in.opcode = Opcode::MxmActivate;
    a.ins.in.unit = static_cast<std::uint8_t>(pl);
    a.n = P.n;
    a.kind = 'A';
    a.label = "ABC";
    a.min_issue = std::max(ps.abc_end, ps.w_ready);
    const int aid = P.p.add_op(a);
    P.p.consume(aid, 0, e, sub, 1);
    const int out = P.p.add_edge(4);
    P.p.produce(aid, out, 0, 4);
    int iid = -1;
    if (load) {
        POp iw;
        iw.queue = q_mxm_iw(pl);
        iw.ins.in.opcode = Opcode::MxmInstallWeights;
        iw.ins.in.from_buffer = true;
        iw.ins.in.unit = static_cast<std::uint8_t>(pl);
        iw.n = 1;
        iw.kind = 'I';
        iw.label = "IW";
        iw.min_issue = std::max(lw_end, ps.abc_end + sch_.lat().mxm_drain.d_func);
        iid = P.p.add_op(iw);
        P.p.links.push_back({aid, iid, -sch_.lat().mxm_iw.d_func});
    }
    P.abcs.push_back({pl, aid, iid});
    return out;
}

int LlamaCompiler::two_digit(Pipe& P, int ehi, int whi, int elo, int wlo) {
    const int h = vx(P, Opcode::VxmMul, ehi, whi, -1, 0, 4, 256);
    return vx(P, Opcode::VxmAdd, h, 4, elo, wlo, 4, 0);
}

int LlamaCompiler::requant(Pipe& P, int acc, const Requant& r, const Buf* res) {
    int a = vx(P, Opcode::VxmMul, acc, 4, -1, 0, 4, r.Ma);
    if (res) {
        const int m = vx(P, Opcode::VxmMul, rd(P, *res, static_cast<int>(res->slices.size()) - 1), 1, -1, 0, 4, r.Mr);
        a = vx(P, Opcode::VxmAdd, a, 4, m, 4, 4, 0);
    }
    return vx(P, Opcode::VxmConvert, a, 4, -1, 0, 1, r.S);
}

void LlamaCompiler::wr(Pipe& P, int e, const Buf& b, int sub) {
    for (int g : b.slices) P.p.consume(P.p.add_op(mem_op(true, g, b.base, P.n, 0)), 0, e, sub, 1);
}

// Vector m -> tile row row0 + m. A plane that holds the tile now holds stale weights, so the next ABC
// on it loads the tile again (only decode writes a tile after it was loaded).
void LlamaCompiler::wr_tile(Pipe& P, int e, const Tile& t, int row0) {
    for (PlaneState& ps : planes_)
        if (ps.tile == t.id) ps.tile = -1;
    for (int m = 0; m < P.n; ++m) {
        const int f = row0 + m;
        P.p.consume(P.p.add_op(mem_op(true, t.slices[U(f % 16)], t.at(f % 16) + f / 16, 1, m)), 0, e, 0, 1);
    }
}

// Adds a placed pipeline to the current stage. Weight loads (timed = false) count their
// instructions but not the stage's first / last cycle: a tile is often loaded while the previous
// stage is still running.
void LlamaCompiler::note(const Pipeline& p, bool timed) {
    if (stages.empty() || stages.back().name != stage_ || stages.back().pass != pass_) {
        StageStat s;
        s.name = stage_;
        s.pass = pass_;
        stages.push_back(s);
    }
    StageStat& st = stages.back();
    for (const POp& o : p.ops) {
        if (timed) {
            st.first = std::min(st.first, o.start);
            st.last = std::max(st.last, o.start + o.n + sch_.lat().of(o.ins.in).d_func);
        }
        const std::uint64_t n = static_cast<std::uint64_t>(o.n);
        switch (o.kind) {
            case 'A': st.abc += n; break;
            case 'V': st.vxm += n; break;
            case 'S': st.sxm += n; break;
            case 'R': case 'G': st.mem_read += n; break;
            case 'W': st.mem_write += n; break;
            case 'L': st.lw += 1; break;
            default: break;
        }
    }
    if (!timed) return;
    // Longest chain of instructions through the pipeline (every operand of an op arrives in the
    // same cycle, so follow the producer whose own chain is longest).
    const int n = static_cast<int>(p.ops.size());
    std::vector<int> chain(U(n), -1), from(U(n), -1);
    auto hop = [&](int a, int c) { return std::abs(p.ops[U(c)].pos - p.ops[U(a)].pos); };
    auto dfunc = [&](int a) { return sch_.lat().of(p.ops[U(a)].ins.in).d_func; };
    auto len = [&](auto&& self, int i) -> int {
        if (chain[U(i)] >= 0) return chain[U(i)];
        chain[U(i)] = 0;
        for (int e : p.ops[U(i)].in_edge) {
            if (e < 0) continue;
            for (int a : p.edges[U(e)].producers) {
                const int c = self(self, a) + dfunc(a) + hop(a, i);
                if (c > chain[U(i)]) { chain[U(i)] = c; from[U(i)] = a; }
            }
        }
        return chain[U(i)];
    };
    int end = -1, depth = 0;
    for (int i = 0; i < n; ++i)
        if (len(len, i) + dfunc(i) > depth) { depth = chain[U(i)] + dfunc(i); end = i; }
    if (depth <= st.depth) return;
    st.depth = depth;
    st.vectors = p.ops[U(end)].n;
    st.depth_mem = st.depth_vxm = st.depth_mxm = st.depth_sxm = st.depth_wire = 0;
    for (int i = end; i >= 0; i = from[U(i)]) {
        const char k = p.ops[U(i)].kind;
        (k == 'V' ? st.depth_vxm : k == 'S' ? st.depth_sxm : (k == 'A' || k == 'L' || k == 'I') ? st.depth_mxm : st.depth_mem) += dfunc(i);
        if (from[U(i)] >= 0) st.depth_wire += hop(from[U(i)], i);
    }
}

void LlamaCompiler::place(Pipe& P) {
    sch_.place(P.p);
    note(P.p, true);
    for (const AbcUse& a : P.abcs) {
        PlaneState& ps = planes_[U(a.plane)];
        ps.abc_end = P.p.ops[U(a.abc)].start + P.n;
        if (a.iw >= 0) ps.w_ready = P.p.ops[U(a.iw)].start + sch_.lat().mxm_iw.d_func;
    }
}

// ---------------------------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------------------------
// Table lookup: the host supplies one map word per token (its address in every superlane).
void LlamaCompiler::embed(const std::vector<int>& tokens) {
    stage_ = "embed";
    if (pass_ == 0) table_ = load_buf(net_.embed, true, 1);
    const Buf& table = table_;
    const Buf map = alloc(Aux, false, 1, n_);
    x_ = alloc(Dyn, true, 4, n_);
    Pipe P = pipe("embed", n_);
    POp g;
    g.queue = q_mem_read(table.slices[0]);
    g.ins.in.opcode = Opcode::MemGather;
    g.mk = MemKind::Gather;
    g.mem_g = table.slices[0];
    g.n = n_;
    g.kind = 'G';
    g.label = "embed gather";
    for (int t = 0; t < n_; ++t) {
        const int a = table.base + tokens[U(t0_ + t)];
        Vector v{};
        for (int s = 0; s < kSuperlanes; ++s) {
            v[U(s * 16)] = static_cast<std::uint8_t>(a & 255);
            v[U(s * 16 + 1)] = static_cast<std::uint8_t>(a >> 8);
            g.gather.push_back(static_cast<std::uint16_t>(a));
        }
        sim_.mem(map.slices[0])[U(map.base + t)] = v;
    }
    const int em = rd(P, map);
    const int gid = P.p.add_op(g);
    P.p.consume(gid, 0, em, 0, 1);
    const int e = P.p.add_edge(1);
    P.p.produce(gid, e, 0, 1);
    wr(P, e, x_);   // x_ (index 0..11) lies inward of the table (12..27) on the same side: one direction
    if (pass_ > 0)   // the next token is known only once the previous pass has written its logits
        for (POp& o : P.p.ops) o.min_issue = pass_end.back() + 1;
    place(P);
    keep("x0", x_);
}

Buf LlamaCompiler::rmsnorm(const std::string& name, const Buf& x, float c, int copies, const Tile* xt) {
    const Buf out = alloc(Dyn, false, copies, n_, {&x});
    Pipe P = pipe(name, n_);
    const int e1 = rd(P, x, 0), e2 = rd(P, x, 1);
    const int sq1 = vx(P, Opcode::VxmMul, e1, 1, e1, 1, 4, 0);
    const int slo = abc(P, ones_, sq1, 0);                                       // byte plane 0 = low digit
    const int sq2 = vx(P, Opcode::VxmMul, e2, 1, e2, 1, 4, 0);
    const int hi = vx(P, Opcode::VxmConvert, sq2, 4, -1, 0, 1, 8);
    const int shi = abc(P, ones_, hi);
    int s = two_digit(P, shi, 4, slo, 4);
    s = vx(P, Opcode::VxmMax, s, 4, -1, 0, 4, 1);
    const int r = fx(P, Opcode::VxmRsqrt, i2f(P, s, 4));
    int y = fx(P, Opcode::VxmMul, i2f(P, rd(P, x, 2), 1), r);
    y = fx(P, Opcode::VxmMul, y, -1, c);
    const int n8 = f2i8(P, y);
    wr(P, n8, out);
    if (xt) wr_tile(P, n8, *xt, t0_);
    place(P);
    return out;
}

Buf LlamaCompiler::linear(const std::string& name, const std::vector<const Buf*>& x, const std::vector<const Tile*>& w,
                          const Requant& r, const Buf* res, int copies, bool west, int pref) {
    std::vector<const Buf*> avoid = x;
    if (res) avoid.push_back(res);
    const Buf out = alloc(Dyn, west, copies, n_, avoid);
    Pipe P = pipe(name, n_);
    int sum = -1;
    for (std::size_t v = 0; v < x.size(); ++v) {
        const int y = abc(P, *w[v], rd(P, *x[v], pref));
        sum = sum < 0 ? y : vx(P, Opcode::VxmAdd, sum, 4, y, 4, 4, 0);
    }
    wr(P, requant(P, sum, r, res), out);
    place(P);
    return out;
}

Buf LlamaCompiler::rope_proj(const std::string& name, const Buf& n, const Tile& w, const Tile& wr2, const Requant& r, int copies,
                             bool west, int pref) {
    const Buf out = alloc(Dyn, west, copies, n_, {&n});
    Pipe P = pipe(name, n_);
    const int a = requant(P, abc(P, w, rd(P, n, pref)), r, nullptr);
    const int b = requant(P, abc(P, wr2, rd(P, n, pref + 1)), r, nullptr);
    const int ca = vx(P, Opcode::VxmMul, a, 1, rd(P, cos_, pref / 2, t0_), 1, 4, 0);   // positions t0_ ..
    const int sb = vx(P, Opcode::VxmMul, b, 1, rd(P, sin_, pref / 2, t0_), 1, 4, 0);
    const int s = vx(P, Opcode::VxmAdd, ca, 4, sb, 4, 4, 0);
    wr(P, vx(P, Opcode::VxmConvert, s, 4, -1, 0, 1, 7), out);
    place(P);
    return out;
}

// Run-time tile with row (h, t0_ + f) = word f of src (or word 0 for every f if same_word) restricted
// to head h's superlanes, the rest zero. One Gather per head, from src replica h.
void LlamaCompiler::head_tile(const std::string& name, const Buf& src, const Tile& dst, bool same_word) {
    for (int h = 0; h < kHeads; ++h) {
        const Buf map = alloc(Aux, !dst.west, 1, n_);
        Pipe P = pipe(name + " h" + std::to_string(h), n_);
        POp g;
        const int gs = src.slices[U(h)];
        g.queue = q_mem_read(gs);
        g.ins.in.opcode = Opcode::MemGather;
        g.mk = MemKind::Gather;
        g.mem_g = gs;
        g.n = n_;
        g.kind = 'G';
        g.label = "head gather";
        for (int f = 0; f < n_; ++f) {
            Vector v{};
            for (int s = 0; s < kSuperlanes; ++s) {
                const bool mine = s / (kHeadDim / 16) == h;
                const int a = mine ? src.base + (same_word ? 0 : f) : src.bank * kBankWords;
                v[U(s * 16)] = static_cast<std::uint8_t>(a & 255);
                v[U(s * 16 + 1)] = static_cast<std::uint8_t>(a >> 8);
                g.gather.push_back(static_cast<std::uint16_t>(a));
            }
            sim_.mem(map.slices[0])[U(map.base + f)] = v;
        }
        const int em = rd(P, map);
        const int gid = P.p.add_op(g);
        P.p.consume(gid, 0, em, 0, 1);
        const int e = P.p.add_edge(1);
        P.p.produce(gid, e, 0, 1);
        wr_tile(P, e, dst, h * kT + t0_);
        place(P);
    }
}

Buf LlamaCompiler::attention(int l, const Buf& x, Buf* n1_out) {
    const LayerW& L = net_.layers[U(l)];
    const std::string pre = std::to_string(l) + ".";
    const bool mxm_max = net_.softmax == Softmax::Mxm, sxm_max = net_.softmax == Softmax::Sxm;
    LayerCache& C = lc_[U(l)];
    if (!C.ready) {   // first pass: allocate what every pass shares, in the original order
        // run-time tiles: X and V^T on the east side, K on the west side (the KV cache)
        C.xt = alloc_tile(true, false, 4);
        C.kt = alloc_tile(true, true);
        C.vt = alloc_tile(true, false);
        if (mxm_max) { C.qt = alloc_tile(true, true); C.mt = alloc_tile(true, true); }   // MXM-only max: Q, broadcast
        C.wq = load_tile(L.wq, 0, kD, 0, kD, kD, true);
        C.wrq = load_tile(L.wrq, 0, kD, 0, kD, kD, false);
        C.wk = load_tile(L.wk, 0, kD, 0, kD, kD, true);
        C.wrk = load_tile(L.wrk, 0, kD, 0, kD, kD, false);
        C.wo = load_tile(L.wo, 0, kD, 0, kD, kD, true);
        C.wv = load_buf(L.wv, true, 2);
        weight_words += kD;   // W_V counts as weights, streamed as activations (second copy = replica)
        aux_words -= kD;
        C.ready = true;
    }
    const Tile &xt = C.xt, &kt = C.kt, &vt = C.vt, &qt = C.qt, &mt = C.mt;
    const Tile &wq = C.wq, &wrq = C.wrq, &wk = C.wk, &wrk = C.wrk, &wo = C.wo;
    const Buf& wv = C.wv;

    stage_ = pre + "norm1";
    const Buf n = rmsnorm(pre + "norm1", x, L.c_norm1, 4, &xt);
    *n1_out = n;
    stage_ = pre + "q,k+rope";
    const Buf q = rope_proj(pre + "q", n, wq, wrq, L.rq, mxm_max ? kHeads : 1, true, 0);   // one replica per head for the Q tile
    const Buf k = rope_proj(pre + "k", n, wk, wrk, L.rk, kHeads, true, 2);
    // K tile: row (h, f) = k_f restricted to head h's superlanes
    stage_ = pre + "K tile";
    head_tile(pre + "K tile", k, kt, false);
    stage_ = pre + "V^T";
    for (int c = 0; c < 2; ++c) {
        Pipe P = pipe(pre + "V^T c" + std::to_string(c), kD / 2);
        const int a = requant(P, abc(P, xt, rd(P, wv, c, c * kD / 2)), L.rv, nullptr);
        const int m = vx(P, Opcode::VxmMul, a, 1, rd(P, vmask_, c, c * kD / 2), 1, 1, 0);
        wr_tile(P, m, vt, c * kD / 2);
        place(P);
    }
    // Three softmax variants (Net::softmax): the MXM-only maximum, none, or the SXM maximum (else branch).
    Buf sm, mx, mz, ehi, elo;
    if (!sxm_max) {
        if (mxm_max) {
            // Softmax max without an SXM op. ABC(k_f) on the Q tile (row (h, t) = q_t on head h) gives the
            // scores token-major: vector f, lane (h, t). The max over f is then lane-wise: quantize to int8
            // on a 1/4 grid (f > t forced to -128), and reduce the 64 vectors with a VXM max tree. ABC of the
            // one-hot word t (1 at (h, t) for every h) on a tile whose row (h, f) is the max word on head h
            // brings m[(h, t)] back to every lane (h, f) of query t's score vector.
            stage_ = pre + "softmax max";
            head_tile(pre + "Q tile", q, qt, false);
            mz = alloc(Dyn, true, 2, kT, {&q});
            {
                Pipe P = pipe(pre + "scores^T", kT);
                int z = fx(P, Opcode::VxmMul, i2f(P, abc(P, qt, rd(P, k, kHeads - 1)), 4), -1, L.c_score);
                z = fx(P, Opcode::VxmMul, z, -1, kMaxGrid);
                z = fx(P, Opcode::VxmMin, z, i2f(P, rd(P, causal_t_), 1));
                wr(P, f2i8(P, z), mz);
                place(P);
            }
            for (int n = kT / 2; n >= 1; n /= 2) {
                const Buf m2 = alloc(Dyn, true, n == 1 ? kHeads : 2, n, {&mz});
                Pipe P = pipe(pre + "max tree " + std::to_string(n), n);
                wr(P, vx(P, Opcode::VxmMax, rd(P, mz, 0, 0), 1, rd(P, mz, 1, n), 1, 1, 0), m2);
                place(P);
                mz = m2;
            }
            head_tile(pre + "max tile", mz, mt, true);
        }
        stage_ = pre + "softmax";
        ehi = alloc(Dyn, true, 2, n_, {&q});
        elo = alloc(Dyn, true, 2, n_, {&q, &ehi});
        Pipe P = pipe(pre + "scores", n_);
        int s = i2f(P, abc(P, kt, rd(P, q)), 4);
        s = fx(P, Opcode::VxmMul, s, -1, L.c_score);
        if (mxm_max) {
            const int m = fx(P, Opcode::VxmMul, i2f(P, abc(P, mt, rd(P, onehot_)), 4), -1, -1.0f / kMaxGrid);
            s = fx(P, Opcode::VxmAdd, s, m);
        }
        s = fx(P, Opcode::VxmMin, s, -1, mxm_max ? kClipGrid : kClip);
        s = fx(P, Opcode::VxmExp, s);
        s = fx(P, Opcode::VxmMul, s, -1, net_.c_exp);
        s = vx(P, Opcode::VxmConvert, s, 4, -1, 0, 4, 0, DataType::Fp32, DataType::Int32);
        const int e = vx(P, Opcode::VxmMul, s, 4, rd(P, causal_, 0, t0_), 1, 4, 0);
        wr(P, e, elo, 0);
        wr(P, vx(P, Opcode::VxmConvert, e, 4, -1, 0, 1, 8), ehi);
        place(P);
    } else {
        // Scores s = q.k + causal bias (int32) go to MEM for the exp pipeline, and into the max tree:
        // three round trips to the SXMs leave each head's maximum in all 64 of its lanes.
        stage_ = pre + "scores+max";
        sm = alloc(Dyn, true, 4, n_, {&q});
        mx = alloc(Dyn, false, 4, n_);
        {
            Pipe P = pipe(pre + "scores+max", n_);
            const int d = abc(P, kt, rd(P, q));
            const int bias = vx(P, Opcode::VxmMul, rd(P, cbias_, 0, t0_), 1, -1, 0, 4, kMaskBias / -64);   // queries t0_ ..
            // the VXM drives one direction per result, so a value both SXMs need is computed twice
            int mw = vx(P, Opcode::VxmAdd, d, 4, bias, 4, 4, 0), me = vx(P, Opcode::VxmAdd, d, 4, bias, 4, 4, 0);
            wr32(P, mw, sm);
            for (std::size_t j = 0; j < kRot.size(); ++j) {
                const int w = kRot[j];
                const int a = vx(P, Opcode::VxmMax, head_rotate(P, mw, 0, true, 1, nullptr), 4, head_rotate(P, mw, w, true, 0, &rot_w_[j]), 4, 4, 0);
                const int b = vx(P, Opcode::VxmMax, head_rotate(P, me, 2 * w, false, 0, &rot_e_[2 * j]), 4,
                                 head_rotate(P, me, 3 * w, false, 1, &rot_e_[2 * j + 1]), 4, 4, 0);
                mw = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
                if (j + 1 < kRot.size()) me = vx(P, Opcode::VxmMax, a, 4, b, 4, 4, 0);
            }
            wr32(P, mw, mx);
            place(P);
        }
        stage_ = pre + "softmax";
        ehi = alloc(Dyn, true, 2, n_, {&sm});
        elo = alloc(Dyn, true, 2, n_, {&sm, &ehi});
        {
            Pipe P = pipe(pre + "exp", n_);
            const int diff = vx(P, Opcode::VxmSub, rd32(P, sm), 4, rd32(P, mx), 4, 4, 0);
            int s = fx(P, Opcode::VxmMul, i2f(P, diff, 4), -1, L.c_score);
            s = fx(P, Opcode::VxmExp, s);
            s = fx(P, Opcode::VxmMul, s, -1, net_.c_exp);
            const int e = vx(P, Opcode::VxmConvert, s, 4, -1, 0, 4, 0, DataType::Fp32, DataType::Int32);
            wr(P, e, elo, 0);
            wr(P, vx(P, Opcode::VxmConvert, e, 4, -1, 0, 1, 8), ehi);
            place(P);
        }
    }
    const Buf p = alloc(Dyn, false, 1, n_);
    {
        Pipe P = pipe(pre + "normalize", n_);
        const int shi = abc(P, block_, rd(P, ehi, 0)), slo = abc(P, block_, rd(P, elo, 0));
        int s = vx(P, Opcode::VxmMax, two_digit(P, shi, 4, slo, 4), 4, -1, 0, 4, 1);
        s = fx(P, Opcode::VxmRsqrt, i2f(P, s, 4));
        s = fx(P, Opcode::VxmMul, s, s);
        const int eh = rd(P, ehi, 1), el = rd(P, elo, 1);
        int y = i2f(P, two_digit(P, eh, 1, el, 1), 4);
        y = fx(P, Opcode::VxmMul, y, s);
        y = fx(P, Opcode::VxmMul, y, -1, 128.0f);
        wr(P, f2i8(P, y), p);
        place(P);
    }
    stage_ = pre + "A.V + O";
    const Buf at = linear(pre + "A.V", {&p}, {&vt}, L.rat, nullptr, 1, true, 0);
    const Buf x1 = linear(pre + "o", {&at}, {&wo}, L.ro, &x, 4, true, 0);
    keep(pre + "n1", n);
    keep(pre + "q", q);
    keep(pre + "k", k);
    out_tile_[pre + "vt"] = vt;
    if (sxm_max) keep(pre + "smax", mx);
    if (mxm_max) keep(pre + "mx", mz);
    keep(pre + "ehi", ehi);
    keep(pre + "elo", elo);
    keep(pre + "p", p);
    keep(pre + "at", at);
    keep(pre + "x1", x1);
    return x1;
}

Buf LlamaCompiler::swiglu(int l, const Buf& x1) {
    const LayerW& L = net_.layers[U(l)];
    const std::string pre = std::to_string(l) + ".";
    const int G = kHidden / kD;
    stage_ = pre + "norm2";
    const Buf n = rmsnorm(pre + "norm2", x1, L.c_norm2, 4, nullptr);
    stage_ = pre + "gate,up";
    std::vector<Buf> g, u, h;
    LayerCache& C = lc_[U(l)];
    const bool first = C.tg.empty();
    for (int j = 0; j < G; ++j) {
        const bool west = j % 2 == 0;
        if (first) {
            C.tg.push_back(load_tile(L.gate, j * kD, kD, 0, kD, kD, west));
            C.tu.push_back(load_tile(L.up, j * kD, kD, 0, kD, kD, !west));
        }
        const Tile &tg = C.tg[U(j)], &tu = C.tu[U(j)];
        const std::string sj = std::to_string(j);
        g.push_back(linear(pre + "gate" + sj, {&n}, {&tg}, L.rgate, nullptr, 2, true, 2 * j));
        std::vector<const Buf*> av{&n};
        const Buf out = linear(pre + "up" + sj, av, {&tu}, L.rup, nullptr, 1, false, 2 * j + 1);
        u.push_back(out);
    }
    stage_ = pre + "SiLU";
    for (int j = 0; j < G; ++j) {
        std::vector<const Buf*> av;
        for (const Buf& b : h) av.push_back(&b);
        av.push_back(&u[U(j)]);
        const Buf o = alloc(Dyn, false, 1, n_, av);
        Pipe P = pipe(pre + "swiglu" + std::to_string(j), n_);
        int a = fx(P, Opcode::VxmMul, i2f(P, rd(P, g[U(j)], 0), 1), -1, L.c_tanh);
        a = fx(P, Opcode::VxmAdd, fx(P, Opcode::VxmTanh, a), -1, 1.0f);
        const int gg = rd(P, g[U(j)], 1), uu = rd(P, u[U(j)]);
        int b = vx(P, Opcode::VxmMul, gg, 1, uu, 1, 4, 0);
        b = fx(P, Opcode::VxmMul, i2f(P, b, 4), -1, L.c_glu);
        wr(P, f2i8(P, fx(P, Opcode::VxmMul, a, b)), o);
        place(P);
        h.push_back(o);
    }
    stage_ = pre + "down";
    std::vector<Tile>& td = C.td;
    std::vector<const Tile*> tp;
    std::vector<const Buf*> hp;
    if (first)
        for (int j = 0; j < G; ++j) td.push_back(load_tile(L.down, 0, kD, j * kD, kD, kHidden, j % 2 == 0));
    for (int j = 0; j < G; ++j) { tp.push_back(&td[U(j)]); hp.push_back(&h[U(j)]); }
    const Buf x2 = linear(pre + "down", hp, tp, L.rdown, &x1, 4, true, 0);
    keep(pre + "n2", n);
    for (int j = 0; j < G; ++j) {
        keep(pre + "g" + std::to_string(j), g[U(j)]);
        keep(pre + "u" + std::to_string(j), u[U(j)]);
        keep(pre + "h" + std::to_string(j), h[U(j)]);
    }
    keep(pre + "x2", x2);
    return x2;
}

void LlamaCompiler::compile(const std::vector<int>& tokens, int prefill) {
    if (prefill < 1 || prefill > kT) throw std::runtime_error("llama: prefill must be 1 .. 64 tokens");
    if (prefill < kT && net_.softmax == Softmax::Mxm)
        throw std::runtime_error("llama: decode is not implemented for --softmax mxm (its max tree spans all 64 queries)");
    // shared constants
    // cbias: -64 in the lanes of keys after the query (times 2^24 in the VXM = kMaskBias), else 0;
    // causal: the same mask as 1 / 0, for the softmax without the maximum
    Mat ones(U(kD * kD), 1), block(U(kD * kD), 0), cbias(U(kT * kD), 0), causal(U(kT * kD), 0), vmask(U(kD * kD), 0);
    Mat causal_t(U(kT * kD), -128), onehot(U(kT * kD), 0);   // word f: (h, t) allowed if t >= f; word t: 1 at (h, t)
    for (int h = 0; h < kHeads; ++h) {
        for (int f = 0; f < kT; ++f)
            for (int i = 0; i < kT; ++i) block[U((h * kT + f) * kD + h * kT + i)] = 1;
        for (int t = 0; t < kT; ++t)
            for (int f = 0; f < kT; ++f) (f > t ? cbias : causal)[U(t * kD + h * kT + f)] = f > t ? -64 : 1;
        for (int t = 0; t < kT; ++t) {
            for (int f = 0; f <= t; ++f) causal_t[U(f * kD + h * kT + t)] = 127;
            onehot[U(t * kD + h * kT + t)] = 1;
        }
        for (int d = 0; d < kHeadDim; ++d)
            for (int f = 0; f < kT; ++f) vmask[U((h * kHeadDim + d) * kD + h * kT + f)] = 1;
    }
    ones_ = load_tile(ones, 0, kD, 0, kD, kD, true);
    block_ = load_tile(block, 0, kD, 0, kD, kD, false);
    const bool sxm_max = net_.softmax == Softmax::Sxm;
    if (sxm_max) cbias_ = load_buf(cbias, true, 1);
    else causal_ = load_buf(causal, true, 1);
    if (net_.softmax == Softmax::Mxm) {
        causal_t_ = load_buf(causal_t, false, 1);
        onehot_ = load_buf(onehot, true, 1);
    }
    // Select codes for a head rotation by w: 2 (South-shifted) where f + w stays in the head, else
    // 1 (North-shifted by 64 - w). One word each, every word in its own slice.
    rot_w_.reserve(kRot.size());
    rot_e_.reserve(2 * kRot.size());
    for (std::size_t j = 0; sxm_max && j < kRot.size(); ++j)
        for (int mult : {1, 2, 3}) {   // w on the West SXM, 2w and 3w on the East one
            std::vector<Buf>& dst = mult == 1 ? rot_w_ : rot_e_;
            std::vector<const Buf*> avoid;
            if (mult == 1) avoid.push_back(&cbias_);
            for (const Buf& b : dst) avoid.push_back(&b);
            const Buf b = alloc(Aux, mult == 1, 1, 1, avoid);
            const int w = mult * kRot[j];
            Vector v;
            for (int i = 0; i < kLanes; ++i) v[U(i)] = i % kT + w < kT ? 2 : 1;
            sim_.mem(b.slices[0])[U(b.base)] = v;
            dst.push_back(b);
        }
    vmask_ = load_buf(vmask, true, 2);
    cos_ = load_buf(net_.cos8, false, 2);
    sin_ = load_buf(net_.sin8, false, 2);

    lc_.assign(net_.layers.size(), LayerCache{});
    for (pass_ = 0, t0_ = 0; t0_ < kT; ++pass_) {
        n_ = pass_ == 0 ? prefill : 1;
        pass(tokens);
        std::int64_t end = 0;
        for (const StageStat& st : stages)
            if (st.pass == pass_) end = std::max(end, st.last);
        pass_end.push_back(end);
        t0_ += n_;
    }
    pass_ = 0;
    t0_ = 0;
    n_ = kT;
}

void LlamaCompiler::pass(const std::vector<int>& tokens) {
    embed(tokens);
    Buf x = x_;
    for (int l = 0; l < static_cast<int>(net_.layers.size()); ++l) {
        Buf n1;
        const Buf x1 = attention(l, x, &n1);
        x = swiglu(l, x1);
    }
    stage_ = "final norm";
    const Buf nf = rmsnorm("final norm", x, net_.c_norm_f, 2, nullptr);
    keep("nf", nf);
    stage_ = "LM head";
    for (int j = 0; j < net_.vocab / kD; ++j) {
        if (pass_ == 0) head_.push_back(load_tile(net_.head, j * kD, kD, 0, kD, kD, j % 2 == 0));
        const Tile& t = head_[U(j)];
        const Buf lg = alloc(Dyn, true, 4, n_, {&nf});
        Pipe P = pipe("head" + std::to_string(j), n_);
        const int y = abc(P, t, rd(P, nf, j));
        for (int b = 0; b < 4; ++b) {   // byte plane b -> its own slice
            Buf one = lg;
            one.slices = {lg.slices[U(b)]};
            wr(P, y, one, b);
        }
        place(P);
        logits_.push_back({j, lg, t0_});
    }
}

// ---------------------------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------------------------
std::string LlamaCompiler::compare(const Golden& G, Simulator& s, int* checked) const {
    std::string bad;
    *checked = 0;
    auto cmp = [&](const std::string& name, const Mat& m, int cols, int col0) {
        std::size_t diff = 0;
        for (const Seg& sg : out_.at(name))
            for (int g : sg.b.slices)
                for (int t = 0; t < sg.b.n; ++t)
                    for (int i = 0; i < kD; ++i)
                        diff += static_cast<std::int8_t>(s.mem(g)[U(sg.b.base + t)][U(i)]) != m[U((sg.t0 + t) * cols + col0 + i)];
        ++*checked;
        if (diff) bad += name + " (" + std::to_string(diff) + ") ";
    };
    cmp("x0", G.x0, kD, 0);
    for (std::size_t l = 0; l < G.layers.size(); ++l) {
        const std::string pre = std::to_string(l) + ".";
        const LayerTrace& T = G.layers[l];
        cmp(pre + "n1", T.n1, kD, 0);
        cmp(pre + "q", T.q, kD, 0);
        cmp(pre + "k", T.k, kD, 0);
        const Tile& vt = out_tile_.at(pre + "vt");
        std::size_t diff = 0;
        for (int f = 0; f < kD; ++f)
            for (int i = 0; i < kD; ++i)
                diff += static_cast<std::int8_t>(s.mem(vt.slices[U(f % 16)])[U(vt.base + f / 16)][U(i)]) != T.vt[U(f * kD + i)];
        ++*checked;
        if (diff) bad += pre + "vt (" + std::to_string(diff) + ") ";
        if (out_.count(pre + "smax")) {   // per-head maximum of the masked scores: int32, byte plane k in slice k
            diff = 0;
            for (const Seg& sg : out_.at(pre + "smax"))
                for (int t = 0; t < sg.b.n; ++t)
                    for (int i = 0; i < kD; ++i) {
                        std::uint32_t u = 0;
                        for (int k = 0; k < 4; ++k)
                            u |= static_cast<std::uint32_t>(s.mem(sg.b.slices[U(k)])[U(sg.b.base + t)][U(i)]) << (8 * k);
                        diff += static_cast<std::int32_t>(u) != T.smax[U((sg.t0 + t) * kD + i)];
                    }
            ++*checked;
            if (diff) bad += pre + "smax (" + std::to_string(diff) + ") ";
        }
        if (out_.count(pre + "mx")) {   // MXM-only maximum: one int8 word, lane (h, t)
            const Buf& b = out_.at(pre + "mx").front().b;
            diff = 0;
            for (int g : b.slices)
                for (int i = 0; i < kD; ++i) diff += static_cast<std::int8_t>(s.mem(g)[U(b.base)][U(i)]) != T.mx[U(i)];
            ++*checked;
            if (diff) bad += pre + "mx (" + std::to_string(diff) + ") ";
        }
        cmp(pre + "ehi", T.ehi, kD, 0);
        cmp(pre + "elo", T.elo, kD, 0);
        cmp(pre + "p", T.p, kD, 0);
        cmp(pre + "at", T.at, kD, 0);
        cmp(pre + "x1", T.x1, kD, 0);
        cmp(pre + "n2", T.n2, kD, 0);
        for (int j = 0; j < kHidden / kD; ++j) {
            cmp(pre + "g" + std::to_string(j), T.g, kHidden, j * kD);
            cmp(pre + "u" + std::to_string(j), T.u, kHidden, j * kD);
            cmp(pre + "h" + std::to_string(j), T.h, kHidden, j * kD);
        }
        cmp(pre + "x2", T.x2, kD, 0);
    }
    cmp("nf", G.nf, kD, 0);
    return bad;
}

std::vector<std::int32_t> LlamaCompiler::read_logits(Simulator& s) const {
    std::vector<std::int32_t> out(U(kT * net_.vocab));
    for (const Logits& L : logits_)
        for (int t = 0; t < L.b.n; ++t)
            for (int i = 0; i < kD; ++i) {
                std::uint32_t u = 0;
                for (int k = 0; k < 4; ++k)
                    u |= static_cast<std::uint32_t>(s.mem(L.b.slices[U(k)])[U(L.b.base + t)][U(i)]) << (8 * k);
                out[U((L.t0 + t) * net_.vocab + L.tile * kD + i)] = static_cast<std::int32_t>(u);
            }
    return out;
}

std::size_t LlamaCompiler::wrong_logits(const Golden& G, Simulator& s) const {
    const std::vector<std::int32_t> got = read_logits(s);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < got.size(); ++i) wrong += got[i] != G.logits[i];
    return wrong;
}

}  // namespace llama
}  // namespace lpu
