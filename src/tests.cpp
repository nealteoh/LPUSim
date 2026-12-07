// tests.cpp - the incremental steps from the scheduler plan, each one scheduled by the
// scheduler, run on the cycle simulator, and checked against a reference.
//   0  DiagStreams == lpu::StreamRegisterFile on random traffic
//   1  one Read, one Write three hops away (main.cpp, now scheduled)
//   2  streaming add (Listing 1, p.151): 1 vector and 1,024 vectors
//   3  three adds competing for the same slices (reservation table)
//   3b a hand-broken schedule is caught by the simulator
//   5-8 IQ map, IQ bounds, Ifetch chunks, fp32 VXM ops
//   9  SXM: every instruction of Table I, scheduled on its unit's IQ and checked lane by lane
//   matmul / maxpool / conv / bottleneck live in compiler tests (tests_layers.cpp)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "lpusim.h"
#include "sched.h"
#include "testutil.h"

using namespace lpu;
using namespace lpu::sim;
using namespace lpu::sched;

static bool test_streams_equivalence() {
    const int P = 20;
    StreamRegisterFile ref(P);
    DiagStreams fast(P);
    std::mt19937 rng(7);
    int mismatches = 0;
    for (int cycle = 0; cycle < 400; ++cycle) {
        // reads at start of cycle
        for (int k = 0; k < 50; ++k) {
            const int p = static_cast<int>(rng() % P), s = static_cast<int>(rng() % 4);
            const Direction d = (rng() & 1) ? Direction::East : Direction::West;
            const auto& e = ref.read(p, d, s);
            const Vector* v = fast.read(p, d, s, cycle, nullptr);
            const bool same = (!e.valid && !v) || (e.valid && v && e.data == *v);
            if (!same) ++mismatches;
        }
        for (int k = 0; k < 6; ++k) {
            const int p = static_cast<int>(rng() % P), s = static_cast<int>(rng() % 4);
            const Direction d = (rng() & 1) ? Direction::East : Direction::West;
            Vector v;
            v.fill(static_cast<std::uint8_t>(rng()));
            const bool a = ref.write(p, d, s, v);
            const bool b = fast.write(p, d, s, cycle, v, Tag{});
            if (a != b) ++mismatches;
        }
        ref.end_cycle();
    }
    return check("0  DiagStreams matches StreamRegisterFile (20000 random reads)", mismatches == 0,
                 std::to_string(mismatches) + " mismatches");
}

static bool test_read_write() {
    Floorplan fp;
    LatencyTable lat;
    Scheduler sch(fp, lat);
    const int A = Floorplan::mem_global(true, 0), B = Floorplan::mem_global(true, 3);   // 3 hops
    Pipeline p;
    p.name = "read-write";
    const int r = p.add_op(make_read(A, 10, 1));
    const int w = p.add_op(make_write(B, 3, 1));
    const int e = p.add_edge(1);
    p.produce(r, e, 0, 1);
    p.consume(w, 0, e, 0, 1);
    sch.place(p);
    Simulator s(fp, lat);
    s.mem(A)[10][0] = 42;
    s.run(sch.emit());
    const std::int64_t gap = p.ops[1].start - p.ops[0].start;
    return check("1  Read -> Write 3 hops: write issues 4 cycles after read, B[3][0] = 42",
                 s.violations == 0 && s.mem(B)[3][0] == 42 && gap == 4,
                 "gap " + std::to_string(gap) + ", value " + std::to_string(s.mem(B)[3][0]) + ", violations " +
                     std::to_string(s.violations));
}

// a + b -> c for n vectors: Read a (West), Read b (East), VXM add int8 sat, Write c.
static Pipeline add_pipeline(int ga, int gb, int gc, int n, const std::string& name) {
    Pipeline p;
    p.name = name;
    const int ra = p.add_op(make_read(ga, 100, n));
    const int rb = p.add_op(make_read(gb, 100, n));
    POp add = make_vxm(Opcode::VxmAdd, n);
    add.ins.in.saturate = true;
    const int ad = p.add_op(add);
    const int wc = p.add_op(make_write(gc, 2000, n));
    const int e1 = p.add_edge(1), e2 = p.add_edge(1), e3 = p.add_edge(1);
    p.produce(ra, e1, 0, 1);
    p.produce(rb, e2, 0, 1);
    p.consume(ad, 0, e1, 0, 1);
    p.consume(ad, 1, e2, 0, 1);
    p.produce(ad, e3, 0, 1);
    p.consume(wc, 0, e3, 0, 1);
    return p;
}

static bool run_adds(int count, int n, const std::string& title) {
    Floorplan fp;
    LatencyTable lat;
    Scheduler sch(fp, lat);
    const int ga = Floorplan::mem_global(true, 2), gb = Floorplan::mem_global(false, 2);
    const int gc = Floorplan::mem_global(true, 10);
    std::vector<Pipeline> ps;
    for (int k = 0; k < count; ++k) {
        ps.push_back(add_pipeline(ga, gb, gc, n, "add" + std::to_string(k)));
        // different addresses per add so they are independent
        for (POp& o : ps.back().ops) o.addr0 += k * n;
        sch.place(ps.back());
    }
    Simulator s(fp, lat);
    std::mt19937 rng(1);
    for (int i = 0; i < count * n; ++i)
        for (int l = 0; l < kLanes; ++l) {
            s.mem(ga)[100 + i][l] = static_cast<std::uint8_t>(rng());
            s.mem(gb)[100 + i][l] = static_cast<std::uint8_t>(rng());
        }
    s.run(sch.emit());
    int bad = 0;
    for (int i = 0; i < count * n; ++i)
        for (int l = 0; l < kLanes; ++l) {
            const int a = static_cast<std::int8_t>(s.mem(ga)[100 + i][l]);
            const int b = static_cast<std::int8_t>(s.mem(gb)[100 + i][l]);
            const int c = std::max(-128, std::min(127, a + b));
            if (static_cast<std::int8_t>(s.mem(gc)[2000 + i][l]) != c) ++bad;
        }
    std::string starts;
    for (auto& p : ps) starts += std::to_string(p.ops[0].start) + " ";
    return check(title, bad == 0 && s.violations == 0,
                 "pipeline starts " + starts + "| makespan " + std::to_string(sch.makespan()) +
                     " | bad lanes " + std::to_string(bad) + " | violations " + std::to_string(s.violations));
}

static bool test_broken_schedule_caught() {
    Floorplan fp;
    LatencyTable lat;
    Scheduler sch(fp, lat);
    Pipeline p = add_pipeline(Floorplan::mem_global(true, 2), Floorplan::mem_global(false, 2),
                              Floorplan::mem_global(true, 10), 8, "broken");
    sch.place(p);
    Program prog = sch.emit();
    // delay the Write by one cycle: it now reads vector m-1's slot -> tag mismatch / empty
    auto& wq = prog.channel(q_mem_write(Floorplan::mem_global(true, 10)));
    for (auto& e : wq)
        if (e.kind == QEntry::Nop) { e.n += 1; break; }
    Simulator s(fp, lat);
    s.run(prog);
    return check("3b a Write moved by 1 cycle is reported as a timing error", s.violations > 0,
                 s.violation_log.empty() ? "" : s.violation_log[0]);
}

// 4: one MEM IQ issues a Read (R-type way) and a Write (W-type way) in the same cycle, on
// different banks [Ours, patent col. 16]; the single-issue variant serializes them; a Read put
// on the W-type way is rejected.
static bool test_mem_iq_dual_issue() {
    Floorplan fp;
    LatencyTable lat;
    const int A = Floorplan::mem_global(true, 11), B = Floorplan::mem_global(true, 10), C = Floorplan::mem_global(true, 5);
    const int n = 8;
    auto build = [&](Scheduler& sch, Pipeline& p1, Pipeline& p2) {
        p1.name = "A->B";   // writes B bank 1
        int r = p1.add_op(make_read(A, 0, n));
        int w = p1.add_op(make_write(B, 5000, n));
        int e = p1.add_edge(1);
        p1.produce(r, e, 0, 1);
        p1.consume(w, 0, e, 0, 1);
        sch.place(p1);
        p2.name = "B->C";   // reads B bank 0
        r = p2.add_op(make_read(B, 10, n));
        w = p2.add_op(make_write(C, 0, n));
        e = p2.add_edge(1);
        p2.produce(r, e, 0, 1);
        p2.consume(w, 0, e, 0, 1);
        sch.place(p2);
    };
    bool ok = true;
    std::string info;
    for (int single = 0; single < 2; ++single) {
        Scheduler sch(fp, lat);
        sch.mem_single_issue = single != 0;
        Pipeline p1, p2;
        build(sch, p1, p2);
        Simulator s(fp, lat);
        s.mem_single_issue = single != 0;
        for (int i = 0; i < n; ++i) { s.mem(A)[static_cast<std::size_t>(i)][0] = static_cast<std::uint8_t>(i + 1); s.mem(B)[static_cast<std::size_t>(10 + i)][0] = static_cast<std::uint8_t>(100 + i); }
        s.run(sch.emit());
        const std::int64_t w0 = p1.ops[1].start, r0 = p2.ops[0].start;
        const bool overlap = r0 < w0 + n && w0 < r0 + n;
        bool data = true;
        for (int i = 0; i < n; ++i) data = data && s.mem(B)[static_cast<std::size_t>(5000 + i)][0] == i + 1 && s.mem(C)[static_cast<std::size_t>(i)][0] == 100 + i;
        ok = ok && s.violations == 0 && data && (single ? !overlap : overlap);
        info += std::string(single ? "single-issue" : "dual-issue") + ": write B @" + std::to_string(w0) + ", read B @" +
                std::to_string(r0) + (overlap ? " (same cycles)" : " (serialized)") + ", violations " + std::to_string(s.violations) + "; ";
    }
    // a Read encoded on the W-type way of its IQ must be rejected
    {
        Scheduler sch(fp, lat);
        Pipeline p1, p2;
        build(sch, p1, p2);
        Program prog = sch.emit();
        auto& rway = prog.channel(q_mem_read(B));
        auto& wway = prog.channel(q_mem_write(B));
        std::swap(rway, wway);
        Simulator s(fp, lat);
        s.run(prog);
        ok = ok && s.violations > 0;
        info += "Read on the W-type way: " + (s.violation_log.empty() ? std::string("not caught") : s.violation_log[0]);
    }
    return check("4  one MEM IQ: Read + Write in the same cycle (different banks)", ok, info);
}

// 5: the program has exactly the 144 IQs, with the per-type split and column order of lpusim.h
static bool test_iq_map() {
    Floorplan fp;
    Program prog;
    int mem = 0, vxm = 0, mxm = 0, sxm = 0, ways = 0;
    bool order = true;
    int last = -1;
    for (int iq = 0; iq < kNumIQs; ++iq) {
        switch (iq_kind(iq)) {
            case IqKind::Mem: ++mem; break;
            case IqKind::Vxm: ++vxm; break;
            case IqKind::Mxm: ++mxm; break;
            case IqKind::Sxm: ++sxm; break;
        }
        ways += static_cast<int>(prog.iqs[static_cast<std::size_t>(iq)].ways.size());
        order = order && fp.iq_pos(iq) >= last;   // column order, west to east
        last = fp.iq_pos(iq);
    }
    bool roundtrip = true;
    for (int q = 0; q < kNumChannels; ++q) roundtrip = roundtrip && channel_of(channel_iq(q), channel_way(q)) == q;
    const bool ok = kNumIQs == 144 && mem == 88 && vxm == 16 && mxm == 12 && sxm == 28 && ways == kNumChannels && order && roundtrip;
    return check("5  144 IQs: 88 MEM + 28 SXM + 12 MXM + 16 VXM, column order, channel map", ok,
                 "MEM " + std::to_string(mem) + ", SXM " + std::to_string(sxm) + ", MXM " + std::to_string(mxm) + ", VXM " +
                     std::to_string(vxm) + ", ways " + std::to_string(ways) + ", MEM_W0 at " +
                     std::to_string(fp.queue_pos(q_mem_read(0))) + " = " +
                     std::to_string(fp.queue_pos(q_mem_read(0)) - fp.mxm_west_pos) + " hops from MXM_W");
}

// 6: bounded IQs [P col. 12/13]: an IQ whose last instruction byte never arrives is an underflow;
// preloading more than the IQ holds is an overflow; the exact preload passes.
static bool test_iq_bounds() {
    Floorplan fp;
    LatencyTable lat;
    Scheduler sch(fp, lat);
    Pipeline p = add_pipeline(Floorplan::mem_global(true, 2), Floorplan::mem_global(false, 2),
                              Floorplan::mem_global(true, 10), 8, "bounds");
    sch.place(p);
    auto run = [&](int short_by, int cap_short) {
        Program prog = sch.emit();
        for (auto& P : prog.iqs) {
            std::uint32_t off = 0;
            for (auto& w : P.ways)
                for (auto& e : w) {
                    e.byte_off = off;
                    e.byte_len = e.kind == QEntry::Nop ? kNopBytes : kInsBytes;
                    off += e.byte_len;
                }
            P.text.assign(off, 0);
            if (off == 0) continue;
            P.preload = off - static_cast<std::uint32_t>(short_by);
            P.capacity = off - static_cast<std::uint32_t>(cap_short);
        }
        Simulator s(fp, lat);
        s.run(prog);
        return std::make_pair(s.underflows, s.overflows);
    };
    const auto ok = run(0, 0), under = run(1, 0), over = run(0, 1);
    return check("6  bounded IQs: missing text byte -> underflow, preload > capacity -> overflow",
                 ok.first == 0 && ok.second == 0 && under.first > 0 && over.second > 0,
                 "exact: " + std::to_string(ok.first) + "/" + std::to_string(ok.second) + ", 1 B short: " +
                     std::to_string(under.first) + " underflows, capacity 1 B short: " + std::to_string(over.second) +
                     " overflows");
}

// 7: Ifetch timing [Ours]: one Ifetch brings a 320-byte text vector, and its 16-byte chunk j lands in
// the IQ j cycles after the Ifetch issues. The add's Write and its Repeat are fetched as bytes 76-83
// of one vector (chunks 4 and 5); the Write issues at tw, so the Ifetch must issue by tw - 5. One
// cycle later is an underflow, although the vector as a whole was taken from the stream in time.
static bool test_ifetch_chunks() {
    Floorplan fp;
    LatencyTable lat;
    const int gc = Floorplan::mem_global(true, 10), gt = Floorplan::mem_global(true, 20);
    const int iq = channel_iq(q_mem_write(gc));
    auto run = [&](int early, std::int64_t* tw_out) {
        Scheduler sch(fp, lat);
        Pipeline p = add_pipeline(Floorplan::mem_global(true, 2), Floorplan::mem_global(false, 2), gc, 8, "chunks");
        sch.place(p);
        const std::int64_t sy = lat.sync_cycles;
        const std::int64_t tw = p.ops[3].start + sy;   // chip cycle of the Write
        Pipeline f;
        f.name = "ifetch";
        const int r = f.add_op(make_read(gt, 5000, 1));
        POp fe;
        fe.queue = q_fetch(iq);
        fe.ins.in.opcode = Opcode::Ifetch;
        fe.n = 1;
        fe.kind = 'F';
        fe.min_issue = tw - early - sy;
        const int fi = f.add_op(fe);
        const int e = f.add_edge(1);
        f.produce(r, e, 0, 1);
        f.consume(fi, 0, e, 0, 1);
        sch.place(f);
        const std::int64_t s_if = f.ops[1].start + sy;
        Program prog = sch.emit();
        IQProgram& P = prog.iqs[static_cast<std::size_t>(iq)];
        // text: every entry in way order, except the Write and its Repeat; then 76 pad bytes, the
        // Write, the Repeat. The Ifetch brings the last 84 bytes.
        std::uint32_t off = 0;
        QEntry* wr = nullptr;
        QEntry* rp = nullptr;
        for (auto& w : P.ways)
            for (auto& x : w) {
                if (x.kind == QEntry::Ins && x.ins.in.opcode == Opcode::MemWrite) { wr = &x; continue; }
                if (x.kind == QEntry::Rep && wr && !rp) { rp = &x; continue; }
                x.byte_off = off;
                x.byte_len = x.kind == QEntry::Nop ? kNopBytes : kInsBytes;
                off += x.byte_len;
            }
        P.preload = off;
        off += 76;
        wr->byte_off = off; wr->byte_len = kInsBytes; off += kInsBytes;
        rp->byte_off = off; rp->byte_len = kInsBytes; off += kInsBytes;
        P.text.assign(off, 0);
        for (auto& x : P.ways[static_cast<std::size_t>(iq_fetch_way(iq))])
            if (x.kind == QEntry::Ins) { x.ins.text_off = P.preload; x.ins.text_len = off - P.preload; }
        for (auto& Q : prog.iqs) {   // every other IQ: all text preloaded
            if (&Q == &P) continue;
            std::uint32_t o = 0;
            for (auto& w : Q.ways)
                for (auto& x : w) { x.byte_off = o; x.byte_len = x.kind == QEntry::Nop ? kNopBytes : kInsBytes; o += x.byte_len; }
            Q.text.assign(o, 0);
            Q.preload = o;
            Q.capacity = std::max<std::uint32_t>(o, kIqBytes);
        }
        Simulator sim(fp, lat);
        sim.run(prog);
        *tw_out = tw - s_if;
        return std::make_pair(sim.underflows, sim.violations - sim.underflows);
    };
    std::int64_t lead_ok = 0, lead_late = 0;
    const auto ok = run(5, &lead_ok), late = run(4, &lead_late);
    return check("7  Ifetch: 16-byte chunk j of a 320 B vector lands j cycles after the Ifetch",
                 lead_ok == 5 && lead_late == 4 && ok.first == 0 && ok.second == 0 && late.first > 0,
                 "Ifetch " + std::to_string(lead_ok) + " cycles before the Write: " + std::to_string(ok.first) +
                     " underflows; " + std::to_string(lead_late) + " cycles before: " + std::to_string(late.first) + " underflows");
}

// One VXM op at a time, on random lanes, against scalar C++: two-operand int multiply, fp32 add /
// mul / max / min (stream and immediate operand), exp, tanh, rsqrt, and both conversions.
static bool test_vxm_fp() {
    struct Case { const char* name; Opcode op; DataType in, out; int wa, wb, wout; float imm; };
    const DataType I8 = DataType::Int8, I32 = DataType::Int32, F = DataType::Fp32;
    const Case cases[] = {
        {"imul", Opcode::VxmMul, I8, I32, 1, 1, 4, 0},      {"add", Opcode::VxmAdd, F, F, 4, 4, 4, 0},
        {"mul", Opcode::VxmMul, F, F, 4, 4, 4, 0},          {"max", Opcode::VxmMax, F, F, 4, 4, 4, 0},
        {"min imm", Opcode::VxmMin, F, F, 4, 0, 4, 0.5f},   {"mul imm", Opcode::VxmMul, F, F, 4, 0, 4, -1.75f},
        {"exp", Opcode::VxmExp, F, F, 4, 0, 4, 0},          {"tanh", Opcode::VxmTanh, F, F, 4, 0, 4, 0},
        {"rsqrt", Opcode::VxmRsqrt, F, F, 4, 0, 4, 0},      {"i2f", Opcode::VxmConvert, I8, F, 1, 0, 4, 0},
        {"f2i8", Opcode::VxmConvert, F, I8, 4, 0, 1, 0},    {"f2i32", Opcode::VxmConvert, F, I32, 4, 0, 4, 0}};
    int bad = 0;
    std::uint64_t viol = 0;
    std::string lat_s;
    std::mt19937 rng(5);
    for (const Case& c : cases) {
        Floorplan fp;
        LatencyTable lat;
        Scheduler sch(fp, lat);
        Simulator s(fp, lat);
        Pipeline p;
        p.name = c.name;
        POp v = make_vxm(c.op, 1);
        v.ins.in.dtype = c.in;
        v.ins.in.dst_dtype = c.out;
        if (c.imm != 0) std::memcpy(&v.ins.in.imm, &c.imm, 4);
        const int vid = p.add_op(v);
        float fa[kLanes], fb[kLanes];
        std::int8_t ia[kLanes], ib[kLanes];
        for (int i = 0; i < kLanes; ++i) {
            fa[i] = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 1000.0f * (c.op == Opcode::VxmConvert ? 30.0f : 1.0f);
            if (c.op == Opcode::VxmRsqrt) fa[i] = std::fabs(fa[i]) + 0.001f;
            fb[i] = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 1000.0f;
            ia[i] = static_cast<std::int8_t>(rng());
            ib[i] = static_cast<std::int8_t>(rng());
        }
        for (int k = 0; k < 2; ++k) {
            const int w = k ? c.wb : c.wa;
            if (!w) continue;
            const int e = p.add_edge(w);
            for (int b = 0; b < w; ++b) {
                const int g = Floorplan::mem_global(k == 0, b);
                for (int i = 0; i < kLanes; ++i) {
                    std::uint32_t u;
                    std::memcpy(&u, k ? &fb[i] : &fa[i], 4);
                    s.mem(g)[10][static_cast<std::size_t>(i)] =
                        w == 1 ? static_cast<std::uint8_t>(k ? ib[i] : ia[i]) : static_cast<std::uint8_t>(u >> (8 * b));
                }
                p.produce(p.add_op(make_read(g, 10, 1)), e, b, 1);
            }
            p.consume(vid, k, e, 0, w);
        }
        const int eo = p.add_edge(c.wout);
        p.produce(vid, eo, 0, c.wout);
        for (int b = 0; b < c.wout; ++b) p.consume(p.add_op(make_write(Floorplan::mem_global(true, 8 + b), 20, 1)), 0, eo, b, 1);
        sch.place(p);
        s.run(sch.emit());
        viol += s.violations;
        lat_s += std::string(c.name) + " " + std::to_string(lat.of(v.ins.in).d_func) + ", ";
        int cb = 0;
        for (int i = 0; i < kLanes; ++i) {
            const float x = fa[i], z = c.wb ? fb[i] : c.imm;
            float r = 0;
            std::uint32_t want;
            switch (c.op) {
                case Opcode::VxmAdd: r = x + z; break;
                case Opcode::VxmMul: r = x * z; break;
                case Opcode::VxmMax: r = x > z ? x : z; break;
                case Opcode::VxmMin: r = x < z ? x : z; break;
                case Opcode::VxmExp: r = std::exp(x); break;
                case Opcode::VxmTanh: r = std::tanh(x); break;
                case Opcode::VxmRsqrt: r = 1.0f / std::sqrt(x); break;
                default: r = static_cast<float>(ia[i]); break;
            }
            std::memcpy(&want, &r, 4);
            if (c.op == Opcode::VxmMul && c.in == I8) want = static_cast<std::uint32_t>(int(ia[i]) * int(ib[i]));
            if (c.op == Opcode::VxmConvert && c.in == F) {
                float q = std::nearbyint(x);
                if (c.out == I8) q = std::max(-128.0f, std::min(127.0f, q));
                want = static_cast<std::uint32_t>(static_cast<std::int32_t>(q));
            }
            std::uint32_t got = 0;
            for (int b = 0; b < c.wout; ++b)
                got |= static_cast<std::uint32_t>(s.mem(Floorplan::mem_global(true, 8 + b))[20][static_cast<std::size_t>(i)]) << (8 * b);
            if (c.wout == 1) want &= 0xff;
            cb += got != want;
        }
        if (cb) lat_s += "(" + std::to_string(cb) + " bad) ";
        bad += cb;
    }
    return check("8  VXM: two-operand int mul, fp32 add/mul/max/min, exp, tanh, rsqrt, conversions", bad == 0 && viol == 0,
                 "d_func " + lat_s + "bad lanes " + std::to_string(bad) + ", violations " + std::to_string(viol));
}

// 9: SXM. Each case reads its operands from MEM on the West side, runs one SXM unit (or a
// shifter set + select, as in Fig. 8) and writes the result back to MEM.
static bool test_sxm() {
    Floorplan fp;
    LatencyTable lat;
    std::mt19937 rng(11);
    const auto W = [](int i) { return Floorplan::mem_global(true, i); };
    const auto U = [](int i) { return static_cast<std::size_t>(i); };
    auto fill = [&](Simulator& s, int g, int addr) {
        Vector v;
        for (auto& b : v) b = static_cast<std::uint8_t>(rng());
        s.mem(g)[U(addr)] = v;
        return v;
    };
    std::string detail;
    std::uint64_t viol = 0;
    int bad = 0;
    auto finish = [&](const char* name, Scheduler& sch, Simulator& s, int wrong) {
        (void)sch;
        viol += s.violations;
        bad += wrong;
        detail += std::string(name) + (wrong ? " (" + std::to_string(wrong) + " bad), " : ", ");
    };

    {   // lane shifts on one stream and on an int32 (SG4)
        for (int width : {1, 4})
            for (bool north : {true, false}) {
                Scheduler sch(fp, lat);
                Simulator s(fp, lat);
                const int n = static_cast<int>(rng() % 100) + 1;
                Pipeline p;
                const int ei = p.add_edge(width), eo = p.add_edge(width);
                std::vector<Vector> x;
                for (int b = 0; b < width; ++b) {
                    x.push_back(fill(s, W(b), 10));
                    p.produce(p.add_op(make_read(W(b), 10, 1)), ei, b, 1);
                }
                const int id = p.add_op(make_sxm(true, north ? kSxmNorthA : kSxmSouthB, north ? Opcode::SxmShiftNorth : Opcode::SxmShiftSouth, 1, n));
                p.consume(id, 0, ei, 0, width);
                p.produce(id, eo, 0, width);
                for (int b = 0; b < width; ++b) p.consume(p.add_op(make_write(W(8 + b), 20, 1)), 0, eo, b, 1);
                sch.place(p);
                s.run(sch.emit());
                int wrong = 0;
                for (int b = 0; b < width; ++b)
                    for (int i = 0; i < kLanes; ++i) {
                        const int src = north ? i - n : i + n;
                        wrong += s.mem(W(8 + b))[20][U(i)] != (src >= 0 && src < kLanes ? x[U(b)][U(src)] : 0);
                    }
                finish(north ? (width == 1 ? "shift N" : "shift N int32") : (width == 1 ? "shift S" : "shift S int32"), sch, s, wrong);
            }
    }
    {   // Fig. 8: North 2 and South 3 of one vector, composed by Select; code 3 keeps the old output
        Scheduler sch(fp, lat);
        Simulator s(fp, lat);
        Pipeline p;
        const int ex = p.add_edge(1), en = p.add_edge(1), es = p.add_edge(1), eu = p.add_edge(1), ec = p.add_edge(1), eo = p.add_edge(1);
        const Vector x0 = fill(s, W(0), 10), x1 = fill(s, W(0), 11);
        Vector c0, c1;
        for (int i = 0; i < kLanes; ++i) { c0[U(i)] = static_cast<std::uint8_t>(rng() % 3); c1[U(i)] = static_cast<std::uint8_t>(rng() % 4); }
        s.mem(W(1))[10] = c0;
        s.mem(W(1))[11] = c1;
        p.produce(p.add_op(make_read(W(0), 10, 2)), ex, 0, 1);
        p.produce(p.add_op(make_read(W(1), 10, 2)), ec, 0, 1);
        const int n_id = p.add_op(make_sxm(true, kSxmNorthA, Opcode::SxmShiftNorth, 2, 2));
        const int s_id = p.add_op(make_sxm(true, kSxmSouthA, Opcode::SxmShiftSouth, 2, 3));
        const int u_id = p.add_op(make_sxm(true, kSxmNorthB, Opcode::SxmShiftNorth, 2, 0));   // unshifted copy, same delay
        for (auto [id, e] : {std::pair<int, int>{n_id, en}, {s_id, es}, {u_id, eu}}) {
            p.consume(id, 0, ex, 0, 1);
            p.produce(id, e, 0, 1);
        }
        const int sel = p.add_op(make_sxm(true, kSxmSelA, Opcode::SxmSelect, 2));
        p.consume(sel, 0, eu, 0, 1);
        p.consume(sel, 1, en, 0, 1);
        p.consume(sel, 2, es, 0, 1);
        p.consume(sel, 3, ec, 0, 1);
        p.produce(sel, eo, 0, 1);
        p.consume(p.add_op(make_write(W(8), 20, 2)), 0, eo, 0, 1);
        sch.place(p);
        s.run(sch.emit());
        int wrong = 0;
        Vector y0{};
        for (int m = 0; m < 2; ++m)
            for (int i = 0; i < kLanes; ++i) {
                const Vector& x = m ? x1 : x0;
                const int c = (m ? c1 : c0)[U(i)];
                const std::uint8_t want = c == 0 ? x[U(i)] : c == 1 ? (i >= 2 ? x[U(i - 2)] : 0) : c == 2 ? (i + 3 < kLanes ? x[U(i + 3)] : 0) : y0[U(i)];
                if (m == 0) y0[U(i)] = want;
                wrong += s.mem(W(8))[U(20 + m)][U(i)] != want;
            }
        finish("N2 + S3 + select (Fig. 8)", sch, s, wrong);
    }
    {   // permute (random bijection) and distribute (random 16-lane map with zero fill)
        for (bool perm : {true, false}) {
            Scheduler sch(fp, lat);
            Simulator s(fp, lat);
            std::array<std::uint16_t, kLanes> pm;
            for (int i = 0; i < kLanes; ++i) pm[U(i)] = static_cast<std::uint16_t>(i);
            std::shuffle(pm.begin(), pm.end(), rng);
            std::array<std::int8_t, 16> dm;
            for (auto& j : dm) j = static_cast<std::int8_t>(static_cast<int>(rng() % 17) - 1);
            s.permute_maps = {{}, pm};
            s.distribute_maps = {{}, {}, dm};
            Pipeline p;
            const int ei = p.add_edge(1), eo = p.add_edge(1);
            const Vector x = fill(s, W(0), 10);
            p.produce(p.add_op(make_read(W(0), 10, 1)), ei, 0, 1);
            const int id = p.add_op(perm ? make_sxm(true, kSxmPerm, Opcode::SxmPermute, 1, 0, 1) : make_sxm(true, kSxmDist, Opcode::SxmDistribute, 1, 0, 2));
            p.consume(id, 0, ei, 0, 1);
            p.produce(id, eo, 0, 1);
            p.consume(p.add_op(make_write(W(8), 20, 1)), 0, eo, 0, 1);
            sch.place(p);
            s.run(sch.emit());
            int wrong = 0;
            for (int i = 0; i < kLanes; ++i) {
                if (perm) wrong += s.mem(W(8))[20][pm[U(i)]] != x[U(i)];
                else wrong += s.mem(W(8))[20][U(i)] != (dm[U(i % 16)] < 0 ? 0 : x[U(i / 16 * 16 + dm[U(i % 16)])]);
            }
            finish(perm ? "permute" : "distribute", sch, s, wrong);
        }
    }
    {   // transpose: 16 streams in, 16 out (East SXM, to cover the mirrored IQ map)
        Scheduler sch(fp, lat);
        Simulator s(fp, lat);
        const auto E = [](int i) { return Floorplan::mem_global(false, i); };
        Pipeline p;
        const int ei = p.add_edge(16), eo = p.add_edge(16);
        std::vector<Vector> x;
        for (int b = 0; b < 16; ++b) {
            x.push_back(fill(s, E(b), 10));
            p.produce(p.add_op(make_read(E(b), 10, 1)), ei, b, 1);
        }
        const int id = p.add_op(make_sxm(false, kSxmTransB, Opcode::SxmTranspose, 1));
        p.consume(id, 0, ei, 0, 16);
        p.produce(id, eo, 0, 16);
        for (int b = 0; b < 16; ++b) p.consume(p.add_op(make_write(E(16 + b), 20, 1)), 0, eo, b, 1);
        sch.place(p);
        s.run(sch.emit());
        int wrong = 0;
        for (int b = 0; b < 16; ++b)
            for (int i = 0; i < kLanes; ++i) wrong += s.mem(E(16 + b))[20][U(i)] != x[U(i % 16)][U(i / 16 * 16 + b)];
        finish("transpose 16x16", sch, s, wrong);
    }
    {   // rotate 3x3: 9 output streams
        Scheduler sch(fp, lat);
        Simulator s(fp, lat);
        Pipeline p;
        const int ei = p.add_edge(1), eo = p.add_edge(9);
        const Vector x = fill(s, W(0), 10);
        p.produce(p.add_op(make_read(W(0), 10, 1)), ei, 0, 1);
        const int id = p.add_op(make_sxm(true, kSxmRot, Opcode::SxmRotate, 1, 3));
        p.consume(id, 0, ei, 0, 1);
        p.produce(id, eo, 0, 9);
        for (int k = 0; k < 9; ++k) p.consume(p.add_op(make_write(W(8 + k), 20, 1)), 0, eo, k, 1);
        sch.place(p);
        s.run(sch.emit());
        int wrong = 0;
        for (int k = 0; k < 9; ++k)
            for (int i = 0; i < kLanes; ++i) {
                const int j = i % 16, a = j / 3, b = j % 3;
                wrong += s.mem(W(8 + k))[20][U(i)] != (j < 9 ? x[U(i / 16 * 16 + ((a + k / 3) % 3) * 3 + (b + k % 3) % 3)] : 0);
            }
        finish("rotate 3x3", sch, s, wrong);
    }
    std::uint64_t caught = 0;
    {   // a South shift issued on a North shifter's IQ must be rejected
        Scheduler sch(fp, lat);
        Simulator s(fp, lat);
        Pipeline p;
        const int ei = p.add_edge(1), eo = p.add_edge(1);
        p.produce(p.add_op(make_read(W(0), 10, 1)), ei, 0, 1);
        POp o = make_sxm(true, kSxmNorthA, Opcode::SxmShiftNorth, 1, 1);
        o.ins.in.opcode = Opcode::SxmShiftSouth;
        const int id = p.add_op(o);
        p.consume(id, 0, ei, 0, 1);
        p.produce(id, eo, 0, 1);
        sch.place(p);
        s.run(sch.emit());
        caught = s.violations;
    }
    return check("9  SXM: lane shifts, select, permute, distribute, transpose, rotate", bad == 0 && viol == 0 && caught > 0,
                 detail + "d_func shift " + std::to_string(lat.sxm_shift.d_func) + ", select " + std::to_string(lat.sxm_select.d_func) +
                     ", permute " + std::to_string(lat.sxm_permute.d_func) + "; wrong unit caught: " + (caught ? "yes" : "NO") +
                     ", violations " + std::to_string(viol));
}

int main() {
    int fails = 0;
    fails += !test_streams_equivalence();
    fails += !test_read_write();
    fails += !run_adds(1, 1, "2  streaming add, 1 vector");
    fails += !run_adds(1, 1024, "2  streaming add, 1,024 vectors (Repeat)");
    fails += !run_adds(3, 256, "3  three adds share the same slices -> serialized by the reservation table");
    fails += !test_broken_schedule_caught();
    fails += !test_mem_iq_dual_issue();
    fails += !test_iq_map();
    fails += !test_iq_bounds();
    fails += !test_ifetch_chunks();
    fails += !test_vxm_fp();
    fails += !test_sxm();
    std::printf("\n%s (%d failed)\n", fails ? "FAILED" : "ALL PASSED", fails);
    return fails ? 1 : 0;
}
