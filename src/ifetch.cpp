// ifetch.cpp - see ifetch.h.
#include "ifetch.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <queue>
#include <stdexcept>

namespace lpu {
namespace comp {

using namespace sim;
using sched::MemKind;
using sched::Pipeline;
using sched::POp;

namespace {

// One program entry of one IQ, with the cycle it leaves the IQ (issue; NOP: start; Repeat: first
// repeat) - the same rule the simulator uses.
struct Item {
    int way;
    std::size_t idx;
    std::int64_t t;
    std::uint32_t len;
};

std::uint32_t entry_bytes(const QEntry& e) { return e.kind == QEntry::Nop ? kNopBytes : kInsBytes; }

// Compute-way items only: the fetch way (last) is assigned separately.
std::vector<Item> items_of(const IQProgram& P) {
    std::vector<Item> out;
    const int nw = static_cast<int>(P.ways.size());
    for (int w = 0; w < nw; ++w) {
        if (w == nw - 1) continue;
        std::int64_t t = 0, last = -1;
        const auto& es = P.ways[static_cast<std::size_t>(w)];
        for (std::size_t k = 0; k < es.size(); ++k) {
            const QEntry& e = es[k];
            if (e.kind == QEntry::Nop) {
                out.push_back({w, k, t, entry_bytes(e)});
                t += e.n;
            } else if (e.kind == QEntry::Ins) {
                out.push_back({w, k, t, entry_bytes(e)});
                last = t;
                t = t + 1;
            } else {
                out.push_back({w, k, last + e.d, entry_bytes(e)});
                last += static_cast<std::int64_t>(e.n) * e.d;
                t = last + 1;
            }
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const Item& a, const Item& b) {
        if (a.t != b.t) return a.t < b.t;
        if (a.way != b.way) return a.way < b.way;
        return a.idx < b.idx;
    });
    return out;
}

// 32-bit encoding [Ours]: byte 0 = opcode, bytes 1-3 = packed operand fields. NOP = opcode only.
void encode(const QEntry& e, std::vector<std::uint8_t>* out) {
    if (e.kind == QEntry::Nop) {
        out->push_back(static_cast<std::uint8_t>(Opcode::Nop));
        return;
    }
    std::uint32_t f = 0;
    std::uint8_t op;
    if (e.kind == QEntry::Rep) {
        op = static_cast<std::uint8_t>(Opcode::Repeat);
        f = (e.n & 0xFFFFu) | ((e.d & 0xFFu) << 16);
    } else {
        const Instruction& in = e.ins.in;
        op = static_cast<std::uint8_t>(in.opcode);
        f = (in.address & 0x1FFFu) | ((in.dst.base & 31u) << 13) | ((in.dst.dir == Direction::West ? 1u : 0u) << 18) |
            ((in.src[0].base & 31u) << 19);
    }
    out->push_back(op);
    out->push_back(static_cast<std::uint8_t>(f));
    out->push_back(static_cast<std::uint8_t>(f >> 8));
    out->push_back(static_cast<std::uint8_t>(f >> 16));
}

// Bytes the previous piece carries for the next Ifetch's own entries on the fetch way: up to two
// NOPs (a gap over 65535 cycles splits), the Ifetch and its Repeat, plus the fetch way's Sync NOP.
constexpr int kUnshareReserve = 32;  // MEM words per slice kept free for unshared pieces (Ifetch zones)
constexpr std::uint32_t kFetchReserveMin = 11;   // IfetchOptions::fetch_reserve is at least this

struct Group {
    std::int64_t T = INT64_MIN;        // window start: items leaving at t >= T (and < next T) belong here
    std::uint32_t len = 0;             // planned bytes (incl. reserve for the next Ifetch); upper bound
    std::uint32_t cap = kIqBytes;      // bytes the piece can hold: 640 for the preload, 320 n otherwise
    std::uint32_t limit = kIqBytes;    // len may grow to this (text Reads placed on a MEM IQ later)
    std::uint32_t extra = 0;           // bytes that may land in the piece ahead of a planned item
    int n = 0;                         // text vectors (320 bytes each): 1 or 2 (Ifetch + Repeat 1)
    int slice = -1, bank = 0, base = 0;
    std::int64_t start = 0, end = 0;   // first Ifetch issue; last chunk lands at end = start + 20 n - 1
    int seg = 0;                       // time segment (see Zone): even = outside windows, 2 i + 1 = window i
    int share_g = -1;                  // >= 0: fetches the text of this earlier group of the same IQ
    std::int64_t rt = 0;               // its first text Read (chip cycles)
    std::int64_t send = INT64_MAX;     // end of its segment (chip cycles)
    int nin = 0;                       // index among this IQ's pieces of its segment
    bool rsv = true;                   // len includes kFetchReserve (false: planned as the IQ's last piece)
};

struct IqPlan {
    std::vector<Item> items;           // compute items, in leave order (way -1: estimate for a text Read)
    std::vector<std::uint64_t> prefix; // prefix[i] = bytes of items[0, i)
    std::vector<Group> groups;         // groups[0] = preload
    std::size_t next = 0;              // first item not yet in a group
    std::int64_t rend = 0;             // MEM IQs: end of the R-type way's content (chip cycles)
    bool r_empty = true;
    bool mem = false;                  // MEM IQ: text Reads for other IQs may land in its R way
    void reprefix() {
        prefix.assign(items.size() + 1, 0);
        for (std::size_t i = 0; i < items.size(); ++i) prefix[i + 1] = prefix[i] + items[i].len;
    }
    std::int64_t next_T() const { return next < items.size() ? items[next].t : INT64_MAX; }
};

// Bytes the text Reads of one refill add to their MEM IQ's R-type way, and when they leave: one
// Read per vector at t and t + 20 (each a separate instruction), the way's Sync NOP if it was empty,
// a NOP for the gap before a Read that lands past the way's last entry, and a NOP for the split of
// the gap a Read lands in. An upper bound on what emit() produces.
struct Delta { std::int64_t t; std::uint32_t b; };
std::vector<Delta> read_deltas(const IqPlan& P, std::int64_t t, int n) {
    std::vector<Delta> d;
    if (P.r_empty) d.push_back({0, 1});                 // the way's Sync NOP
    std::int64_t rend = P.rend;
    for (int v = 0; v < n; ++v) {
        const std::int64_t x = t + static_cast<std::int64_t>(v) * kIfetchRepeatGap;
        if (x > rend) d.push_back({rend, 1});           // gap before
        d.push_back({x, kInsBytes});
        if (x + 1 < std::max(rend, t + static_cast<std::int64_t>(n - 1) * kIfetchRepeatGap + 1))
            d.push_back({x + 1, 1});                    // gap after (split)
        rend = std::max(rend, x + 1);
    }
    return d;
}

// Can IQ P take these bytes? A byte that leaves inside a planned piece's window uses that piece's
// spare room (16 n minus its planned bytes), but only if every later Ifetch of this IQ starts after
// the byte leaves (so the extra byte never sits in the IQ at a later Ifetch's start); bytes after
// the last planned piece join the unplanned items. All bytes join the item list, so later room
// checks count them as issued when they leave.
std::uint32_t g_fetch_reserve = kFetchReserveMin;   // this plan's kFetchReserve (set by build_program)
bool g_zones = false;                                // this plan shares text between template windows
bool take(IqPlan& P, const std::vector<Delta>& d, bool apply) {
    const std::int64_t tn = P.next_T();
    std::vector<std::uint32_t> add(P.groups.size(), 0);
    std::size_t late_h = P.groups.size();   // first later piece whose refill starts before a new byte leaves
    std::vector<std::int64_t> pull(P.groups.size(), INT64_MAX);   // a piece's window starts earlier: a byte joins it ahead of its items
    auto by_t = [](const Item& a, std::int64_t t) { return a.t < t; };
    // A byte that leaves after the window of the last planned piece (a window piece) does not join it:
    // it would differ between instances. It joins the unplanned items, so the IQ's next refill (now
    // due earlier) brings it.
    const Group& lg = P.groups.back();
    auto past = [&](const Delta& x) { return P.groups.size() > 1 && lg.seg % 2 == 1 && x.t >= lg.T && x.t >= lg.send; };
    for (const Delta& x : d) {
        if (x.t >= tn || past(x)) continue;
        std::size_t j = P.groups.size() - 1;
        while (j > 0 && x.t < P.groups[j].T) --j;
        // likewise a byte after a window piece's window, when the next piece is planned: it joins that
        // piece, ahead of its items, if that refill lands in time
        if (j > 0 && P.groups[j].seg % 2 == 1 && x.t >= P.groups[j].send) {
            ++j;
            pull[j] = std::min(pull[j], x.t);
        }
        for (std::size_t h = j + 1; h < P.groups.size(); ++h)
            if (P.groups[h].start <= x.t) {
                if (!g_zones) return false;   // without zones: the original rule (keeps those plans unchanged)
                late_h = std::min(late_h, h);
            }
        if (j > 0) {
            // the byte's own 16-byte chunk must land before it leaves: it sits after the piece's
            // items that leave no later than it, plus the bytes that may come ahead of them
            const Group& G = P.groups[j];
            const std::size_t lo = static_cast<std::size_t>(std::lower_bound(P.items.begin(), P.items.end(), G.T, by_t) - P.items.begin());
            const std::size_t hi = std::max(lo, static_cast<std::size_t>(std::lower_bound(P.items.begin(), P.items.end(), x.t + 1, by_t) - P.items.begin()));
            const std::uint64_t off = P.prefix[hi] - P.prefix[lo] + G.extra + add[j];
            const std::int64_t c = std::min<std::int64_t>(static_cast<std::int64_t>((off + x.b - 1) / kFetchBytesPerCycle),
                                                          static_cast<std::int64_t>(G.n) * kChunksPerVec - 1);
            if (G.start + c >= x.t) { return false; }
        }
        add[j] += x.b;
    }
    for (std::size_t j = 0; j < P.groups.size(); ++j)
        if (P.groups[j].len + add[j] > std::min(P.groups[j].limit, P.groups[j].cap)) { return false; }
    // With zones, a new byte that is still in the IQ when a later piece's refill starts (crowded gaps
    // between windows) takes room that piece's room check did not count: check again, chunk by chunk,
    // that the IQ never holds more than 640 B
    // (the planner's own room rule, with the new bytes added). Simulator::check_text re-checks.
    for (std::size_t h = late_h; h < P.groups.size(); ++h) {
        const Group& G = P.groups[h];
        std::uint64_t fb = 0;
        for (std::size_t q = 0; q < h; ++q) fb += P.groups[q].len + add[q];
        const std::int64_t fw_left = h > 1 ? static_cast<std::int64_t>(g_fetch_reserve) * static_cast<std::int64_t>(h - 1) : 1;
        const std::uint32_t head = G.extra - g_fetch_reserve;
        const int nch = std::min<int>(G.n * kChunksPerVec, static_cast<int>((G.len + head + kFetchBytesPerCycle - 1) / kFetchBytesPerCycle));
        for (int c = 0; c < nch; ++c) {
            const std::int64_t t = G.start + c;   // chunk c lands; items leaving before t are gone
            std::uint64_t left = P.prefix[static_cast<std::size_t>(std::lower_bound(P.items.begin(), P.items.end(), t, by_t) - P.items.begin())];
            for (const Delta& x : d) if (x.t < t && x.t < tn && !past(x)) left += x.b;
            const std::int64_t held = static_cast<std::int64_t>(fb) + kFetchBytesPerCycle * (c + 1) - fw_left - static_cast<std::int64_t>(left);
            if (held > static_cast<std::int64_t>(kIqBytes)) { return false; }
        }
    }
    if (!apply) return true;
    for (std::size_t j = 0; j < P.groups.size(); ++j) {
        P.groups[j].len += add[j];
        P.groups[j].T = std::min(P.groups[j].T, pull[j]);
    }
    for (const Delta& x : d) {
        Item it{-1, 0, x.t, x.b};
        auto pos = std::upper_bound(P.items.begin(), P.items.end(), it, [](const Item& a, const Item& b) { return a.t < b.t; });
        const std::size_t at = static_cast<std::size_t>(pos - P.items.begin());
        P.items.insert(pos, it);
        if (at <= P.next && x.t < tn && !past(x)) ++P.next;
    }
    P.reprefix();
    return true;
}

// Move a cut so that it falls between two different leave cycles (pieces are windows in time).
std::size_t cut_at_time(const std::vector<Item>& it, std::size_t lo, std::size_t k, bool allow_empty) {
    const std::size_t k0 = k;
    while (k > lo && k < it.size() && it[k].t == it[k - 1].t) --k;
    if (k > lo || (allow_empty && k == lo)) return k;
    k = k0;
    while (k < it.size() && k > 0 && it[k].t == it[k - 1].t) ++k;
    return k;
}

Pipeline fetch_pipeline(int iq, int slice, int base, int n, std::int64_t min_issue) {
    Pipeline p;
    p.name = "ifetch";
    POp r;
    r.queue = q_mem_read(slice);
    r.ins.in.opcode = Opcode::MemRead;
    r.mk = MemKind::ReadSeq;
    r.mem_g = slice;
    r.addr0 = base;
    r.stride = 1;
    r.n = n;
    r.kind = 'R';
    r.layer = -1;
    r.label = "instruction text read";
    POp f;
    f.queue = q_fetch(iq);
    f.ins.in.opcode = Opcode::Ifetch;
    f.n = n;
    f.kind = 'F';
    f.layer = -1;
    f.label = "Ifetch";
    f.min_issue = min_issue;
    const int a = p.add_op(r), b = p.add_op(f);
    const int e = p.add_edge(1);
    p.produce(a, e, 0, 1);
    p.consume(b, 0, e, 0, 1);
    return p;
}

}  // namespace

Program build_program(TextAllocator& cc, sched::Scheduler& sch, Simulator& sim, const Floorplan& fp, const IfetchOptions& opt,
                      IfetchStats* st) {
    *st = IfetchStats{};
    const std::uint32_t kFetchReserve = std::max<std::uint32_t>(kFetchReserveMin, static_cast<std::uint32_t>(opt.fetch_reserve));
    g_fetch_reserve = kFetchReserve;
    g_zones = !opt.zones.empty();
    st->program_bytes.assign(kNumIQs, 0);
    Program prog = sch.emit();

    // ---- plan: preload group, then Ifetch groups in deadline order across all IQs ----
    // All times here are chip cycles (Sync preamble included), like the items' leave times.
    const std::int64_t sy = sch.lat().sync_cycles;
    std::vector<IqPlan> plan(kNumIQs);
    // template windows: segment boundaries in chip cycles; segment 2 i + 1 = window i
    std::vector<std::int64_t> zb;
    std::vector<int> ztid;
    for (std::size_t i = 0; i < opt.zones.size(); ++i) {
        const Zone& z = opt.zones[i];
        if (z.end <= z.begin || (!zb.empty() && z.begin + sy < zb.back())) throw std::runtime_error("Ifetch: zones must be sorted and disjoint");
        zb.push_back(z.begin + sy);
        zb.push_back(z.end + sy);
        ztid.push_back(z.tid);
    }
    auto seg_of = [&](std::int64_t t) { return static_cast<int>(std::upper_bound(zb.begin(), zb.end(), t) - zb.begin()); };
    auto seg_begin = [&](int sg) { return sg == 0 ? INT64_MIN / 4 : zb[static_cast<std::size_t>(sg - 1)]; };
    auto seg_end = [&](int sg) { return sg < static_cast<int>(zb.size()) ? zb[static_cast<std::size_t>(sg)] : INT64_MAX; };
    std::int64_t lead = INT64_MAX;   // shortest gap between two windows: how early a window's first refill may start
    for (std::size_t i = 2; i < zb.size(); i += 2) lead = std::min(lead, zb[i] - zb[i - 1]);
    if (lead == INT64_MAX) lead = 0;
    struct MasterRec { std::int64_t start_rel; int slice, bank, base, n, gidx; std::uint32_t len; std::size_t count; int dir, sbase; };
    // Each window shares with the previous window of its template (same IQ), not only with the first:
    // a difference that persists (the first window follows other code, say) then costs one window.
    // refs[(iq, tid)][0]: the previous window's pieces, [1]: the current one's. A record names the
    // words in use and the group that owns them.
    struct Ref { int seg = -1; std::vector<MasterRec> recs; };
    std::map<std::pair<int, int>, std::array<Ref, 2>> refs;
    struct Post { int seg, dir, base, n; };
    std::map<std::pair<int, int>, Post> post_ref;   // (iq, tid) -> streams of the refill right after its previous window
    using PQ = std::pair<std::int64_t, int>;   // (deadline, iq)
    std::priority_queue<PQ, std::vector<PQ>, std::greater<PQ>> pq;
    for (int iq = 0; iq < kNumIQs; ++iq) {
        IqPlan& P = plan[static_cast<std::size_t>(iq)];
        const IQProgram& IP = prog.iqs[static_cast<std::size_t>(iq)];
        P.items = items_of(IP);
        P.reprefix();
        P.mem = q_is_mem(channel_of(iq, 0));
        if (P.mem) {
            // end of the R-type way: the cycle after its last instruction
            const auto& es = IP.ways[0];
            std::int64_t t = 0, last = -1;
            for (const QEntry& e : es) {
                if (e.kind == QEntry::Nop) t += e.n;
                else if (e.kind == QEntry::Ins) { last = t; t += 1; }
                else { last += static_cast<std::int64_t>(e.n) * e.d; t = last + 1; }
            }
            P.r_empty = es.empty();
            P.rend = es.empty() ? sy : std::max<std::int64_t>(t, sy);
        }
        Group g0;
        const std::uint64_t total = P.prefix.back();
        const std::uint32_t room0 = kIqBytes - kFetchReserve - (P.mem ? opt.mem_headroom : 0);
        const bool fits = total <= room0;
        std::size_t k = P.items.size();
        // the preload stays before the stretch that leads into the first window (planned like every gap)
        const std::int64_t e0 = zb.empty() ? INT64_MAX : zb[0] - lead;
        std::size_t kz = 0;
        while (kz < P.items.size() && P.items[kz].t < e0) ++kz;
        if (!fits || kz < k) {
            k = 0;
            while (k < kz && P.prefix[k + 1] <= room0) ++k;
            k = cut_at_time(P.items, 0, k, true);
            if (k > kz) k = kz;
        }
        g0.T = INT64_MIN;
        g0.len = static_cast<std::uint32_t>(P.prefix[k] + (P.items.empty() ? 0 : kFetchReserve));
        g0.rsv = !P.items.empty();
        g0.cap = kIqBytes;
        g0.limit = kIqBytes;
        P.groups.push_back(g0);
        P.next = k;
        if (k < P.items.size()) pq.push({P.items[k].t, iq});
    }
    std::vector<int> fetch_use(kMemSlices, 0);
    int rejected = 0, no_room = 0;
    while (!pq.empty()) {
        const std::int64_t key = pq.top().first;
        const int iq = pq.top().second;
        pq.pop();
        IqPlan& P = plan[static_cast<std::size_t>(iq)];
        if (P.next >= P.items.size() || P.items[P.next].t != key) continue;   // stale: the deadline moved
        const int gi = static_cast<int>(P.groups.size());   // this refill brings group gi
        const std::int64_t deadline = P.items[P.next].t;
        const int sg = seg_of(deadline);
        const std::int64_t send = seg_end(sg);
        int nin = 0;   // groups of this IQ already in this segment
        for (std::size_t q = P.groups.size(); q-- > 1 && P.groups[q].seg == sg;) ++nin;
        // no refill of this segment's pieces inside another window: a window's first piece may come in
        // the gap before it, the others (and every piece of a gap) inside their own segment. This keeps a
        // window's refills at the same place relative to the window in every instance, so they can share.
        // The lead is the same for every window (the shortest gap), so the first instance gets no head start.
        std::int64_t zlb = sg % 2 == 1 && nin == 0 ? seg_begin(sg) - lead : seg_begin(sg);
        // pieces due in the last `lead` cycles before a window refill inside that stretch too, so the
        // stretch before every window (the first one included) is planned alike
        if (sg % 2 == 0 && sg < static_cast<int>(zb.size()) && deadline >= seg_end(sg) - lead) zlb = std::max(zlb, seg_end(sg) - lead);
        const MasterRec* force = nullptr;   // a later instance of a template: the first instance's piece
        int tid = -1;
        if (sg % 2 == 1) {
            tid = ztid[static_cast<std::size_t>((sg - 1) / 2)];
            auto& R = refs[{iq, tid}];
            if (R[1].seg != sg) {   // this IQ's first piece of a new window
                if (R[1].seg >= 0) R[0] = std::move(R[1]);
                R[1] = Ref{sg, {}};
            }
            if (R[0].seg >= 0 && nin < static_cast<int>(R[0].recs.size()) && !opt.no_share.count({iq, sg, nin}))
                force = &R[0].recs[static_cast<std::size_t>(nin)];
        }
        // the refill right after a window: its Ifetch rides at the end of the window's last piece, so
        // its streams (encoded in the Ifetch) should be the ones used right after the first instance
        const int wprev = P.groups.size() > 1 ? P.groups.back().seg : 0;   // segment of the previous piece
        const bool after_win = wprev % 2 == 1 && sg > wprev;
        std::pair<int, int> pref_v{-1, -1};
        const std::pair<int, int>* pref = nullptr;
        int pref_n = 0;   // and its vector count (a Repeat or not after the Ifetch)
        int ptid = -1;
        if (after_win) {
            ptid = ztid[static_cast<std::size_t>((wprev - 1) / 2)];
            const auto it = post_ref.find({iq, ptid});
            if (it != post_ref.end() && it->second.seg != wprev) {
                pref_v = {it->second.dir, it->second.base};
                pref = &pref_v;
                pref_n = it->second.n;
            }
        }
        if (!P.groups.back().rsv) {   // planned as the last piece (no reserve), but items came after it: it carries this Ifetch
            Group& lg = P.groups.back();
            lg.len += kFetchReserve;
            lg.rsv = true;
            if (lg.len > lg.cap) throw std::runtime_error("Ifetch: no room for a later Ifetch on " + fp.iq_name(iq));
        }
        std::uint64_t fetched_before = 0;
        for (const Group& g : P.groups) fetched_before += g.len;
        // fetch-way bytes surely gone before this refill. The first refill: the Sync NOP. Later ones: the
        // whole kFetchReserve of every earlier refill, since the entries it was reserved for (the Sync NOP,
        // gap NOPs, the Ifetch and its Repeat) issued before that refill's last chunk landed, and any part
        // of it they did not use never entered the IQ. Crediting only the Ifetch and Repeat left up to 7
        // phantom bytes per refill, which on an IQ with many refills (decode) adds up past 640 B.
        // Simulator::check_text re-checks every chunk for overflow, so an over-credit cannot go unseen.
        const std::int64_t fw_left = gi > 1 ? static_cast<std::int64_t>(kFetchReserve) * (gi - 1) : 1;
        // the fetch way is busy until the previous refill's last chunk has landed
        const std::int64_t prev_free = gi > 1 ? P.groups.back().end + 1 : -1;
        const std::uint32_t head = P.mem ? static_cast<std::uint32_t>(opt.mem_headroom) : 0u;
        // candidate slices: nearest to the IQ first, then least used for text
        const int ipos = fp.iq_pos(iq);
        std::vector<int> slices(kMemSlices);
        for (int g = 0; g < kMemSlices; ++g) slices[static_cast<std::size_t>(g)] = g;
        std::stable_sort(slices.begin(), slices.end(), [&](int a, int b) {
            const int da = std::abs(fp.mem_pos[static_cast<std::size_t>(a)] - ipos), db = std::abs(fp.mem_pos[static_cast<std::size_t>(b)] - ipos);
            if (da != db) return da < db;
            return fetch_use[static_cast<std::size_t>(a)] < fetch_use[static_cast<std::size_t>(b)];
        });
        struct Try { std::size_t k; std::uint32_t len; int n, slice; std::int64_t lb, ub, start; };
        Try best{};
        bool have = false, ok = false;
        bool best_dirty = false;
        auto search = [&](const MasterRec* fr, const std::pair<int, int>* ps) {
        best = Try{};
        have = ok = false;
        best_dirty = false;
        std::uint32_t cap = static_cast<std::uint32_t>(std::min(opt.chunk_bytes, kRefillVecs * kTextVecBytes)) - head;
        for (int shrink = 0; shrink < 4 && !ok; ++shrink, cap /= 2) {
            // items for this refill
            std::size_t k = P.next;
            while (k < P.items.size()) {
                if (k > P.next && P.items[k].t >= send) break;   // pieces never straddle a window edge
                const bool more = k + 1 < P.items.size();
                const std::uint64_t L = P.prefix[k + 1] - P.prefix[P.next] + (more ? kFetchReserve : 0);
                if (L > cap && k > P.next) break;
                ++k;
            }
            k = cut_at_time(P.items, P.next, k, false);
            const bool more = k < P.items.size();
            const std::uint32_t len = static_cast<std::uint32_t>(P.prefix[k] - P.prefix[P.next] + (more ? kFetchReserve : 0));
            const std::uint32_t room = len + head;
            const int n = std::max(static_cast<int>((room + kTextVecBytes - 1) / kTextVecBytes), ps ? pref_n : 0);
            if (n > kRefillVecs) continue;   // one item larger than a refill cannot happen (4 B), but be safe
            const int nch = static_cast<int>((room + kFetchBytesPerCycle - 1) / kFetchBytesPerCycle);
            // lower bound (room): chunk c lands at s + c; when it lands the IQ holds everything
            // fetched before plus chunks 0..c (16 B each), minus what has surely left
            std::int64_t s_space = INT64_MIN;
            for (int c = 0; c < nch; ++c) {
                const std::int64_t need = static_cast<std::int64_t>(fetched_before) + kFetchBytesPerCycle * (c + 1) - kIqBytes - fw_left;
                if (need <= 0) continue;
                const auto it = std::lower_bound(P.prefix.begin(), P.prefix.end(), static_cast<std::uint64_t>(need));
                if (it == P.prefix.end()) throw std::runtime_error("Ifetch: refill cannot fit in " + fp.iq_name(iq));
                const std::size_t j = static_cast<std::size_t>(it - P.prefix.begin());   // items [0, j) left
                if (j > 0) s_space = std::max(s_space, P.items[j - 1].t - c);
            }
            // upper bound (no underflow): each item's last byte is in chunk c, which must land before
            // the item leaves; bytes that may come ahead of it: the fetch way's own entries and the
            // MEM headroom
            const std::uint32_t extra = kFetchReserve + head;
            std::int64_t ub = INT64_MAX;
            for (std::size_t i = P.next; i < k; ++i) {
                const std::uint64_t o = P.prefix[i] - P.prefix[P.next] + extra;
                const std::int64_t c = std::min<std::int64_t>(static_cast<std::int64_t>((o + P.items[i].len - 1) / kFetchBytesPerCycle), nch - 1);
                ub = std::min(ub, P.items[i].t - 1 - c);
            }
            const std::int64_t lb = std::max({prev_free, s_space, sy, zlb});
            int tried = 0;
            const std::vector<int> only = fr ? std::vector<int>{fr->slice} : std::vector<int>{};
            for (int g : fr ? only : slices) {
                if (tried >= opt.candidates) break;
                if (iq_mem(g) == iq) continue;   // its own R way: the piece's indices would move
                int bank = 0, base = 0;
                if (fr) {
                    // a shared piece takes no words, but the byte check may still give it its own: the
                    // slice must have room for them
                    int b2 = 0, a2 = 0;
                    if (!cc.alloc_text(g, n, &b2, &a2, false)) { ++no_room; continue; }
                    bank = fr->bank;
                    base = fr->base;
                } else {
                    // new words leave a little room on the slice for pieces the byte check unshares later
                    int b2 = 0, a2 = 0;
                    if (!zb.empty() && !cc.alloc_text(g, n + kUnshareReserve, &b2, &a2, false)) { ++no_room; continue; }
                    if (!cc.alloc_text(g, n, &bank, &base, false)) { ++no_room; continue; }
                }
                // first vector at the earliest start s >= lb whose second vector can go at s + 20
                std::int64_t want = lb, start = -1, rt = 0;
                for (int it = 0; it < 64; ++it) {
                    Pipeline p0 = fetch_pipeline(iq, g, base, 1, want - sy);
                    if (fr) {   // the first instance's streams too: the Ifetch and the Read encode them
                        p0.edges[0].force_dir = fr->dir;
                        p0.edges[0].force_base = fr->sbase;
                    } else if (ps) {
                        p0.edges[0].force_dir = ps->first;
                        p0.edges[0].force_base = ps->second;
                    }
                    std::int64_t S0 = 0;
                    if (fr || ps) {   // the forced streams may not reach from this slice
                        try { S0 = sch.place(p0, false); } catch (const std::exception&) { break; }
                    } else S0 = sch.place(p0, false);
                    const std::int64_t s0 = S0 + p0.ops[1].phase + p0.ops[1].m0 + sy;
                    const std::int64_t r0 = S0 + p0.ops[0].phase + p0.ops[0].m0 + sy;
                    if (fr && s0 < seg_begin(sg) + fr->start_rel) {   // aim at the first instance's time
                        want += seg_begin(sg) + fr->start_rel - s0;
                        continue;
                    }
                    if (n > 1) {
                        Pipeline p1 = fetch_pipeline(iq, g, base + 1, 1, s0 + kIfetchRepeatGap - sy);
                        p1.edges[0].force_dir = p0.edges[0].trial_dir;   // the Repeat reads the Ifetch's own streams
                        p1.edges[0].force_base = p0.edges[0].trial_base;
                        const std::int64_t S1 = sch.place(p1, false);
                        const std::int64_t s1 = S1 + p1.ops[1].phase + p1.ops[1].m0 + sy;
                        const std::int64_t r1 = S1 + p1.ops[0].phase + p1.ops[0].m0 + sy;
                        if (s1 != s0 + kIfetchRepeatGap || r1 != r0 + kIfetchRepeatGap) {
                            want = std::max(s0 + 1, s1 - kIfetchRepeatGap);
                            continue;
                        }
                    }
                    if (r0 < zlb) {   // the text Read too must stay out of the window before
                        want = s0 + (zlb - r0);
                        continue;
                    }
                    start = s0;
                    rt = r0;
                    break;
                }
                if (start < 0) continue;
                IqPlan& R = plan[static_cast<std::size_t>(iq_mem(g))];
                if (!take(R, read_deltas(R, rt, n), false)) {
                    ++rejected;
                    continue;
                }
                ++tried;
                // An unshared refill's Read changes the text of the MEM IQ piece it lands in: prefer a piece
                // that is not shared, or that piece's own words must change too (and so on, back up the chain).
                bool dirty = false;
                if (!fr && !zb.empty()) {
                    std::size_t j = R.groups.size() - 1;
                    while (j > 0 && rt < R.groups[j].T) --j;
                    dirty = j > 0 && R.groups[j].share_g >= 0 && rt < R.groups[j].send;
                }
                const bool on_time = start <= ub, best_on_time = have && best.start <= best.ub;
                if (!have || (on_time && !best_on_time) ||
                    (on_time == best_on_time && (dirty != best_dirty ? !dirty : start < best.start))) {
                    best = Try{k, len, n, g, lb, ub, start};
                    best_dirty = dirty;
                    have = true;
                }
            }
            if (have && best.start <= best.ub && best.k == k) ok = true;
            else if (shrink + 1 < 4 && !fr) ++st->shrunk;
        }
        };
        // a later template instance takes its first instance's piece if everything lines up: the same
        // entries, start (relative to the window), length and MEM words
        bool shared = false;
        if (force) {
            search(force, nullptr);
            // A window's first piece may start at another time: instruction bytes do not encode time and its
            // Ifetch and Read are in the gap before the window. A later one must not: its text Read is inside
            // the window, in a MEM IQ piece that is itself shared.
            shared = have && ok && (nin == 0 || best.start - seg_begin(sg) == force->start_rel) && best.k - P.next == force->count &&
                     best.len == force->len && best.n == force->n;
        }
        if (!shared && pref) {
            search(nullptr, pref);
            if (!ok) pref = nullptr;
        }
        if (!shared && !pref) search(nullptr, nullptr);
        if (!shared && !ok && zlb > INT64_MIN / 4) {
            // late inside its segment: refill earlier, in another window. That window's text then has an
            // Ifetch the other instances lack, and the byte check gives its piece words of its own.
            const Try keep = best;
            const bool keep_have = have;
            zlb = INT64_MIN / 4;
            search(nullptr, nullptr);
            if (!ok) { best = keep; have = keep_have; ok = false; }
            else ++st->relaxed;
        }
        if (!have)
            throw std::runtime_error("Ifetch: no MEM slice can serve instruction text of IQ " + fp.iq_name(iq) + " (deadline " +
                                     std::to_string(deadline) + ", piece " + std::to_string(P.groups.size()) + "; so far " +
                                     std::to_string(no_room) + " slice tries had no free MEM, " + std::to_string(rejected) +
                                     " could not take the Read in their own IQ text)");
        if (!ok) ++st->late;
        // commit the best try: Ifetch (vector 0) and its Repeat (vector 1, 20 cycles later)
        int bank = 0, base = 0;
        if (shared) { bank = force->bank; base = force->base; }
        else cc.alloc_text(best.slice, best.n, &bank, &base, true);
        std::int64_t rt = 0;
        int fdir = -1, fbase = -1, fdir0 = -1, fbase0 = -1;
        if (shared) { fdir = force->dir; fbase = force->sbase; }
        else if (pref) { fdir = pref->first; fbase = pref->second; }
        for (int v = 0; v < best.n; ++v) {
            const std::int64_t s_v = best.start + static_cast<std::int64_t>(v) * kIfetchRepeatGap;
            Pipeline p = fetch_pipeline(iq, best.slice, base + v, 1, s_v - sy);
            p.edges[0].force_dir = fdir;
            p.edges[0].force_base = fbase;
            sch.place(p, true);
            fdir = p.edges[0].dir == Direction::East ? 0 : 1;
            fbase = p.edges[0].base;
            if (p.ops[1].start + sy != s_v) throw std::runtime_error("Ifetch: placement differs from its trial");
            if (v == 0) { rt = p.ops[0].start + sy; fdir0 = fdir; fbase0 = fbase; }
            else if (p.ops[0].start + sy != rt + kIfetchRepeatGap) throw std::runtime_error("Ifetch: text Read spacing differs from its trial");
        }
        IqPlan& R = plan[static_cast<std::size_t>(iq_mem(best.slice))];
        const std::int64_t r_due = R.next_T();
        if (!take(R, read_deltas(R, rt, best.n), true)) throw std::runtime_error("Ifetch: text Read no longer fits its IQ");
        if (R.next_T() < r_due) pq.push({R.next_T(), iq_mem(best.slice)});   // its next refill is due earlier now
        R.r_empty = false;
        R.rend = std::max(R.rend, rt + static_cast<std::int64_t>(best.n - 1) * kIfetchRepeatGap + 1);
        Group g;
        g.T = P.items[P.next].t;
        g.len = best.len;
        g.cap = static_cast<std::uint32_t>(best.n * kTextVecBytes);
        g.limit = best.len + head;
        g.extra = kFetchReserve + head;
        g.n = best.n;
        g.slice = best.slice;
        g.bank = bank;
        g.base = base;
        g.start = best.start;
        g.end = best.start + static_cast<std::int64_t>(best.n) * kChunksPerVec - 1;
        g.seg = sg;
        g.share_g = shared ? force->gidx : -1;
        g.rt = rt;
        g.send = send;
        g.nin = nin;
        g.rsv = best.k < P.items.size();
        if (shared) ++st->shared;
        if (tid >= 0)
            refs[{iq, tid}][1].recs.push_back(MasterRec{best.start - seg_begin(sg), best.slice, bank, base, best.n,
                                                        shared ? force->gidx : static_cast<int>(P.groups.size()), best.len, best.k - P.next, fdir0, fbase0});
        if (after_win) post_ref[{iq, ptid}] = Post{wprev, fdir0, fbase0, best.n};
        st->min_slack = std::min(st->min_slack, best.ub - best.start);
        {   // kFetchReserve covers two NOPs before this Ifetch (more if fetch_reserve > 11); a longer idle gap splits into more (16-bit N)
            const Group& pg = P.groups.back();
            const std::int64_t prev_end = P.groups.size() > 1 ? pg.start + static_cast<std::int64_t>(pg.n - 1) * kIfetchRepeatGap + 1 : 0;
            const std::int64_t nops = (std::max<std::int64_t>(best.start - prev_end, 0) + 65534) / 65535;
            const std::int64_t covered = 2 + static_cast<std::int64_t>(kFetchReserve - kFetchReserveMin);
            if (nops > covered) {
                P.groups.back().len += static_cast<std::uint32_t>(nops - covered);
                if (P.groups.back().len > P.groups.back().cap)
                    throw std::runtime_error("Ifetch: no room for the NOPs of a long idle gap on " + fp.iq_name(iq) +
                                             " (raise IfetchOptions::fetch_reserve)");
            }
        }
        P.groups.push_back(g);
        P.next = best.k;
        fetch_use[static_cast<std::size_t>(best.slice)]++;
        ++st->ifetches;
        st->ifetch_vectors += static_cast<std::uint64_t>(best.n);
        st->read_port_cycles += static_cast<std::uint64_t>(best.n);
        st->stream_cycles += static_cast<std::uint64_t>(best.n) *
                             static_cast<std::uint64_t>(std::abs(fp.mem_pos[static_cast<std::size_t>(best.slice)] - ipos) + 1);
        if (P.next < P.items.size()) pq.push({P.items[P.next].t, iq});
    }
    st->rejected = rejected;

    // ---- final program: assign every entry to its piece by leave time, build the text ----
    prog = sch.emit();
    // The scheduler placed each refill's two vectors as two Ifetches 20 cycles apart: encode them
    // as Ifetch + Repeat 1 (d = 20), and retag the second text Read as repeat 1 of the first.
    for (int iq = 0; iq < kNumIQs; ++iq) {
        auto& es = prog.iqs[static_cast<std::size_t>(iq)].ways[static_cast<std::size_t>(iq_fetch_way(iq))];
        const IqPlan& PL = plan[static_cast<std::size_t>(iq)];
        std::vector<QEntry> out;
        std::size_t g = 1;
        for (std::size_t k = 0; k < es.size(); ++k) {
            if (es[k].kind != QEntry::Ins) { out.push_back(es[k]); continue; }
            if (g >= PL.groups.size()) throw std::runtime_error("Ifetch: fetch way has more Ifetches than planned");
            const Group& G = PL.groups[g++];
            out.push_back(es[k]);
            if (G.n == 1) continue;
            if (k + 2 >= es.size() || es[k + 1].kind != QEntry::Nop || es[k + 1].n != kIfetchRepeatGap - 1 || es[k + 2].kind != QEntry::Ins)
                throw std::runtime_error("Ifetch: refill vectors of " + fp.iq_name(iq) + " are not 20 cycles apart");
            const SimInstr& v0 = es[k].ins;
            const SimInstr& v1 = es[k + 2].ins;
            bool found = false;
            for (QEntry& e : prog.iqs[static_cast<std::size_t>(iq_mem(G.slice))].ways[0])
                if (e.kind == QEntry::Ins && e.ins.in.opcode == Opcode::MemRead && e.ins.out_edge == v1.in_edge[0] &&
                    e.ins.out_idx0 == v1.in_idx0[0]) {
                    e.ins.out_edge = v0.in_edge[0];
                    e.ins.out_idx0 = v0.in_idx0[0] + 1;
                    found = true;
                    break;
                }
            if (!found) throw std::runtime_error("Ifetch: second text Read not found");
            QEntry r;
            r.kind = QEntry::Rep;
            r.n = 1;
            r.d = kIfetchRepeatGap;
            out.push_back(r);
            k += 2;
        }
        es.swap(out);
    }
    // text of every IQ: entries to pieces by leave time; goff[iq][g] = first byte of piece g
    std::vector<std::vector<std::uint32_t>> goffs(kNumIQs);
    auto build_text = [&](int iq) {
        IqPlan& PL = plan[static_cast<std::size_t>(iq)];
        IQProgram& P = prog.iqs[static_cast<std::size_t>(iq)];
        P.text.clear();
        const int fw = iq_fetch_way(iq);
        const std::size_t ng = PL.groups.size();
        std::vector<std::vector<Item>> members(ng);
        const auto comp = items_of(P);
        if (comp.empty() && P.ways[static_cast<std::size_t>(fw)].empty()) return false;
        for (const Item& it : comp) {
            std::size_t gi = ng - 1;
            while (gi > 0 && it.t < PL.groups[gi].T) --gi;
            members[gi].push_back(it);
        }
        // fetch way: NOPs before Ifetch g, Ifetch g and its Repeat go with group g-1
        {
            std::int64_t t = 0, last = -1;
            std::size_t seen = 0;
            const auto& es = P.ways[static_cast<std::size_t>(fw)];
            for (std::size_t k = 0; k < es.size(); ++k) {
                const QEntry& e = es[k];
                Item it{fw, k, 0, entry_bytes(e)};
                std::size_t grp;
                if (e.kind == QEntry::Nop) { it.t = t; t += e.n; grp = seen; }
                else if (e.kind == QEntry::Ins) { it.t = t; last = t; t = t + 1; grp = seen; ++seen; }
                else { it.t = last + e.d; last += static_cast<std::int64_t>(e.n) * e.d; t = last + 1; grp = seen - 1; }
                if (grp >= ng) throw std::runtime_error("Ifetch: fetch way has more Ifetches than planned");
                members[grp].push_back(it);
            }
            if (seen != ng - 1) throw std::runtime_error("Ifetch: fetch way Ifetch count mismatch");
        }
        std::vector<std::uint32_t>& goff = goffs[static_cast<std::size_t>(iq)];
        goff.assign(ng + 1, 0);
        for (std::size_t gi = 0; gi < ng; ++gi) {
            auto& m = members[gi];
            std::stable_sort(m.begin(), m.end(), [](const Item& a, const Item& b) { return a.t < b.t; });
            goff[gi] = static_cast<std::uint32_t>(P.text.size());
            for (const Item& it : m) {
                QEntry& e = P.ways[static_cast<std::size_t>(it.way)][it.idx];
                e.byte_off = static_cast<std::uint32_t>(P.text.size());
                e.byte_len = it.len;
                encode(e, &P.text);
            }
            const std::uint32_t got = static_cast<std::uint32_t>(P.text.size()) - goff[gi];
            if (got > PL.groups[gi].len || got > PL.groups[gi].cap)
                throw std::runtime_error("Ifetch: piece " + std::to_string(gi) + " of " + fp.iq_name(iq) + " holds " +
                                         std::to_string(got) + " B, planned " + std::to_string(PL.groups[gi].len) + " B");
        }
        goff[ng] = static_cast<std::uint32_t>(P.text.size());
        P.preload = goff[1];
        P.capacity = kIqBytes;
        std::size_t g = 1;
        for (QEntry& e : P.ways[static_cast<std::size_t>(fw)]) {
            if (e.kind != QEntry::Ins) continue;
            e.ins.text_off = goff[g];
            e.ins.text_len = goff[g + 1] - goff[g];
            ++g;
        }
        return true;
    };
    // A shared piece must hold the same bytes as the piece whose MEM words it fetches. If not (the
    // pieces it was planned from differ after all), it gets words of its own on the same slice, and its
    // text Read's address changes, which changes the reading MEM IQ's text: repeat until nothing moves.
    std::vector<std::array<int, 3>> full;   // differing shared pieces with no MEM left on their slice
    for (int round = 0;; ++round) {
        for (int iq = 0; iq < kNumIQs; ++iq) build_text(iq);
        bool moved = false;
        for (int iq = 0; iq < kNumIQs; ++iq) {
            IqPlan& PL = plan[static_cast<std::size_t>(iq)];
            IQProgram& P = prog.iqs[static_cast<std::size_t>(iq)];
            const auto& goff = goffs[static_cast<std::size_t>(iq)];
            for (std::size_t gi = 1; gi < PL.groups.size(); ++gi) {
                Group& G = PL.groups[gi];
                if (G.share_g < 0) continue;
                const std::size_t mg = static_cast<std::size_t>(G.share_g);
                const bool same = goff[gi + 1] - goff[gi] == goff[mg + 1] - goff[mg] &&
                                  std::equal(P.text.begin() + goff[gi], P.text.begin() + goff[gi + 1], P.text.begin() + goff[mg]);
                if (same) continue;
                int bank = 0, base = 0;
                // The same bank: the scheduler checked the text Read's bank conflicts for the old words. Or the
                // other bank, if it has no write in the Read cycles (the Read then counts there).
                if (!cc.alloc_text(G.slice, G.n, &bank, &base, true, G.bank)) {
                    const int ob = 1 - G.bank;
                    bool free = true;
                    for (int v = 0; v < G.n; ++v) free = free && sch.read_bank_free(G.slice, ob, G.rt - sy + static_cast<std::int64_t>(v) * kIfetchRepeatGap);
                    if (!free || !cc.alloc_text(G.slice, G.n, &bank, &base, true, ob)) {
                        full.push_back({iq, G.seg, G.nin});
                        continue;
                    }
                    for (int v = 0; v < G.n; ++v) sch.add_read(G.slice, ob, G.rt - sy + static_cast<std::int64_t>(v) * kIfetchRepeatGap);
                }
                // its text Reads: vector v is read at rt + 20 v from word base + v of the MEM IQ's R way
                // (an Ins each, or a Repeat of the first, which steps the address itself)
                bool found = false;
                {
                    std::int64_t t = 0, last = -1;
                    for (QEntry& e : prog.iqs[static_cast<std::size_t>(iq_mem(G.slice))].ways[0]) {
                        if (e.kind == QEntry::Nop) { t += e.n; continue; }
                        if (e.kind != QEntry::Ins) {   // a Repeat follows its Ins (patched there)
                            last += static_cast<std::int64_t>(e.n) * e.d;
                            t = last + 1;
                            continue;
                        }
                        last = t;
                        const std::int64_t d = t - G.rt;
                        if (e.ins.in.opcode == Opcode::MemRead && d >= 0 && d % kIfetchRepeatGap == 0 && d / kIfetchRepeatGap < G.n &&
                            e.ins.in.address == static_cast<std::uint16_t>(G.base + d / kIfetchRepeatGap)) {
                            e.ins.in.address = static_cast<std::uint16_t>(base + d / kIfetchRepeatGap);
                            if (d == 0) found = true;
                        }
                        t += 1;
                    }
                }
                if (!found) throw std::runtime_error("Ifetch: text Read of a shared piece not found");
                G.share_g = -1;
                G.bank = bank;
                G.base = base;
                --st->shared;
                ++st->unshared;
                moved = true;
            }
        }
        if (!full.empty()) throw UnshareFull(full);
        if (!moved) break;
        if (round > 50) throw std::runtime_error("Ifetch: unsharing does not settle");
    }
    for (int iq = 0; iq < kNumIQs; ++iq) {
        IqPlan& PL = plan[static_cast<std::size_t>(iq)];
        IQProgram& P = prog.iqs[static_cast<std::size_t>(iq)];
        const std::size_t ng = PL.groups.size();
        if (goffs[static_cast<std::size_t>(iq)].empty()) continue;
        const auto& goff = goffs[static_cast<std::size_t>(iq)];
        // the text words in MEM (a shared piece's words were written by the piece it shares)
        for (std::size_t g = 1; g < ng; ++g) {
            const Group& G = PL.groups[g];
            if (G.share_g >= 0) continue;
            for (int w = 0; w < G.n; ++w) {
                Vector v{};
                for (int l = 0; l < kTextVecBytes; ++l) {
                    const std::uint32_t b = goff[g] + static_cast<std::uint32_t>(w * kTextVecBytes + l);
                    if (b < goff[g + 1]) v[static_cast<std::size_t>(l)] = P.text[b];
                }
                sim.mem(G.slice)[static_cast<std::size_t>(G.base + w)] = v;
            }
            st->text_words += static_cast<std::uint64_t>(G.n);
        }
        st->program_bytes[static_cast<std::size_t>(iq)] = static_cast<std::uint32_t>(P.text.size());
        st->text_bytes += P.text.size();
        st->preload_bytes += P.preload;
        st->fetched_bytes += P.text.size() - P.preload;
        ++st->iqs_used;
        if (ng > 1) ++st->iqs_fetching;
    }
    return prog;
}

}  // namespace comp
}  // namespace lpu
