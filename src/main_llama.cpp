// main_llama.cpp - toy Llama prefill: build, calibrate, compile, simulate, compare with the golden
// reference bit for bit, and print the timing breakdown: per stage its cycles, its instruction
// issues per unit, and the depth of its longest instruction chain split into unit latency and wire
// hops (StageStat in llama.h).
//   llama [--layers N] [--seed S] [--tokens S] [--latency csv] [--lat name=d_func] [--sxm-hops n] [--csv stages.csv] [--activity act.csv]
//         [--softmax sxm|mxm|none] [--ref weights.bin] [--logits-out logits.bin]
// --ref runs the weights and prompt exported from the PyTorch reference (scripts/llama_ref_check.py)
// instead of the built-in random network; --logits-out writes the simulator's int32 logits and the
// fp32 run's logits ([64][vocab] each) for that script to compare.
// --tokens runs a different prompt seed than the one used for calibration.
// --softmax picks how the softmax gets its per-head maximum: sxm (default) = SXM lane shifts + Select,
// exact; mxm = no SXM, a second score pass on a Q tile and a max on a 1/4 grid; none = no maximum,
// scores clipped at 8 (the baseline both are measured against).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "ifetch.h"
#include "llama.h"

using namespace lpu;
using namespace lpu::sim;
using namespace lpu::llama;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int layers = 2, seed = 1, tok = -1;
    bool brk = false;   // --break: flip one bit of every word in one weight slice; must end in MISMATCH
    Softmax smax = Softmax::Sxm;
    std::string csv = "../planning/instruction-timing-table.csv", out, act_csv, ref, logits_out;
    int hops = -1;
    std::vector<std::pair<std::string, int>> over;
    for (int i = 1; i < argc; ++i) {
        auto val = [&](const char* f) { return !std::strcmp(argv[i], f) && i + 1 < argc; };
        if (val("--layers")) layers = std::atoi(argv[++i]);
        else if (val("--seed")) seed = std::atoi(argv[++i]);
        else if (val("--tokens")) tok = std::atoi(argv[++i]);
        else if (val("--latency")) csv = argv[++i];
        else if (!std::strcmp(argv[i], "--break")) brk = true;
        else if (val("--softmax")) {
            const std::string m = argv[++i];
            if (m == "sxm") smax = Softmax::Sxm;
            else if (m == "mxm") smax = Softmax::Mxm;
            else if (m == "none") smax = Softmax::None;
            else { std::fprintf(stderr, "--softmax wants sxm, mxm or none\n"); return 2; }
        }
        else if (val("--activity")) act_csv = argv[++i];
        else if (val("--sxm-hops")) hops = std::atoi(argv[++i]);
        else if (val("--csv")) out = argv[++i];
        else if (val("--ref")) ref = argv[++i];
        else if (val("--logits-out")) logits_out = argv[++i];
        else if (val("--lat")) {
            const std::string v = argv[++i];
            const auto eq = v.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "--lat wants name=value\n"); return 2; }
            over.emplace_back(v.substr(0, eq), std::atoi(v.c_str() + eq + 1));
        } else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    try {
        std::vector<int> tokens;
        Net net = ref.empty() ? build(layers, static_cast<unsigned>(seed)) : load_ref(ref, &tokens);
        layers = static_cast<int>(net.layers.size());
        net.softmax = smax;
        if (ref.empty()) tokens = random_tokens(static_cast<unsigned>(seed) + 50);
        Golden gold = golden(net, tokens, true);
        if (tok >= 0 && ref.empty()) {
            tokens = random_tokens(static_cast<unsigned>(tok));
            gold = golden(net, tokens, false);
        }
        std::printf("golden: logit cosine vs fp32 %.4f, top-1 agreement %.3f\n", gold.fp_cosine, gold.fp_top1);
        const Floorplan fp = hops >= 0 ? Floorplan(hops) : Floorplan();
        LatencyTable lat;
        lat.load_csv(csv, nullptr);
        for (auto& [n, d] : over) {
            Lat* L = lat.find(n);
            if (!L) { std::fprintf(stderr, "--lat: unknown latency %s\n", n.c_str()); return 2; }
            L->d_func = d;
        }
        sched::Scheduler sch(fp, lat);
        Simulator sim(fp, lat);
        LlamaCompiler cc(net, sim, sch, fp);
        cc.compile(tokens);
        comp::IfetchStats ist;
        const Program prog = comp::build_program(cc, sch, sim, fp, comp::IfetchOptions{}, &ist);
        if (brk)
            for (int a = 1; a < 200; ++a) sim.mem(28)[static_cast<std::size_t>(a)][7] ^= 4;
        sim.run(prog);
        const std::int64_t cycles = sim.last_cycle + 1 + lat.stagger;
        int checked = 0;
        const std::string bad = cc.compare(gold, sim, &checked);
        const std::size_t wrong = cc.wrong_logits(gold, sim);
        // adds = cycles by which the stage moves the end of the program (stages overlap, so spans
        // do not add up to the total; these do).
        std::vector<std::int64_t> adds;
        std::int64_t frontier = 0;
        for (const auto& s : cc.stages) {
            adds.push_back(std::max<std::int64_t>(0, s.last - frontier));
            frontier = std::max(frontier, s.last);
        }
        std::printf("%-13s %6s %6s %5s %5s | %5s %5s %5s %5s %5s %3s | %5s = %4s %4s %4s %4s %4s\n", "stage", "first", "last", "span", "adds",
                    "ABC", "VXM", "SXM", "read", "write", "LW", "depth", "MEM", "VXM", "MXM", "SXM", "wire");
        for (std::size_t i = 0; i < cc.stages.size(); ++i) {
            const auto& s = cc.stages[i];
            std::printf("%-13s %6lld %6lld %5lld %5lld | %5llu %5llu %5llu %5llu %5llu %3llu | %5d = %4d %4d %4d %4d %4d\n", s.name.c_str(),
                        static_cast<long long>(s.first), static_cast<long long>(s.last), static_cast<long long>(s.last - s.first),
                        static_cast<long long>(adds[i]), static_cast<unsigned long long>(s.abc), static_cast<unsigned long long>(s.vxm),
                        static_cast<unsigned long long>(s.sxm), static_cast<unsigned long long>(s.mem_read),
                        static_cast<unsigned long long>(s.mem_write), static_cast<unsigned long long>(s.lw), s.depth, s.depth_mem,
                        s.depth_vxm, s.depth_mxm, s.depth_sxm, s.depth_wire);
        }
        std::printf("llama %d layers, %d tokens: %lld cycles, %llu ABC, %llu instructions, %llu violations, %llu underflows, %llu overflows\n",
                    layers, kT, static_cast<long long>(cycles), static_cast<unsigned long long>(sim.abc_issued),
                    static_cast<unsigned long long>(sim.issued), static_cast<unsigned long long>(sim.violations),
                    static_cast<unsigned long long>(sim.underflows), static_cast<unsigned long long>(sim.overflows));
        for (std::size_t i = 0; i < sim.violation_log.size() && i < 5; ++i) std::printf("  violation: %s\n", sim.violation_log[i].c_str());
        std::printf("MEM words: weights %llu, constants %llu, runtime %llu, text %llu (%d Ifetches, %d late)\n",
                    static_cast<unsigned long long>(cc.weight_words), static_cast<unsigned long long>(cc.aux_words),
                    static_cast<unsigned long long>(cc.runtime_words), static_cast<unsigned long long>(cc.text_words), ist.ifetches, ist.late);
        std::printf("intermediates: %d checked, wrong: %s\n", checked, bad.empty() ? "none" : bad.c_str());
        const bool ok = bad.empty() && wrong == 0 && sim.violations == 0 && sim.underflows == 0 && sim.overflows == 0;
        std::printf("logits: %zu of %d differ -> %s\n", wrong, kT * net.vocab, ok ? "BIT-EXACT" : "MISMATCH");
        if (!logits_out.empty()) {   // int32 logits as the simulator left them in MEM, then the fp32 run's
            std::ofstream f(logits_out, std::ios::binary);
            const std::vector<std::int32_t> sim_logits = cc.read_logits(sim);
            f.write(reinterpret_cast<const char*>(sim_logits.data()), static_cast<std::streamsize>(sim_logits.size() * 4));
            f.write(reinterpret_cast<const char*>(gold.fp_logits.data()), static_cast<std::streamsize>(gold.fp_logits.size() * 4));
        }
        if (!out.empty()) {
            std::ofstream f(out);
            f << "stage,first,last,span,adds,abc,vxm,sxm,mem_read,mem_write,lw,vectors,depth,depth_mem,depth_vxm,depth_mxm,depth_sxm,depth_wire\n";
            for (std::size_t i = 0; i < cc.stages.size(); ++i) {
                const auto& s = cc.stages[i];
                f << '"' << s.name << "\"," << s.first << ',' << s.last << ',' << s.last - s.first << ',' << adds[i] << ',' << s.abc << ','
                  << s.vxm << ',' << s.sxm << ',' << s.mem_read << ',' << s.mem_write << ',' << s.lw << ',' << s.vectors << ',' << s.depth
                  << ',' << s.depth_mem << ',' << s.depth_vxm << ',' << s.depth_mxm << ',' << s.depth_sxm << ',' << s.depth_wire << '\n';
            }
        }
        if (!act_csv.empty()) {   // program cycles: the Sync preamble is cut off, like the stage times
            std::ofstream f(act_csv);
            f << "cycle,mxm_abc,vxm,sxm\n";
            auto get = [](const std::vector<std::uint8_t>& v, std::int64_t c) {
                return c < static_cast<std::int64_t>(v.size()) ? int(v[static_cast<std::size_t>(c)]) : 0;
            };
            for (std::int64_t c = lat.sync_cycles; c <= sim.last_cycle; ++c)
                f << c - lat.sync_cycles << ',' << get(sim.act.abc, c) << ',' << get(sim.act.vxm, c) << ',' << get(sim.act.sxm, c) << '\n';
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
}
