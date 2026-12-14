// main_smollm.cpp - one SmolLM-135M decode token at position C (a random KV cache of C tokens),
// compiled into one program, simulated, and compared bit for bit with the golden model
// (smollm_model.h). Prints the cycles per token and the per-operator breakdown summed over layers.
//   smollm [--layers N] [--ctx C] [--seed S] [--token T] [--latency csv] [--no-reuse] [--csv ops.csv] [--break] [--no-argmax]
//   smollm --prefill N [--chunk tc] [--reg W] ...   prefill (TTFT) of an N-token prompt from an empty cache,
//          tc tokens per pass (tc divides 320, default 64); the time to the last token's logits
// --break changes one row of weights of the golden model after the chip's MEM image is built, so the run must
// end in MISMATCH (a check of the check).
// The program ends with the on-chip argmax (the next token, checked against the golden logits' first
// largest index); the decode time and the TTFT run to the cycle the token is written. --no-argmax ends
// the program at the logits, as before.
// --tie 1 / --tie 2 (a check of the argmax's tie rule): the embedding row of the winning token w is copied to
// other vocab rows, so their logits equal the largest exactly. 1: rows w - 320 (same lane, an earlier slab),
// w + 1 and 49151 (the last real lane), so the first, w - 320, must win; 2: rows w + 1, w + 320 and 49151, so w
// must still win. (Every other row is unchanged, and only the input tokens' rows feed the layers.)
// Real weights: --weights FILE (scripts/smollm_export.py) --prompt "id,id,..." (token ids, scripts/smollm_real.py
// tokenizes). Decode: the KV cache is the golden prefill's k' and v of all prompt tokens but the last, which is then
// decoded at position C = (prompt length - 1); with --prefill the whole prompt is the prefill (any N). The scale
// constants are calibrated on the whole prompt. --gen K continues K more tokens greedily on the golden model (host only),
// --dump-logits FILE writes the 49,280 int32 logits the chip computed.
// --no-reuse gives every activation its own MEM words (so every layer's intermediates can be
// checked after the run); the default reuses the activation words of layer l - 2.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>

#include "ifetch.h"
#include "smollm.h"

using namespace lpu;
using namespace lpu::sim;
using namespace lpu::smol;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int layers = kLayers, ctx = 63, seed = 1, token = -1, prefill = 0, chunk = 64, reg = 0, tie = 0;
    bool reuse = true, brk = false, amax = true;
    std::string csv = "../planning/instruction-timing-table.csv", out, wfile, pstr, dump;
    int gen = 0;
    for (int i = 1; i < argc; ++i) {
        auto val = [&](const char* f) { return !std::strcmp(argv[i], f) && i + 1 < argc; };
        if (val("--layers")) layers = std::atoi(argv[++i]);
        else if (val("--ctx")) ctx = std::atoi(argv[++i]);
        else if (val("--seed")) seed = std::atoi(argv[++i]);
        else if (val("--token")) token = std::atoi(argv[++i]);
        else if (val("--prefill")) prefill = std::atoi(argv[++i]);
        else if (val("--chunk")) chunk = std::atoi(argv[++i]);
        else if (val("--reg")) reg = std::atoi(argv[++i]);
        else if (val("--tie")) tie = std::atoi(argv[++i]);
        else if (val("--weights")) wfile = argv[++i];
        else if (val("--prompt")) pstr = argv[++i];
        else if (val("--gen")) gen = std::atoi(argv[++i]);
        else if (val("--dump-logits")) dump = argv[++i];
        else if (val("--latency")) csv = argv[++i];
        else if (val("--csv")) out = argv[++i];
        else if (!std::strcmp(argv[i], "--no-reuse")) reuse = false;
        else if (!std::strcmp(argv[i], "--break")) brk = true;
        else if (!std::strcmp(argv[i], "--no-argmax")) amax = false;
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (token < 0) token = (seed * 7919) % kVocab;
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
    try {
        auto t0 = clk::now();
        std::vector<int> ids;   // real prompt
        for (std::size_t a = 0; a < pstr.size();) {
            std::size_t b = pstr.find(',', a);
            if (b == std::string::npos) b = pstr.size();
            if (b > a) ids.push_back(std::atoi(pstr.substr(a, b - a).c_str()));
            a = b + 1;
        }
        const bool real = !wfile.empty();
        if (real && ids.empty()) throw std::runtime_error("--weights needs --prompt id,id,...");
        if (real && prefill > 0) prefill = static_cast<int>(ids.size());
        if (real && prefill == 0 && ids.size() < 2) throw std::runtime_error("decode with real weights needs a prompt of 2 or more tokens");
        if (prefill > 0) ctx = 0;
        if (real && prefill == 0) ctx = static_cast<int>(ids.size()) - 1;
        Net net = real ? load(wfile, layers) : build(layers, ctx, static_cast<unsigned>(seed));
        std::vector<int> prompt;
        if (real && prefill > 0) prompt = ids;
        else for (int t = 0; t < prefill; ++t) prompt.push_back(static_cast<int>((static_cast<long long>(seed) * 7919 + t * 104729LL) % kVocab));
        const int keep_from = reuse ? layers - 1 : 0;
        Golden gold;
        PrefillGolden pgold;
        if (real && prefill == 0) {   // the prompt but its last token is the KV cache; the last token is decoded
            token = ids.back();
            // calibrated on the whole prompt (as --prefill is); causal attention leaves the earlier tokens' k' and v as
            // a prefill of them alone would give, so they are the cache, and the last token is decoded against it
            const PrefillGolden pre = golden_prefill(net, ids, true, layers);
            set_cache(net, pre, ctx);
            gold = golden(net, token, false);
            std::printf("golden: real SmolLM-135M, %d layers, KV cache = prefill of %d prompt tokens, decoding token %d (%.1f s)\n",
                        layers, ctx, token, secs(t0));
        } else if (prefill > 0) {
            pgold = golden_prefill(net, prompt, true, keep_from);
            std::printf("golden: %d layers, prefill of %d tokens (%.1f s)\n", layers, prefill, secs(t0));
        } else {
            gold = golden(net, token, true);
            std::printf("golden: %d layers, context %d, token %d (%.1f s)\n", layers, ctx, token, secs(t0));
        }
        if (tie) {
            const std::vector<std::int32_t>& gl = prefill > 0 ? pgold.logits : gold.logits;
            const int w = static_cast<int>(std::max_element(gl.begin(), gl.begin() + kVocab) - gl.begin());
            std::vector<int> rows = tie == 1 ? std::vector<int>{w - kLanes, w + 1, kVocab - 1} : std::vector<int>{w + 1, w + kLanes, kVocab - 1};
            for (int r : rows) {
                const bool input = r == token || std::find(prompt.begin(), prompt.end(), r) != prompt.end();
                if (r < 0 || r >= kVocab || r == w || input) continue;
                std::copy_n(net.embed.begin() + static_cast<long>(w) * kDp, kDp, net.embed.begin() + static_cast<long>(r) * kDp);
            }
            if (prefill > 0) pgold = golden_prefill(net, prompt, false, keep_from);
            else gold = golden(net, token, false);
            std::printf("tie %d: winner %d copied to rows", tie, w);
            for (int r : rows) std::printf(" %d", r);
            std::printf("\n");
        }
        const Floorplan fp;
        LatencyTable lat;
        lat.load_csv(csv, nullptr);
        // The Ifetch planner reserves bytes for two NOPs before each refill; a prefill program runs for
        // millions of cycles, and if an IQ idles longer than 2 x 65535 cycles the plan is redone with more.
        std::unique_ptr<sched::Scheduler> schp;
        std::unique_ptr<Simulator> simp;
        std::unique_ptr<SmolCompiler> ccp;
        comp::IfetchOptions iopt;
        comp::IfetchStats ist;
        Program prog;
        t0 = clk::now();
        for (;;) {
            schp = std::make_unique<sched::Scheduler>(fp, lat);
            simp = std::make_unique<Simulator>(fp, lat);
            ccp = std::make_unique<SmolCompiler>(net, *simp, *schp, fp, reuse);
            ccp->argmax = amax;
            if (prefill > 0) ccp->compile_prefill(prompt, chunk, reg);
            else ccp->compile(token);
            try {
                prog = comp::build_program(*ccp, *schp, *simp, fp, iopt, &ist);
                break;
            } catch (const std::exception& e) {
                if (!std::strstr(e.what(), "long idle gap") || iopt.fetch_reserve >= 16) throw;
                ++iopt.fetch_reserve;
            }
        }
        sched::Scheduler& sch = *schp;
        Simulator& sim = *simp;
        SmolCompiler& cc = *ccp;
        (void)sch;
        if (iopt.fetch_reserve > 11) std::printf("Ifetch: planned again with %d reserve bytes per refill (long idle gaps)\n", iopt.fetch_reserve);
        std::printf("compiled in %.1f s\n", secs(t0));
        if (brk) {
            for (int i = 0; i < kDm; ++i)   // row 0 of layer 0's Wq: bit 4 of every weight
                net.layers[0].wq[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(net.layers[0].wq[static_cast<std::size_t>(i)] ^ 16);
            if (prefill > 0) pgold = golden_prefill(net, prompt, false, keep_from);
            else gold = golden(net, token, false);
        }
        t0 = clk::now();
        sim.run(prog);
        std::printf("simulated in %.1f s\n", secs(t0));
        const std::int64_t cycles = sim.last_cycle + 1 + lat.stagger;
        int checked = 0;
        const std::string bad = prefill > 0 ? cc.compare_prefill(pgold, sim, &checked) : cc.compare(gold, sim, &checked);
        const std::size_t wrong = prefill > 0 ? cc.wrong_logits(pgold.logits, sim) : cc.wrong_logits(gold, sim);
        // the next token: the first index of the largest real logit (the padding lanes are not tokens)
        const std::vector<std::int32_t>& gl = prefill > 0 ? pgold.logits : gold.logits;
        const int want_tok = static_cast<int>(std::max_element(gl.begin(), gl.begin() + kVocab) - gl.begin());
        const int got_tok = amax ? cc.read_token(sim) : want_tok;
        const std::int64_t tend = amax ? cc.token_end : cc.logits_end;
        if (!dump.empty()) {
            std::vector<std::int32_t> lg(kVocabP);
            for (int i = 0; i < kVocabP; ++i) lg[static_cast<std::size_t>(i)] = gl[static_cast<std::size_t>(i)];
            if (wrong == 0) {   // bit-exact, so the golden logits are the chip's
                std::ofstream df(dump, std::ios::binary);
                df.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * 4));
            }
        }
        if (real && gen > 0) {   // greedy continuation on the golden model (host), recalibrated each step (after the chip check)
            std::vector<int> seq = ids;
            seq.push_back(want_tok);
            std::printf("golden continuation:");
            for (int g = 0; g < gen; ++g) {
                const PrefillGolden pg = golden_prefill(net, seq, true, layers);   // recalibrated on the longer sequence
                seq.push_back(static_cast<int>(std::max_element(pg.logits.begin(), pg.logits.begin() + kVocab) - pg.logits.begin()));
                std::printf(" %d", seq.back());
            }
            std::printf("\n");
        }

        // per operator, summed over layers. adds = cycles by which the operator's stages move the end
        // of the program (stages overlap, so spans do not add up; adds do).
        struct Agg { double adds = 0, span = 0, abc = 0, vxm = 0, sxm = 0, rd = 0, wr = 0, lw = 0; int n = 0, depth = 0; };
        std::vector<std::string> order;
        std::map<std::string, Agg> agg;
        std::int64_t frontier = 0;
        for (const auto& s : cc.stages) {
            const double add = static_cast<double>(std::max<std::int64_t>(0, s.last - frontier));
            frontier = std::max(frontier, s.last);
            if (!agg.count(s.name)) order.push_back(s.name);
            Agg& a = agg[s.name];
            a.adds += add;
            a.span += static_cast<double>(s.last - s.first);
            a.abc += s.abc; a.vxm += s.vxm; a.sxm += s.sxm; a.rd += s.mem_read; a.wr += s.mem_write; a.lw += s.lw;
            a.n++;
            a.depth = std::max(a.depth, s.depth);
        }
        std::printf("%-12s %8s %6s %8s | %7s %7s %6s %7s %7s %5s | %5s\n", "operator", "adds", "share", "span", "ABC", "VXM", "SXM",
                    "read", "write", "LW", "depth");
        double tot = 0;
        for (const auto& n : order) tot += agg[n].adds;
        for (const auto& n : order) {
            const Agg& a = agg[n];
            std::printf("%-12s %8.0f %5.1f%% %8.0f | %7.0f %7.0f %6.0f %7.0f %7.0f %5.0f | %5d\n", n.c_str(), a.adds, 100 * a.adds / tot,
                        a.span, a.abc, a.vxm, a.sxm, a.rd, a.wr, a.lw, a.depth);
        }
        std::printf("%-12s %8.0f\n", "total", tot);
        if (!out.empty()) {
            std::ofstream f(out);
            f << "operator,adds,span,abc,vxm,sxm,mem_read,mem_write,lw,stages,depth\n";
            for (const auto& n : order) {
                const Agg& a = agg[n];
                f << '"' << n << "\"," << a.adds << ',' << a.span << ',' << a.abc << ',' << a.vxm << ',' << a.sxm << ',' << a.rd << ','
                  << a.wr << ',' << a.lw << ',' << a.n << ',' << a.depth << '\n';
            }
        }
        char what[96];
        if (prefill > 0) std::snprintf(what, sizeof what, "prefill %d tokens in passes of %d", prefill, chunk);
        else std::snprintf(what, sizeof what, "context %d", ctx);
        std::printf("smollm %d layers, %s: %lld cycles (logits written at cycle %lld), %llu ABC, %llu instructions, "
                    "%llu violations, %llu underflows, %llu overflows\n",
                    layers, what, static_cast<long long>(cycles), static_cast<long long>(cc.logits_end),
                    static_cast<unsigned long long>(sim.abc_issued), static_cast<unsigned long long>(sim.issued),
                    static_cast<unsigned long long>(sim.violations), static_cast<unsigned long long>(sim.underflows),
                    static_cast<unsigned long long>(sim.overflows));
        for (std::size_t i = 0; i < sim.violation_log.size() && i < 5; ++i) std::printf("  violation: %s\n", sim.violation_log[i].c_str());
        if (prefill > 0)
            std::printf("TTFT: %.0f cycles = %.1f us at 1 GHz, %.0f prompt tokens/s\n", static_cast<double>(tend),
                        tend / 1e3, prefill * 1e9 / static_cast<double>(tend));
        else
            std::printf("decode token: %.0f cycles = %.1f us at 1 GHz, %.0f tokens/s\n", static_cast<double>(tend),
                        tend / 1e3, 1e9 / static_cast<double>(tend));
        if (amax)
            std::printf("argmax: next token %d (golden %d), written at cycle %lld, %lld cycles after the logits\n", got_tok, want_tok,
                        static_cast<long long>(cc.token_end), static_cast<long long>(cc.token_end - cc.logits_end));
        const double mb = 320.0 / 1e6;
        std::printf("MEM: %d tiles; weights %.1f MB, KV %.1f MB, constants %.2f MB, activation area %.2f MB, text %.2f MB "
                    "(%d Ifetches, %d late)\n",
                    cc.tiles_used, cc.weight_words * mb, cc.kv_words * mb, cc.aux_words * mb, cc.act_area_words() * mb,
                    cc.text_words * mb, ist.ifetches, ist.late);
        std::printf("intermediates: %d checked, wrong: %s\n", checked, bad.empty() ? "none" : bad.c_str());
        const bool ok = bad.empty() && wrong == 0 && got_tok == want_tok && sim.violations == 0 && sim.underflows == 0 && sim.overflows == 0;
        std::printf("logits: %zu of %d differ -> %s\n", wrong, kVocabP, ok ? "BIT-EXACT" : "MISMATCH");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 1;
    }
}
