// smollm.h - one SmolLM-135M decode token (smollm_model.h) as one scheduled program, on the same
// scheduler, simulator and Ifetch planner as the toy Llama, whose pipeline builders it reuses
// (planning/smollm-plan.md has the whole mapping). In short:
//  * vectors are 320-lane slabs: x = 2 words, the FFN 5, the vocab 154. Q is 3 words of 192 lanes:
//    word j holds query heads j, 3 + j, 6 + j in the lanes of KV heads 0, 1, 2 (a permutation of Wq's
//    rows), so head 3g + j masked to group g lines up with K and V's group-g lanes.
//  * K tile per 320 tokens, row f = k'_f: scores of the 9 heads are one ABC each, y[f] = q_h . k_f.
//    The per-head maximum is a lane-wise VXM max over K tiles and an SXM rotation tree over 320 lanes.
//  * V: v goes into a token-major staging tile as one row; 192 ABCs with unit vectors transpose the
//    staging tile into the current chunk's V^T tile; A.V is an ABC of p_h on V^T.
//  * RoPE's rotate_half is an ABC on one shared permutation tile.
// MEM: activations and constants in the low words of the 8 slices of each hemisphere next to the VXM;
// layer l's activations use region l % 2 there (so its buffers die when layer l + 2 starts). Weight
// tiles go in any 16 slices of a hemisphere, each slice with its own base address; KV tiles, which the
// program writes, stay out of the activation slices.
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "llama.h"
#include "smollm_model.h"

namespace lpu {
namespace smol {

using llama::Buf;
using llama::Tile;

class SmolCompiler : public llama::LlamaCompiler {
public:
    SmolCompiler(const Net& net, sim::Simulator& loader, sched::Scheduler& sch, const sim::Floorplan& fp, bool reuse = true);
    void compile(int token);
    // Prefill (TTFT): the prompt in passes of tc tokens (tc divides 320), all in one program; the last
    // token's logits at the end. The KV cache starts empty and holds the whole prompt afterwards.
    // reg_w > 0 overrides the activation region size (words per bank).
    void compile_prefill(const std::vector<int>& tokens, int tc, int reg_w = 0);
    std::string compare_prefill(const PrefillGolden& gold, sim::Simulator& s, int* checked) const;
    std::size_t wrong_logits(const std::vector<std::int32_t>& want, sim::Simulator& s) const;

    // Everything that is still in MEM after the run (with reuse, activations of the last layer only).
    std::string compare(const Golden& gold, sim::Simulator& s, int* checked) const;
    std::size_t wrong_logits(const Golden& gold, sim::Simulator& s) const;
    std::uint64_t kv_words = 0;      // K, V^T and staging tiles
    int tiles_used = 0;              // 320 x 320 tiles allocated (weights, KV, constants)
    std::vector<std::int64_t> pass_base;   // prefill: the cycle no op of pass p may start before
    std::vector<std::int64_t> pass_end;    // prefill (periodic): the cycle the body of pass p ends
    std::vector<int> pass_tid;             // prefill (periodic): template of pass p's body (the KV chunk), -1 = its own
    bool periodic = false;           // prefill: every pass starts after the previous one, from the same compiler state
    int attn_groups = 1;             // prefill attention: 1 = all 9 query heads per pipeline, 3 = one KV group (3 heads) at a time
    std::int64_t logits_end = 0;     // cycle the last logit word is written
    // On-chip argmax: the next token = the first index of the largest of the 49,152 real logits, written
    // to MEM as an int32 in every lane (set before compile; off = the program ends at the logits).
    bool argmax = true;
    std::int64_t token_end = 0;      // cycle the token word is written (argmax on)
    int read_token(sim::Simulator& s) const;   // -1 if its lanes disagree
    // MEM words set aside for activations (two regions) and small constants, in the 16 activation slices
    std::uint64_t act_area_words() const { return 2ull * kAct * 2 * (kConstW + 2 * reg_w_); }   // 2 sides x 8 slices x 2 banks

private:
    static constexpr int kAct = 8;            // activation slices per hemisphere (indices 0 .. 7)
    static constexpr int kConstW = 192;       // words per bank for constants (the unit vectors take 192)
    int reg_w_ = 128;                         // words per bank per activation region (decode: 77 used at C = 1919)

    struct LayerTiles {
        std::array<std::array<Tile, 2>, 3> q;      // [j][input slab]
        std::array<Tile, 2> k, v;
        std::array<std::array<Tile, 3>, 2> o;      // [output slab][j]
        std::array<std::array<Tile, 2>, 5> gate, up;
        std::array<std::array<Tile, 5>, 2> down;   // [output slab][input slab]
        std::vector<Tile> K, Vt;                   // per 320-token chunk
        Tile S;                                    // staging: row f % 320 = v_f of the current chunk
        std::array<Tile, 2> Kp;                    // periodic prefill: this pass's k' rows 0 .. tc - 1 (West, East)
        Tile Sp;                                   // periodic prefill: this pass's v rows
        std::array<Tile, 2> Vp;                    // periodic prefill: their V^T (West, East: next to kp)
    };
    struct Kept { std::string name; Buf b; int layer, off, t0, n, pass; bool stale = false; };   // stale: its words were freed and may be reused   // off: decode = golden word of word 0; prefill = slab or group

    // memory
    Buf act(bool west, int copies, int n, const std::vector<const Buf*>& avoid = {}, int bank = -1);
    Buf cnst(bool west, int n, const std::vector<const Buf*>& avoid = {});        // activation slices, constant area
    Buf pool_word(bool west, const std::vector<const Buf*>& avoid);               // one word in a tile slice
    Tile tile(bool west, bool runtime, const std::function<void(int, Vector&)>& row, int words = kSuperlanes);
    void copy_rows(const std::string& name, const Tile& src, const Tile& dst, int row0);   // rows 0 .. n_ - 1 -> row0 ..
    void vt_rebuild(int nl);   // periodic prefill: V^T of chunk jl_ in every layer, from S
    const Tile& kp(const LayerTiles& T) const { return T.Kp[jl_ % 2 == 0 ? 1 : 0]; }      // the side opposite K[jl_]
    const Tile& vp(const LayerTiles& T) const { return T.Vp[jl_ % 2 == 0 ? 1 : 0]; }      // the side of kp
    void region(int r);
    // Prefill with reuse frees an activation buffer after its last reader is placed; the space is reused
    // within the layer (first fit). The scheduler orders a later write after the last read of a word.
    bool frees() const { return prefill_ && reuse_; }
    void free_act(const Buf& b);
    static Buf view(const Buf& b, int off, int n) { Buf v = b; v.base += off; v.n = n; return v; }
    using Vec = std::array<Buf, 2>;   // a 640-lane vector: one buffer per slab, on disjoint slices (written in the same cycle)
    Vec act2(bool west, int copies, const std::vector<const Buf*>& avoid = {}, std::array<int, 2> bank = {-1, -1});
    void free_act(const Vec& v) { free_act(v[0]); free_act(v[1]); }

    // pipelines
    int rotate(Pipe& P, int e, int w, bool west, int set, const Buf* sel);
    Vec norm(const std::string& name, const Vec& x, float c, int copies);
    int rd_heads(Pipe& P, const std::array<Buf, 3>& mq, int pref, int grp = -1);   // 9 masked q words from 3 group buffers (grp >= 0: that group's 3)
    int rd_rep(Pipe& P, const Buf& b, int off, int reps);       // rows off .. off + n_ - 1, reps times over
    int rd_words(Pipe& P, const Buf& b, int words);             // word w for n_ vectors in a row, w = 0 .. words-1
    Buf pool_buf(bool west, int copies, int n, const std::vector<const Buf*>& avoid);   // in tile slices, never reused
    int max_tree(Pipe& P, int m);                               // per-vector max over 320 lanes, in every lane
    void max_rounds(const std::string& pre, const Buf& out);    // (also writes mxb_ = out - causal bias)    // prefill: the same over tree_[0], 4 pipelines
    void setup(int cache);                                      // constants, weights, KV tiles, LM head
    void layer(int l, Vec& x, int reg);
    Buf attention_prefill(int l, const std::array<Buf, 3>& mq);
    void finish(const Vec& x);                                  // final norm and LM head of one token
    void argmax_tail();                                         // after the LM head: the next token
    int rd32c(Pipe& P, const Buf& b);                           // int32 word, the same for every vector
    void wr32r(Pipe& P, int e, const Buf& b, int m0, int n);    // int32: vectors m0 .. m0 + n - 1
    void keep(const std::string& name, const Buf& b, int layer, int off = 0) { kept_.push_back({name, b, layer, off, t0_, n_, pass_}); }
    void keep(const std::string& name, const Vec& v, int layer) { keep(name, v[0], layer, 0); keep(name, v[1], layer, 1); }

    const Net& snet_;
    bool reuse_;
    bool act_tiles_ = false;   // weight and KV tiles may use the activation slices' upper words
    int C_ = 0, nT_ = 1, jl_ = 0, last_ = 0;   // context, chunks, current chunk, row of the new token in it
    int cur_region_ = 0, layer_now_ = -1;
    std::array<int, 2> region_peak_{};   // words used per bank, per activation region (debug)
    std::array<std::array<int, 2>, sim::kMemSlices> cptr_{}, aptr_{}, ahigh_{};
    std::array<std::array<std::vector<std::pair<int, int>>, 2>, sim::kMemSlices> live_;   // [begin, end) of live buffers (frees())
    std::vector<LayerTiles> lt_;
    std::vector<std::array<Tile, 2>> head_;    // [vocab slab][input slab]
    Tile ones_w_, ones_e_, perm_;
    Buf cos_, sin_, bias_, unit_, amask_;
    Buf cos_tab_, sin_tab_, tri_;              // prefill: RoPE per position, causal bias rows (pool slices)
    std::array<Buf, 2> scratch_;               // prefill: int32 running max / sum / A.V partials (pool slices)
    std::array<std::array<Buf, 2>, 2> tree_;   // prefill: max rounds' int32 input, ping-pong x 2 replicas (pool slices)
    Buf mxb_, mxp_, r2_;                             // prefill: max minus the causal bias (current chunk), r^2 (pool slices)
    Buf cosp_, sinp_, cmp_, cm_tab_;           // periodic prefill: this pass's RoPE rows and chunk mask (prologue copies)
    std::vector<Buf> sel_p_;                   // prefill: Select codes of the rotations by k w, w = 1, 5, 25, 125, k = 1..4
    bool prefill_ = false;
    int npos_ = 0;                             // prefill: prompt tokens
    int n_max_ = 1;                            // prefill: tokens per pass (tc)
    std::array<Buf, 3> gmask_;
    std::vector<Buf> sel_w_, sel_e_;           // Select codes: West w = 1, 4, 16, 64, 64; East 2w, 3w
    std::vector<Kept> kept_;
    std::vector<Buf> logit_buf_;
    // argmax: per level k a West and an East int32 buffer of lvl_n_[k] words (level 0 = the logits of vocab
    // slabs 0 .. 76 and 77 .. 153, slab 153's padding lanes at -2^30); constants in the activation slices
    std::vector<std::array<Buf, 2>> lvl_;
    std::vector<int> lvl_n_;
    Buf lg_last_, gmax_, tok_, padw_, one_, lq_, lr_;
    std::array<Buf, 2> jvc_;
};

}  // namespace smol
}  // namespace lpu
