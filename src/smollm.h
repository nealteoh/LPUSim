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

    // Everything that is still in MEM after the run (with reuse, activations of the last layer only).
    std::string compare(const Golden& gold, sim::Simulator& s, int* checked) const;
    std::size_t wrong_logits(const Golden& gold, sim::Simulator& s) const;
    std::uint64_t kv_words = 0;      // K, V^T and staging tiles
    int tiles_used = 0;              // 320 x 320 tiles allocated (weights, KV, constants)
    std::int64_t logits_end = 0;     // cycle the last logit word is written
    // MEM words set aside for activations (two regions) and small constants, in the 16 activation slices
    static std::uint64_t act_area_words() { return 2ull * kAct * 2 * (kConstW + 2 * kRegW); }   // 2 sides x 8 slices x 2 banks

private:
    static constexpr int kAct = 8;            // activation slices per hemisphere (indices 0 .. 7)
    static constexpr int kConstW = 192;       // words per bank for constants (the unit vectors take 192)
    static constexpr int kRegW = 128;         // words per bank per activation region (77 used at C = 1919)

    struct LayerTiles {
        std::array<std::array<Tile, 2>, 3> q;      // [j][input slab]
        std::array<Tile, 2> k, v;
        std::array<std::array<Tile, 3>, 2> o;      // [output slab][j]
        std::array<std::array<Tile, 2>, 5> gate, up;
        std::array<std::array<Tile, 5>, 2> down;   // [output slab][input slab]
        std::vector<Tile> K, Vt;                   // per 320-token chunk
        Tile S;                                    // staging: row f % 320 = v_f of the current chunk
    };
    struct Kept { std::string name; Buf b; int layer, off; };   // off = the golden word of the buffer's word 0

    // memory
    Buf act(bool west, int copies, int n, const std::vector<const Buf*>& avoid = {});
    Buf cnst(bool west, int n, const std::vector<const Buf*>& avoid = {});        // activation slices, constant area
    Buf pool_word(bool west, const std::vector<const Buf*>& avoid);               // one word in a tile slice
    Tile tile(bool west, bool runtime, const std::function<void(int, Vector&)>& row);
    void region(int r);
    static Buf view(const Buf& b, int off, int n) { Buf v = b; v.base += off; v.n = n; return v; }
    using Vec = std::array<Buf, 2>;   // a 640-lane vector: one buffer per slab, on disjoint slices (written in the same cycle)
    Vec act2(bool west, int copies, const std::vector<const Buf*>& avoid = {});

    // pipelines
    int rotate(Pipe& P, int e, int w, bool west, int set, const Buf* sel);
    Vec norm(const std::string& name, const Vec& x, float c, int copies);
    int rd_heads(Pipe& P, const std::array<Buf, 3>& mq, int pref);   // 9 masked q words from 3 group buffers
    void layer(int l, Vec& x);
    void keep(const std::string& name, const Buf& b, int layer, int off = 0) { kept_.push_back({name, b, layer, off}); }
    void keep(const std::string& name, const Vec& v, int layer) { keep(name, v[0], layer, 0); keep(name, v[1], layer, 1); }

    const Net& snet_;
    bool reuse_;
    bool act_tiles_ = false;   // weight and KV tiles may use the activation slices' upper words
    int C_ = 0, nT_ = 1, jl_ = 0, last_ = 0;   // context, chunks, current chunk, row of the new token in it
    int cur_region_ = 0, layer_now_ = -1;
    std::array<int, 2> region_peak_{};   // words used per bank, per activation region (debug)
    std::array<std::array<int, 2>, sim::kMemSlices> cptr_{}, aptr_{}, ahigh_{};
    std::vector<LayerTiles> lt_;
    std::vector<std::array<Tile, 2>> head_;    // [vocab slab][input slab]
    Tile ones_w_, ones_e_, perm_;
    Buf cos_, sin_, bias_, unit_, amask_;
    std::array<Buf, 3> gmask_;
    std::vector<Buf> sel_w_, sel_e_;           // Select codes: West w = 1, 4, 16, 64, 64; East 2w, 3w
    std::vector<Kept> kept_;
    std::vector<Buf> logit_buf_;
};

}  // namespace smol
}  // namespace lpu
