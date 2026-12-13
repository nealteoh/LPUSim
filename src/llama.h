// llama.h - lowers the toy Llama (llama_model.h) onto the LPU, using the same scheduler, simulator
// and Ifetch planner as the ResNet compiler (see ARCHITECTURE.md for the rules):
//  * one 320-byte MEM word per token per 320 channels;
//  * matrices that only exist at run time (K, X, V^T) are written 16-way interleaved into MEM (row r
//    in slice r % 16) and then LW'd like any weight tile. Rows are (head, token) = head * 64 + token:
//      scores  ABC(q_t) on K tile:  y[(h,f)] = q_t,h . k_f,h   (K row masked to head h by a Gather)
//      V^T     ABC(W_V row d) on X tile (row (h,f) = x_f): y[(h,f)] = V[f][d], masked to d's head
//      A.V     ABC(p_t) on the V^T tile
//      max     (Softmax::Mxm only) ABC(k_f) on Q tile (row (h,t) = q_t on head h): scores token-major,
//              so the softmax max over keys is a lane-wise VXM max tree; ABC(one-hot t) on a tile of
//              the max word broadcasts it back to query t's score lanes
//  * lane sums (RMSNorm, softmax) are ABCs on an all-ones tile, two int8 digits at a time
//    (value = 256 hi + lo; lo is byte plane 0 of the int32 edge).
//  * the softmax maximum is the one cross-lane step that is not a sum. Softmax::Sxm (the default)
//    does it on the SXM, exactly; Softmax::Mxm above avoids the SXM with a second score pass and a
//    max on a 1/4 grid. On the SXM: the 64
//    scores of a head are rotated inside the head's lanes (South shift + North shift + Select,
//    Fig. 8) and max'ed with the unrotated vector in the VXM. Rotations by w, 2w and 3w lanes for
//    w = 1, 4, 16 (w on the West SXM next to the unrotated copy, 2w and 3w on the East SXM) leave
//    the head's maximum in all 64 lanes after three round trips.
// Streams cannot buffer, so a value used twice with different delays is read (or recomputed) twice.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "compiler.h"
#include "llama_model.h"
#include "sched.h"

namespace lpu {
namespace llama {

// n words, the same words in every slice of `slices` (replicas), or byte planes of an int32 buffer.
struct Buf { std::vector<int> slices; int bank = 0, base = 0, n = 0; };
// 320 x 320 tile: row f in slice f % 16, word base + (f / 16) % words_per_slice.
struct Tile { std::vector<int> slices; int bank = 0, base = 0, words = kSuperlanes; bool west = true; int id = -1; };

// Per stage: first / last cycle of its pipelines, and instruction issues (vectors) per unit.
// lw counts whole tiles loaded for the stage; their 16 x 20 MEM reads are in mem_read.
// depth_* describe the stage's deepest pipeline: the cycles its first vector takes from the first
// instruction to the last result, split along the longest chain of instructions into the d_func
// of each unit and the stream-register hops between them. A stage of n vectors then takes about
// depth + n cycles, because the vectors follow each other one cycle apart.
struct StageStat {
    std::string name;
    std::int64_t first = INT64_MAX, last = 0;
    std::uint64_t abc = 0, vxm = 0, sxm = 0, mem_read = 0, mem_write = 0, lw = 0;
    int depth = 0, depth_mem = 0, depth_vxm = 0, depth_mxm = 0, depth_sxm = 0, depth_wire = 0, vectors = 0;
};

class LlamaCompiler : public comp::TextAllocator {
public:
    LlamaCompiler(const Net& net, sim::Simulator& loader, sched::Scheduler& sch, const sim::Floorplan& fp);
    void compile(const std::vector<int>& tokens);
    bool alloc_text(int g, int words, int* bank, int* base, bool commit) override;

    // Intermediates after the run, "name" = layer index + "." + field of LayerTrace ("0.n1"),
    // or x0 / nf; empty string = all match.
    std::string compare(const Golden& gold, sim::Simulator& s, int* checked) const;
    std::size_t wrong_logits(const Golden& gold, sim::Simulator& s) const;
    std::vector<std::int32_t> read_logits(sim::Simulator& s) const;   // [kT][vocab], from MEM after the run

    std::vector<StageStat> stages;
    std::uint64_t weight_words = 0, aux_words = 0, runtime_words = 0, text_words = 0;

private:
    struct AbcUse { int plane, abc, iw; };
    struct Pipe {
        sched::Pipeline p;
        std::vector<int> rd;
        std::vector<AbcUse> abcs;
        int n;
    };
    struct PlaneState { std::int64_t w_ready = 0, abc_end = 0; int tile = -1; };
    enum Kind { Dyn, Aux };

    // memory
    Buf alloc(Kind k, bool west, int copies, int n, const std::vector<const Buf*>& avoid = {});
    Tile alloc_tile(bool runtime, bool west, int words = kSuperlanes);
    Buf load_buf(const Mat& m, bool west, int copies);                    // constant words [n][320]
    Tile load_tile(const Mat& w, int row0, int rows, int col0, int cols, int stride, bool west);

    // pipeline building
    Pipe pipe(const std::string& name, int n);
    int rd(Pipe& P, const Buf& b, int pref = 0, int off = 0);
    int rd_const(Pipe& P, const Buf& b);                                  // one word, read for every vector
    int rd32(Pipe& P, const Buf& b);                                      // int32: 4 byte planes -> SG4
    void wr32(Pipe& P, int e, const Buf& b);
    int sx(Pipe& P, bool west, int role, Opcode op, int imm, const std::array<int, 4>& in, int width);
    int head_rotate(Pipe& P, int e, int w, bool west, int set, const Buf* sel);
    int vx(Pipe& P, Opcode op, int ea, int wa, int eb, int wb, int wout, std::int32_t imm,
           DataType in = DataType::Int8, DataType out = DataType::Int8, int suba = 0);
    int fx(Pipe& P, Opcode op, int ea, int eb = -1, float imm = 0);       // fp32 op
    int i2f(Pipe& P, int e, int w);
    int f2i8(Pipe& P, int e);
    int abc(Pipe& P, const Tile& t, int e, int sub = 0);
    int two_digit(Pipe& P, int ehi, int whi, int elo, int wlo);           // 256 hi + lo
    int requant(Pipe& P, int acc, const Requant& r, const Buf* res);
    void wr(Pipe& P, int e, const Buf& b, int sub = 0);
    void wr_tile(Pipe& P, int e, const Tile& t, int row0);
    void place(Pipe& P);
    void note(const sched::Pipeline& p, bool timed);

    // layers
    void embed(const std::vector<int>& tokens);
    Buf rmsnorm(const std::string& name, const Buf& x, float c, int copies, const Tile* xt);
    Buf linear(const std::string& name, const std::vector<const Buf*>& x, const std::vector<const Tile*>& w, const Requant& r,
               const Buf* res, int copies, bool west, int pref);
    Buf rope_proj(const std::string& name, const Buf& n, const Tile& w, const Tile& wr2, const Requant& r, int copies,
                  bool west, int pref);
    void head_tile(const std::string& name, const Buf& src, const Tile& dst, bool same_word);
    Buf attention(int l, const Buf& x, Buf* n1);
    Buf swiglu(int l, const Buf& x1);

    const Net& net_;
    sim::Simulator& sim_;
    sched::Scheduler& sch_;
    const sim::Floorplan& fp_;
    std::array<std::array<int, 2>, sim::kMemSlices> next_{};   // bump pointer per slice and bank
    std::vector<int> use_;
    std::array<PlaneState, sim::kPlanes> planes_;
    int next_tile_ = 0, flip_ = 0;
    std::map<int, Tile> tiles_;
    Tile ones_, block_;
    Buf x_, cbias_, causal_, causal_t_, onehot_, vmask_, cos_, sin_;
    std::vector<Buf> rot_w_, rot_e_;        // Select codes of the head rotations, West / East SXM
    std::map<std::string, Buf> out_;        // name -> buffer for compare()
    std::map<std::string, Tile> out_tile_;
    std::vector<Buf> logits_;
    std::string stage_;
};

}  // namespace llama
}  // namespace lpu
