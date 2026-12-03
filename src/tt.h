// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// tt.h — compact 10-byte transposition table (3 entries per 32-byte cluster).

#ifndef BORING_TT_H
#define BORING_TT_H

#include <cstddef>
#include <cstdint>
#include <memory>

#include "types.h"

namespace boring {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = BOUND_UPPER | BOUND_LOWER
};

constexpr int DEPTH_ENTRY_OFFSET = -7;
constexpr int DEPTH_QS           = 0;
constexpr int DEPTH_NONE         = -6;

struct TTEntry {
    uint16_t key16;
    uint16_t move16;
    int16_t  value16;
    int16_t  eval16;
    uint8_t  depth8;
    uint8_t  genBound8;

    Move  move() const { return Move(move16); }
    Value value() const { return Value(value16); }
    Value eval() const { return Value(eval16); }
    int   depth() const { return int(depth8) + DEPTH_ENTRY_OFFSET; }
    bool  is_pv() const { return bool(genBound8 & 0x4); }
    Bound bound() const { return Bound(genBound8 & 0x3); }

    bool save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation);
};

class TranspositionTable {
    static constexpr int CLUSTER_SIZE = 3;

    struct Cluster {
        TTEntry entry[CLUSTER_SIZE];
        char    padding[2];
    };
    static_assert(sizeof(Cluster) == 32, "TT cluster must be 32 bytes");

   public:
    ~TranspositionTable();

    void    resize(size_t mbSize);
    void    clear();
    void    new_search() { generation8 += GENERATION_DELTA; }
    uint8_t generation() const { return generation8; }

    TTEntry* probe(Key key, bool& found) const;

    void    store_eval(TTEntry* entry, Value eval);
    bool    save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
                 Value ev, uint8_t generation);

    int  hashfull() const;
    void prefetch(Key key) const;

   private:
    static constexpr unsigned GENERATION_BITS  = 3;
    static constexpr int      GENERATION_DELTA = 1 << GENERATION_BITS;
    static constexpr int      GENERATION_CYCLE = 255 + GENERATION_DELTA;
    static constexpr int      GENERATION_MASK  = (0xFF << GENERATION_BITS) & 0xFF;

    Cluster* cluster_for(Key key) const;

    size_t   clusterCount = 0;
    Cluster* table        = nullptr;
    uint8_t  generation8  = 0;
};

extern TranspositionTable TT;

}  // namespace boring

#endif  // BORING_TT_H
