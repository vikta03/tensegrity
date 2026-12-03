// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// tt.cpp — transposition table storage and replacement.

#include "tt.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__GNUC__)
    #include <xmmintrin.h>
#endif

namespace boring {

TranspositionTable TT;

namespace {

inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a) * __uint128_t(b)) >> 64);
}

}  // namespace

bool TTEntry::save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation) {
    if (m != MOVE_NONE || uint16_t(k) != key16)
        move16 = uint16_t(m);

    if (b == BOUND_EXACT || uint16_t(k) != key16 || d - DEPTH_ENTRY_OFFSET + 2 * pv > depth8 - 4) {
        assert(d > DEPTH_ENTRY_OFFSET);
        assert(d < 256 + DEPTH_ENTRY_OFFSET);

        key16     = uint16_t(k);
        depth8    = uint8_t(d - DEPTH_ENTRY_OFFSET);
        genBound8 = uint8_t(generation | (uint8_t(pv) << 2) | b);
        value16   = int16_t(v);
        eval16    = int16_t(ev);
        return true;
    }
    return false;
}

TranspositionTable::~TranspositionTable() {
#if defined(_WIN32)
    _aligned_free(table);
#else
    std::free(table);
#endif
}

void TranspositionTable::resize(size_t mbSize) {
    const auto allocate = [&](size_t megabytes) {
        const size_t bytes           = megabytes * 1024 * 1024;
        const size_t bytesPerCluster = sizeof(Cluster);
        const size_t count           = std::max<size_t>(2, (bytes / bytesPerCluster) & ~size_t(1));
        const size_t allocBytes      = ((count * sizeof(Cluster) + (2ULL << 20) - 1) & ~((2ULL << 20) - 1));
        #if defined(_WIN32)
        auto* replacement = static_cast<Cluster*>(_aligned_malloc(allocBytes, 64));
#else
        auto* replacement = static_cast<Cluster*>(std::aligned_alloc(2ULL << 20, allocBytes));
#endif
        if (!replacement)
            return false;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(replacement, allocBytes, MADV_HUGEPAGE);
#endif
#if defined(_WIN32)
        _aligned_free(table);
#else
        std::free(table);
#endif
        table        = replacement;
        clusterCount = count;
        clear();
        return true;
    };

    if (!allocate(std::max<size_t>(1, mbSize))
        && !allocate(std::max<size_t>(1, std::min<size_t>(mbSize, 16))))
        throw std::bad_alloc();
}

void TranspositionTable::clear() {
    if (table)
        std::memset(table, 0, clusterCount * sizeof(Cluster));
    generation8 = 0;
}

TranspositionTable::Cluster* TranspositionTable::cluster_for(Key key) const {
    return &table[mul_hi64(key, clusterCount)];
}

void TranspositionTable::store_eval(TTEntry* entry, Value eval) {
    entry->eval16 = int16_t(eval);
}

bool TranspositionTable::save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
                              Value ev, uint8_t generation) {
    return entry->save(k, v, pv, b, d, m, ev, generation);
}

void TranspositionTable::prefetch(Key key) const {
#if defined(__GNUC__)
    __builtin_prefetch(cluster_for(key));
#else
    (void) key;
#endif
}

TTEntry* TranspositionTable::probe(Key key, bool& found) const {
    TTEntry* const tte   = cluster_for(key)->entry;
    const uint16_t key16 = uint16_t(key);

    for (int i = 0; i < CLUSTER_SIZE; ++i)
        if (tte[i].key16 == key16 || !tte[i].depth8) {
            tte[i].genBound8 = uint8_t(generation8 | (tte[i].genBound8 & (GENERATION_DELTA - 1)));
            found            = bool(tte[i].depth8);
            return &tte[i];
        }

    TTEntry* replace = tte;
    for (int i = 1; i < CLUSTER_SIZE; ++i)
        if (replace->depth8 - ((GENERATION_CYCLE + generation8 - replace->genBound8) & GENERATION_MASK)
            > tte[i].depth8 - ((GENERATION_CYCLE + generation8 - tte[i].genBound8) & GENERATION_MASK))
            replace = &tte[i];

    found = false;
    return replace;
}

int TranspositionTable::hashfull() const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < CLUSTER_SIZE; ++j)
            cnt += table[i].entry[j].depth8 != 0;
    return cnt / CLUSTER_SIZE;
}

}  // namespace boring
