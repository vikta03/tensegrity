// ============================================================================
// TENSEGRITY 4.1 — Complete Standalone Single-File C++20 Lazy SMP Chess Engine
// ============================================================================
// Author: Sserwanja Remmy Victor (Uganda) — GPL-3.0-or-later
// Pure bitboard hand-crafted evaluation (zero external weight files) trained
// via Grand Texel v4 (4,000,000 Lc0 quiet positions, K=200) + Lazy SMP
// multi-threading (Threads 1..256), lock-free XOR-verified TT, best-thread
// voting, 2-bucket King-Relative Mirrored PSTs, Kaufman Imbalance, KingPawnHash,
// CDF/KTE structural stress, Soft X-Ray, KingDangerQ, Fortress Suite, Chess960.
//
// Compile (native):   g++ -std=c++20 -O3 -DNDEBUG -flto -march=native -pthread tensegrity.cpp -o tensegrity
// Compile (portable): g++ -std=c++20 -O3 -DNDEBUG -pthread tensegrity.cpp -o tensegrity
// ============================================================================

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Tensegrity 4.1"
#endif
#if defined(__BMI2__) && !defined(OPT_PEXT)
#define OPT_PEXT 1
#endif
#ifndef CADENZA_V2_TM
#define CADENZA_V2_TM 1
#endif
#ifndef C4_TM_SAFE
#define C4_TM_SAFE 1
#endif
#ifndef S1A_BUGFIX
#define S1A_BUGFIX 1
#endif
#ifndef S1B_CORRHIST
#define S1B_CORRHIST 1
#endif
#ifndef S1B_V2
#define S1B_V2 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iosfwd>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#include <xmmintrin.h>
#endif

// ============================================================================
// SECTION: types.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// Board/movegen primitives adapted from Boring/FORGE Wide192.
//
// types.h — core vocabulary: colors, pieces, squares, moves, values, and
// incremental move deltas for neural accumulators.

#ifndef BORING_TYPES_H
#define BORING_TYPES_H


namespace boring {

using Bitboard = uint64_t;
using Key      = uint64_t;

// Maximum legal moves in any chess position is 218; 256 leaves safe headroom.
constexpr int MAX_MOVES = 256;
constexpr int MAX_PLY   = 246;

// ------------------------------------------------------------------ colors

enum Color : int { WHITE, BLACK, COLOR_NB = 2 };

constexpr Color operator~(Color c) { return Color(int(c) ^ 1); }

// ------------------------------------------------------------------- pieces

enum PieceType : int {
    NO_PIECE_TYPE,
    PAWN,
    KNIGHT,
    BISHOP,
    ROOK,
    QUEEN,
    KING,
    ALL_PIECES    = 0,
    PIECE_TYPE_NB = 8
};

enum Piece : int {
    NO_PIECE,
    W_PAWN = PAWN,
    W_KNIGHT,
    W_BISHOP,
    W_ROOK,
    W_QUEEN,
    W_KING,
    B_PAWN = PAWN + 8,
    B_KNIGHT,
    B_BISHOP,
    B_ROOK,
    B_QUEEN,
    B_KING,
    PIECE_NB = 16
};

constexpr Piece     make_piece(Color c, PieceType pt) { return Piece((int(c) << 3) + int(pt)); }
constexpr PieceType type_of(Piece pc)                 { return PieceType(int(pc) & 7); }

constexpr Color color_of(Piece pc) {
    assert(pc != NO_PIECE);
    return Color(int(pc) >> 3);
}

// ------------------------------------------------------------------ squares

enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE,

    SQUARE_ZERO = 0,
    SQUARE_NB   = 64
};

enum File : int { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, FILE_NB };
enum Rank : int { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_NB };

enum Direction : int {
    NORTH = 8,
    EAST  = 1,
    SOUTH = -NORTH,
    WEST  = -EAST,

    NORTH_EAST = NORTH + EAST,
    SOUTH_EAST = SOUTH + EAST,
    SOUTH_WEST = SOUTH + WEST,
    NORTH_WEST = NORTH + WEST
};

constexpr Square make_square(File f, Rank r) { return Square((int(r) << 3) + int(f)); }
constexpr File   file_of(Square s)           { return File(int(s) & 7); }
constexpr Rank   rank_of(Square s)           { return Rank(int(s) >> 3); }
constexpr bool   is_ok(Square s)             { return s >= SQ_A1 && s <= SQ_H8; }

constexpr Square flip_rank(Square s) { return Square(int(s) ^ SQ_A8); }
constexpr Square flip_file(Square s) { return Square(int(s) ^ SQ_H1); }

constexpr Square relative_square(Color c, Square s) { return Square(int(s) ^ (int(c) * 56)); }
constexpr Rank   relative_rank(Color c, Rank r)     { return Rank(int(r) ^ (int(c) * 7)); }
constexpr Rank   relative_rank(Color c, Square s)   { return relative_rank(c, rank_of(s)); }

constexpr Direction pawn_push(Color c) { return c == WHITE ? NORTH : SOUTH; }

#define ENABLE_INCR_OPERATORS_ON(T)                                            \
    inline T& operator++(T& d) { return d = T(int(d) + 1); }                   \
    inline T& operator--(T& d) { return d = T(int(d) - 1); }

ENABLE_INCR_OPERATORS_ON(PieceType)
ENABLE_INCR_OPERATORS_ON(Piece)
ENABLE_INCR_OPERATORS_ON(Square)
ENABLE_INCR_OPERATORS_ON(File)
ENABLE_INCR_OPERATORS_ON(Rank)

#undef ENABLE_INCR_OPERATORS_ON

constexpr Square operator+(Square s, Direction d) { return Square(int(s) + int(d)); }
constexpr Square operator-(Square s, Direction d) { return Square(int(s) - int(d)); }
inline Square&   operator+=(Square& s, Direction d) { return s = s + d; }
inline Square&   operator-=(Square& s, Direction d) { return s = s - d; }

constexpr Direction operator+(Direction a, Direction b) { return Direction(int(a) + int(b)); }
constexpr Direction operator*(int i, Direction d)       { return Direction(i * int(d)); }
constexpr Direction operator-(Direction d)              { return Direction(-int(d)); }

// --------------------------------------------------------- castling rights

enum CastlingRights : int {
    NO_CASTLING,
    WHITE_OO  = 1,
    WHITE_OOO = 2,
    BLACK_OO  = 4,
    BLACK_OOO = 8,

    KING_SIDE      = WHITE_OO | BLACK_OO,
    QUEEN_SIDE     = WHITE_OOO | BLACK_OOO,
    WHITE_CASTLING = WHITE_OO | WHITE_OOO,
    BLACK_CASTLING = BLACK_OO | BLACK_OOO,
    ANY_CASTLING   = WHITE_CASTLING | BLACK_CASTLING,

    CASTLING_RIGHTS_NB = 16
};

constexpr CastlingRights operator&(Color c, CastlingRights cr) {
    return CastlingRights((c == WHITE ? WHITE_CASTLING : BLACK_CASTLING) & cr);
}

// ------------------------------------------------------------------- values

using Value = int;

constexpr Value VALUE_ZERO     = 0;
constexpr Value VALUE_DRAW     = 0;
constexpr Value VALUE_NONE     = 32002;
constexpr Value VALUE_INFINITE = 32001;
constexpr Value VALUE_MATE     = 32000;

constexpr Value VALUE_MATE_IN_MAX_PLY  = VALUE_MATE - MAX_PLY;
constexpr Value VALUE_MATED_IN_MAX_PLY = -VALUE_MATE_IN_MAX_PLY;

constexpr Value mate_in(int ply)  { return VALUE_MATE - ply; }
constexpr Value mated_in(int ply) { return -VALUE_MATE + ply; }

constexpr bool is_win(Value v)      { return v >= VALUE_MATE_IN_MAX_PLY && v <= VALUE_MATE; }
constexpr bool is_loss(Value v)     { return v <= VALUE_MATED_IN_MAX_PLY && v >= -VALUE_MATE; }
constexpr bool is_decisive(Value v) { return is_win(v) || is_loss(v); }

// Material scalars for SEE, MVV-LVA, and non-pawn material checks.
constexpr Value SEE_PIECE_VALUE[PIECE_TYPE_NB] = {0, 100, 350, 370, 550, 1100, 0, 0};

// Game phase (0..24) used as Wide192's metadata input #1.
constexpr int PHASE_VALUE[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0, 0};

// -------------------------------------------------------------------- moves

enum MoveType : int {
    NORMAL     = 0,
    PROMOTION  = 1 << 14,
    EN_PASSANT = 2 << 14,
    CASTLING   = 3 << 14
};

enum Move : int {
    MOVE_NONE = 0,
    MOVE_NULL = 65  // b1b1: from == to, nonzero sentinel
};

constexpr Square   from_sq(Move m)  { return Square((int(m) >> 6) & 0x3F); }
constexpr Square   to_sq(Move m)    { return Square(int(m) & 0x3F); }
constexpr MoveType type_of(Move m)  { return MoveType(int(m) & (3 << 14)); }

constexpr PieceType promotion_type(Move m) { return PieceType(((int(m) >> 12) & 3) + KNIGHT); }
constexpr int       from_to(Move m)        { return int(m) & 0xFFF; }
constexpr bool      is_ok(Move m)          { return from_sq(m) != to_sq(m); }

constexpr Move make_move(Square from, Square to) {
    return Move((int(from) << 6) + int(to));
}

template<MoveType T>
constexpr Move make_move(Square from, Square to, PieceType pt = KNIGHT) {
    return Move(T + ((int(pt) - KNIGHT) << 12) + (int(from) << 6) + int(to));
}

// Incremental board changes recorded on each StateInfo for lazy NNUE updates.
// Every legal chess move removes at most 2 pieces and adds at most 2 pieces.
struct DirtyPieces {
    uint8_t remCount = 0;
    uint8_t addCount = 0;
    Piece   remPiece[2] = {NO_PIECE, NO_PIECE};
    Square  remSq[2]    = {SQ_NONE, SQ_NONE};
    Piece   addPiece[2] = {NO_PIECE, NO_PIECE};
    Square  addSq[2]    = {SQ_NONE, SQ_NONE};

    void clear() { remCount = addCount = 0; }
    void remove(Piece pc, Square sq) {
        assert(remCount < 2);
        remPiece[remCount] = pc;
        remSq[remCount]    = sq;
        ++remCount;
    }
    void add(Piece pc, Square sq) {
        assert(addCount < 2);
        addPiece[addCount] = pc;
        addSq[addCount]    = sq;
        ++addCount;
    }
};

}  // namespace boring

#endif  // BORING_TYPES_H

// ============================================================================
// SECTION: bitboard.h
// ============================================================================
// bitboard.h — 64-bit board sets, the precomputed geometry tables, and magic
// bitboard sliding attacks.
//
// Everything here is pure geometry: it depends only on square indices, never on
// a position. All tables are filled once by Bitboards::init().

#ifndef BORING_BITBOARD_H
#define BORING_BITBOARD_H

#if defined(OPT_PEXT) && defined(__BMI2__)
#endif


namespace boring {

namespace Bitboards {
void        init();
std::string pretty(Bitboard b);
}  // namespace Bitboards

constexpr Bitboard ALL_SQUARES  = ~Bitboard(0);
constexpr Bitboard DARK_SQUARES = 0xAA55AA55AA55AA55ULL;

constexpr Bitboard FILE_ABB = 0x0101010101010101ULL;
constexpr Bitboard FILE_BBB = FILE_ABB << 1;
constexpr Bitboard FILE_CBB = FILE_ABB << 2;
constexpr Bitboard FILE_DBB = FILE_ABB << 3;
constexpr Bitboard FILE_EBB = FILE_ABB << 4;
constexpr Bitboard FILE_FBB = FILE_ABB << 5;
constexpr Bitboard FILE_GBB = FILE_ABB << 6;
constexpr Bitboard FILE_HBB = FILE_ABB << 7;

constexpr Bitboard RANK_1BB = 0xFFULL;
constexpr Bitboard RANK_2BB = RANK_1BB << (8 * 1);
constexpr Bitboard RANK_3BB = RANK_1BB << (8 * 2);
constexpr Bitboard RANK_4BB = RANK_1BB << (8 * 3);
constexpr Bitboard RANK_5BB = RANK_1BB << (8 * 4);
constexpr Bitboard RANK_6BB = RANK_1BB << (8 * 5);
constexpr Bitboard RANK_7BB = RANK_1BB << (8 * 6);
constexpr Bitboard RANK_8BB = RANK_1BB << (8 * 7);

constexpr Bitboard QUEEN_SIDE_BB   = FILE_ABB | FILE_BBB | FILE_CBB | FILE_DBB;
constexpr Bitboard KING_SIDE_BB    = FILE_EBB | FILE_FBB | FILE_GBB | FILE_HBB;
constexpr Bitboard CENTER_FILES_BB = FILE_CBB | FILE_DBB | FILE_EBB | FILE_FBB;
constexpr Bitboard CENTER_BB       = (FILE_DBB | FILE_EBB) & (RANK_4BB | RANK_5BB);

// Chebyshev distance between squares, i.e. king moves.
extern uint8_t SQUARE_DISTANCE[SQUARE_NB][SQUARE_NB];

extern Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];   // strictly between, plus `to`
extern Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];      // full line through both, if aligned
extern Bitboard PSEUDO_ATTACKS[PIECE_TYPE_NB][SQUARE_NB];
extern Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];

// ---------------------------------------------------------------- accessors

constexpr Bitboard square_bb(Square s) {
    assert(is_ok(s));
    return Bitboard(1) << int(s);
}

constexpr Bitboard operator&(Bitboard b, Square s) { return b & square_bb(s); }
constexpr Bitboard operator|(Bitboard b, Square s) { return b | square_bb(s); }
constexpr Bitboard operator^(Bitboard b, Square s) { return b ^ square_bb(s); }
constexpr Bitboard& operator&=(Bitboard& b, Square s) { return b &= square_bb(s); }
constexpr Bitboard& operator|=(Bitboard& b, Square s) { return b |= square_bb(s); }
constexpr Bitboard& operator^=(Bitboard& b, Square s) { return b ^= square_bb(s); }

constexpr Bitboard operator&(Square s, Bitboard b) { return b & s; }
constexpr Bitboard operator|(Square s, Bitboard b) { return b | s; }
constexpr Bitboard operator^(Square s, Bitboard b) { return b ^ s; }

constexpr Bitboard operator|(Square s1, Square s2) { return square_bb(s1) | square_bb(s2); }

constexpr bool more_than_one(Bitboard b) { return b & (b - 1); }

constexpr Bitboard file_bb(File f)   { return FILE_ABB << int(f); }
constexpr Bitboard file_bb(Square s) { return file_bb(file_of(s)); }
constexpr Bitboard rank_bb(Rank r)   { return RANK_1BB << (8 * int(r)); }
constexpr Bitboard rank_bb(Square s) { return rank_bb(rank_of(s)); }

// The two files flanking f (one file at the board edge).
constexpr Bitboard adjacent_files_bb(File f) {
    return (f > FILE_A ? file_bb(File(int(f) - 1)) : 0)
         | (f < FILE_H ? file_bb(File(int(f) + 1)) : 0);
}
constexpr Bitboard adjacent_files_bb(Square s) { return adjacent_files_bb(file_of(s)); }

// Every rank strictly in front of r, from c's point of view.
constexpr Bitboard forward_ranks_bb(Color c, Rank r) {
    return c == WHITE ? ~RANK_1BB << (8 * int(r)) : ~RANK_8BB >> (8 * (7 - int(r)));
}
constexpr Bitboard forward_ranks_bb(Color c, Square s) { return forward_ranks_bb(c, rank_of(s)); }

// The squares in front of s on its own file.
constexpr Bitboard forward_file_bb(Color c, Square s) {
    return forward_ranks_bb(c, s) & file_bb(s);
}

// Squares a pawn on s could ever attack as it advances.
constexpr Bitboard pawn_attack_span(Color c, Square s) {
    return forward_ranks_bb(c, s) & adjacent_files_bb(s);
}

// A pawn on s is passed iff no enemy pawn stands in this mask.
constexpr Bitboard passed_pawn_span(Color c, Square s) {
    return forward_ranks_bb(c, s) & (adjacent_files_bb(s) | file_bb(s));
}

// True when the three squares are on a common rank, file or diagonal.
inline bool aligned(Square s1, Square s2, Square s3) { return LINE_BB[s1][s2] & s3; }

template<typename T = Square>
inline int distance(Square x, Square y);
template<>
inline int distance<File>(Square x, Square y) { return std::abs(int(file_of(x)) - int(file_of(y))); }
template<>
inline int distance<Rank>(Square x, Square y) { return std::abs(int(rank_of(x)) - int(rank_of(y))); }
template<>
inline int distance<Square>(Square x, Square y) { return SQUARE_DISTANCE[x][y]; }

inline int edge_distance(File f) { return std::min(int(f), int(FILE_H) - int(f)); }

// ------------------------------------------------------------------- shifts

// Shift a whole set one step in direction D, dropping anything that wraps.
template<Direction D>
constexpr Bitboard shift(Bitboard b) {
    return D == NORTH      ? b << 8
         : D == SOUTH      ? b >> 8
         : D == NORTH + NORTH ? b << 16
         : D == SOUTH + SOUTH ? b >> 16
         : D == EAST       ? (b & ~FILE_HBB) << 1
         : D == WEST       ? (b & ~FILE_ABB) >> 1
         : D == NORTH_EAST ? (b & ~FILE_HBB) << 9
         : D == NORTH_WEST ? (b & ~FILE_ABB) << 7
         : D == SOUTH_EAST ? (b & ~FILE_HBB) >> 7
         : D == SOUTH_WEST ? (b & ~FILE_ABB) >> 9
                           : 0;
}

// All squares attacked by the pawns in `b`.
template<Color C>
constexpr Bitboard pawn_attacks_bb(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) | shift<NORTH_EAST>(b)
                      : shift<SOUTH_WEST>(b) | shift<SOUTH_EAST>(b);
}

inline Bitboard pawn_attacks_bb(Color c, Bitboard b) {
    return c == WHITE ? pawn_attacks_bb<WHITE>(b) : pawn_attacks_bb<BLACK>(b);
}

inline Bitboard pawn_attacks_bb(Color c, Square s) {
    assert(is_ok(s));
    return PAWN_ATTACKS[c][s];
}

// Squares defended by two pawns of colour c.
template<Color C>
constexpr Bitboard pawn_double_attacks_bb(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) & shift<NORTH_EAST>(b)
                      : shift<SOUTH_WEST>(b) & shift<SOUTH_EAST>(b);
}

// ------------------------------------------------------------------- magics
//
// Fancy magic bitboards. For each square we keep the relevant-occupancy mask,
// a multiplier, and a pointer into one shared attack table. The multiply-shift
// maps the 2^n relevant occupancies onto a dense index.

struct Magic {
    Bitboard  mask;
#if !(defined(OPT_PEXT) && defined(__BMI2__))
    Bitboard  magic;
#endif
    Bitboard* attacks;
#if !(defined(OPT_PEXT) && defined(__BMI2__))
    unsigned  shift;
#endif

    unsigned index(Bitboard occupied) const {
#if defined(OPT_PEXT) && defined(__BMI2__)
        return unsigned(_pext_u64(occupied, mask));
#else
        return unsigned(((occupied & mask) * magic) >> shift);
#endif
    }

    Bitboard operator[](Bitboard occupied) const { return attacks[index(occupied)]; }
};

extern Magic ROOK_MAGICS[SQUARE_NB];
extern Magic BISHOP_MAGICS[SQUARE_NB];

template<PieceType Pt>
inline Bitboard attacks_bb(Square s, Bitboard occupied) {
    static_assert(Pt == BISHOP || Pt == ROOK, "attacks_bb<Pt>(s, occ) needs BISHOP or ROOK");
    assert(is_ok(s));
    return Pt == BISHOP ? BISHOP_MAGICS[s][occupied] : ROOK_MAGICS[s][occupied];
}

// Attacks of any piece type from s on a board with the given occupancy.
inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {
    assert(pt != PAWN && is_ok(s));
    switch (pt) {
    case BISHOP:
        return attacks_bb<BISHOP>(s, occupied);
    case ROOK:
        return attacks_bb<ROOK>(s, occupied);
    case QUEEN:
        return attacks_bb<BISHOP>(s, occupied) | attacks_bb<ROOK>(s, occupied);
    default:
        return PSEUDO_ATTACKS[pt][s];
    }
}

// Attacks of a leaper (knight, king) — occupancy is irrelevant.
template<PieceType Pt>
inline Bitboard attacks_bb(Square s) {
    static_assert(Pt == KNIGHT || Pt == KING, "attacks_bb<Pt>(s) needs KNIGHT or KING");
    assert(is_ok(s));
    return PSEUDO_ATTACKS[Pt][s];
}

// -------------------------------------------------------------- bit fiddling

inline int popcount(Bitboard b) { return std::popcount(b); }

inline Square lsb(Bitboard b) {
    assert(b);
    return Square(std::countr_zero(b));
}

inline Square msb(Bitboard b) {
    assert(b);
    return Square(63 ^ std::countl_zero(b));
}

inline Bitboard least_significant_square_bb(Bitboard b) {
    assert(b);
    return b & -b;
}

// Remove and return the least significant set square.
inline Square pop_lsb(Bitboard& b) {
    assert(b);
    const Square s = lsb(b);
    b &= b - 1;
    return s;
}

// The set square nearest to `c`'s own back rank.
inline Square frontmost_sq(Color c, Bitboard b) { return c == WHITE ? msb(b) : lsb(b); }

}  // namespace boring

#endif  // BORING_BITBOARD_H

// ============================================================================
// SECTION: position.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.h — board state, undo chain, attacks, SEE, and draw detection.

#ifndef BORING_POSITION_H
#define BORING_POSITION_H



namespace boring {

namespace Zobrist {
extern Key PSQ[PIECE_NB][SQUARE_NB];
extern Key EN_PASSANT[FILE_NB];
extern Key CASTLING[CASTLING_RIGHTS_NB];
extern Key SIDE;
}  // namespace Zobrist

extern const std::string StartFEN;

constexpr CastlingRights castling_right(Color us, bool kingSide) {
    return CastlingRights((us == WHITE ? WHITE_OO : BLACK_OO) << (kingSide ? 0 : 1));
}

constexpr Square castling_king_to(Color us, bool kingSide) {
    return relative_square(us, kingSide ? SQ_G1 : SQ_C1);
}
constexpr Square castling_rook_to(Color us, bool kingSide) {
    return relative_square(us, kingSide ? SQ_F1 : SQ_D1);
}

// Irreversible position state linked per ply. Dead classical eval fields
// (PSQ, materialKey) have been removed; DirtyPieces drives lazy NNUE updates.
struct StateInfo {
    // Carried forward and updated incrementally:
    Key    pawnKey;
    Key    minorPieceKey;
    Key    nonPawnKey[COLOR_NB];
    Value  nonPawnMaterial[COLOR_NB];
    int    castlingRights;
    int    rule50;
    int    pliesFromNull;
    Square epSquare;
    int    phase;  // 0..24, used by Wide192 meta input #1

    // Rebuilt on every move:
    Key         key;
    Key         repetitionKey;
    Bitboard    checkersBB;
    Bitboard    blockersForKing[COLOR_NB];
    Bitboard    pinners[COLOR_NB];
    Bitboard    checkSquares[PIECE_TYPE_NB];
    Piece       capturedPiece;
    int         repetition;
    DirtyPieces dirty;
    StateInfo*  previous;
};

class Position {
   public:
    static void init();

    Position()                           = default;
    Position(const Position&)            = delete;
    Position& operator=(const Position&) = delete;

    // Setup
    Position&   set(const std::string& fen, StateInfo* si, bool isChess960 = false);
    std::string fen() const;

    // Board queries
    Piece piece_on(Square s) const { return board[s]; }
    bool  empty(Square s) const { return board[s] == NO_PIECE; }

    Bitboard pieces(PieceType pt = ALL_PIECES) const { return byTypeBB[pt]; }
    template<typename... PieceTypes>
    Bitboard pieces(PieceType pt, PieceTypes... pts) const {
        return pieces(pt) | pieces(pts...);
    }
    Bitboard pieces(Color c) const { return byColorBB[c]; }
    template<typename... PieceTypes>
    Bitboard pieces(Color c, PieceTypes... pts) const {
        return pieces(c) & pieces(pts...);
    }

    template<PieceType Pt>
    int count(Color c) const {
        return pieceCount[make_piece(c, Pt)];
    }
    template<PieceType Pt>
    int count() const {
        return count<Pt>(WHITE) + count<Pt>(BLACK);
    }
    int count(Color c) const { return popcount(pieces(c)); }

    Square king_square(Color c) const { return lsb(pieces(c, KING)); }

    // Game state
    Color  side_to_move() const { return sideToMove; }
    int    game_ply() const { return gamePly; }
    int    rule50_count() const { return st->rule50; }
    Square ep_square() const { return st->epSquare; }
    Key    key() const { return st->key; }
    Key    repetition_key() const { return st->repetitionKey; }
    Key    key_after(Move m) const;
    Key    pawn_key() const { return st->pawnKey; }
    Key    minor_piece_key() const { return st->minorPieceKey; }
    Key    non_pawn_key(Color c) const { return st->nonPawnKey[c]; }
    Key    major_piece_key() const {
        return st->nonPawnKey[WHITE] ^ st->nonPawnKey[BLACK] ^ st->minorPieceKey;
    }
    int    phase() const { return st->phase; }
    Value  non_pawn_material(Color c) const { return st->nonPawnMaterial[c]; }
    Value  non_pawn_material() const {
        return st->nonPawnMaterial[WHITE] + st->nonPawnMaterial[BLACK];
    }
    const DirtyPieces& dirty_pieces() const { return st->dirty; }

    int    castling_rights(Color c) const {
        return st->castlingRights & (c == WHITE ? WHITE_CASTLING : BLACK_CASTLING);
    }
    bool   can_castle(CastlingRights cr) const { return st->castlingRights & cr; }
    bool   castling_impeded(CastlingRights cr) const { return pieces() & castlingPath[cr]; }
    Square castling_rook_square(CastlingRights cr) const { return castlingRookSquare[cr]; }
    bool   is_chess960() const { return chess960; }

    // Checks and pins
    Bitboard checkers() const { return st->checkersBB; }
    Bitboard blockers_for_king(Color c) const { return st->blockersForKing[c]; }
    Bitboard pinners(Color c) const { return st->pinners[c]; }
    Bitboard check_squares(PieceType pt) const { return st->checkSquares[pt]; }

    Bitboard attackers_to(Square s, Bitboard occupied) const;
    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const;

    // Move properties
    bool      legal(Move m) const;
    bool      pseudo_legal(Move m) const;
    bool      capture(Move m) const;
    bool      capture_stage(Move m) const;
    bool      gives_check(Move m) const;
    Piece     moved_piece(Move m) const { return board[from_sq(m)]; }
    PieceType captured_piece_type(Move m) const {
        return type_of(m) == EN_PASSANT ? PAWN : type_of(board[to_sq(m)]);
    }
    Piece captured_piece() const { return st->capturedPiece; }

    // Move execution
    void do_move(Move m, StateInfo& newSt);
    void do_move(Move m, StateInfo& newSt, bool givesCheck);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();

    // Static exchange evaluation (handles normal, promotion, and en passant)
    bool see_ge(Move m, int threshold = 0) const;

    // Draws
    bool is_draw(int ply) const;
    bool has_repeated() const;

    // Deep copy of Position with an independent StateInfo history chain (for Lazy SMP helpers).
    void clone_into(Position& dst, std::vector<StateInfo>& storage) const;

    // Debugging / verification
    bool pos_is_ok() const;
    Key  compute_key() const;
    Key  compute_repetition_key() const;
    Key  compute_pawn_key() const;
    Key  compute_minor_piece_key() const;
    Key  compute_non_pawn_key(Color c) const;

   private:
    void set_castling_right(Color c, Square rfrom);
    void set_state() const;
    void set_check_info() const;
    void set_check_squares() const;

    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    template<bool Do>
    void do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto);

    Piece      board[SQUARE_NB]                        = {};
    Bitboard   byTypeBB[PIECE_TYPE_NB]                 = {};
    Bitboard   byColorBB[COLOR_NB]                     = {};
    int        pieceCount[PIECE_NB]                    = {};
    int        castlingRightsMask[SQUARE_NB]           = {};
    Square     castlingRookSquare[CASTLING_RIGHTS_NB]  = {};
    Bitboard   castlingPath[CASTLING_RIGHTS_NB]        = {};
    bool       chess960                                = false;
    Color      sideToMove                              = WHITE;
    int        gamePly                                 = 0;
    StateInfo* st                                      = nullptr;
};

std::ostream& operator<<(std::ostream& os, const Position& pos);

inline bool Position::capture(Move m) const {
    assert(is_ok(m));
    return (!empty(to_sq(m)) && type_of(m) != CASTLING) || type_of(m) == EN_PASSANT;
}

inline bool Position::capture_stage(Move m) const {
    assert(is_ok(m));
    return capture(m) || (type_of(m) == PROMOTION && promotion_type(m) == QUEEN);
}

inline void Position::put_piece(Piece pc, Square s) {
    board[s] = pc;
    byTypeBB[ALL_PIECES] |= s;
    byTypeBB[type_of(pc)] |= s;
    byColorBB[color_of(pc)] |= s;
    pieceCount[pc]++;
}

inline void Position::remove_piece(Square s) {
    const Piece pc = board[s];
    byTypeBB[ALL_PIECES] ^= s;
    byTypeBB[type_of(pc)] ^= s;
    byColorBB[color_of(pc)] ^= s;
    board[s] = NO_PIECE;
    pieceCount[pc]--;
}

inline void Position::move_piece(Square from, Square to) {
    const Piece    pc     = board[from];
    const Bitboard fromTo = from | to;
    byTypeBB[ALL_PIECES] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to]   = pc;
}

inline void Position::do_move(Move m, StateInfo& newSt) { do_move(m, newSt, gives_check(m)); }

}  // namespace boring

#endif  // BORING_POSITION_H

// ============================================================================
// SECTION: tensegrity_weights.h
// ============================================================================
// Tensegrity 4.0 Grand-Texel-tuned weights (4,000,000 Lc0 quiet train, 500k val, K=200).
#ifndef TENSEGRITY_WEIGHTS_H
#define TENSEGRITY_WEIGHTS_H


namespace boring::NNUEv2::Tensegrity {

using PScore = int32_t;
constexpr PScore S(int mg, int eg) { return PScore((uint32_t(eg) << 16) + uint32_t(mg)); }
constexpr int    mg_val(PScore s) { return int16_t(uint16_t(s)); }
constexpr int    eg_val(PScore s) { return int16_t(uint16_t((uint32_t(s) + 0x8000u) >> 16)); }

struct WPair {
    int mg;
    int eg;
    constexpr operator PScore() const { return S(mg, eg); }
};

namespace W {

constexpr int MAT_MG[6] = {0, 73, 288, 318, 389, 901};
constexpr int MAT_EG[6] = {0, 112, 389, 403, 663, 1126};

constexpr int PST_MG[2][6][64] = {
  // Bucket 0 (Wing/Castled King)
  {
    // Pawn
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,  -1,   1,   2,   2,   0,   0,  -1,
         6,   5,   1,   4,   7,   5,   2,   7,
         7,  12,  -1,   9,  12,   8,   3,   4,
        -4,   1,  -6,  -5,   4,   3,   4,  -1,
        -9,  -9, -13,  -9,  -4,   1,  15,   5,
        -8, -16, -11,   1,   1,  18,  12,  -7,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    // Knight
    {
        -1,   0,   0,   0,   0,   0,   0,  -1,
         1,   0,   3,   1,   1,   1,   0,   1,
         0,   1,   5,   5,   4,   4,   3,   1,
         1,  -2,   4,   8,   2,   8,   6,   6,
        -3,  -2,   2,   2,   7,  10,   3,   2,
       -14,  -7,  -5,   3,   4,  -2,  -2,  -2,
        -5,  -3,  -7,  -6,  -5,  -3,  -3,  -8,
        -2,  -6,  -2,   0,  -2,   0,  -3,  -1
    },
    // Bishop
    {
        -1,   0,   0,  -1,   0,  -1,   0,  -1,
        -2,  -3,  -1,  -1,   0,   0,  -1,  -1,
        -1,   1,   1,   5,   3,   4,   4,   4,
        -2,  -2,   2,   4,   3,   4,   1,   0,
        -1,  -1,  -4,   4,   2,  -2,  -1,   2,
        -3,   0,  -1,   1,  -2,  -2,   0,   0,
        -1,  -4,   2, -14,  -9,   0,   7,  -1,
         7,  10,  -3,   0,   0,   6,   2,   0
    },
    // Rook
    {
         4,   4,   2,   3,   2,   1,   2,   3,
         0,  -1,   0,   0,  -1,   0,   1,   1,
         3,   5,   2,   4,   3,   3,   2,   2,
         3,   3,   2,   3,   4,   4,   2,   3,
        -2,   0,   0,  -1,  -1,  -1,   2,  -1,
        -7,   1,  -4,  -4,  -4,  -4,   4,  -1,
        -8,  -2,  -4,  -3,  -2,  -3,  -1,  -4,
        -4,   4,   1,   6,   9,   4,   2, -19
    },
    // Queen
    {
        -1,   1,   1,   1,   1,   1,   1,   1,
         0,  -1,   0,   1,   0,   1,   2,   3,
        -1,   0,  -1,   0,   1,   1,   1,   4,
         1,   0,  -1,  -3,  -2,   0,   2,   2,
         1,  -3,  -3,  -4,  -5,  -2,   1,   4,
        -2,  -2,   0,  -6,  -1,  -1,   2,   0,
         1,   4,   3,   3,   5,   6,  -2,  -1,
         0,   1,   1,   6,  -1,  -3,  -3,   1
    },
    // King
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   1,   1,   0,
         0,   0,   0,   0,   0,   2,   2,   0,
         0,   0,   0,   0,   0,   2,   2,   0,
         0,   0,   0,   0,   0,   2,   1,  -2,
         0,   0,   0,   0,   0,   0,   1,  -5,
         0,   0,   0,   0,   0,  -2,   8,   7,
         0,   0,   0,   0,   0,  -8,   3,  -7
    }
  },
  // Bucket 1 (Center King)
  {
    // Pawn
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,  -1,  -1,   0,   0,  -1,   0,   0,
         1,  -2,  -1,  -1,   0,   0,   1,   2,
         3,   4,  -6,   1,   2,   1,   2,   5,
        -2,   3,   4,  -2,  -2,  -1,   2,  -5,
        -1,   0,  -1,  -8,  -5,  -4,   4,  -6,
       -10,  -5,  -5,  -6, -13,   3,  -1,  -5,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    // Knight
    {
        -1,   0,   0,   0,   0,   0,   0,  -1,
         0,   0,   1,   0,   0,   0,   0,   0,
         0,   1,   0,   1,   1,   0,   1,   0,
         1,   1,   0,   5,   1,   1,   0,   1,
        -1,   0,   4,   0,   0,   2,   1,   1,
       -10,  -3,  -2,   0,   2,  -1,   1,  -5,
        -1,  -1,  -2,   4,  -1,  -1,   0,  -1,
         0,   0,   0,  -1,   0,   0,  -2,   0
    },
    // Bishop
    {
         0,   0,   0,   0,   0,   0,   0,   0,
        -1,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   1,   1,   0,   1,   1,
         0,  -2,   0,   1,   0,   0,  -1,   0,
         0,   0,  -5,  -1,   0,  -2,   0,   2,
        -2,   2,   0,   3,  -2,  -2,   0,  -2,
         0,   3,   0,  -6,  -3,  -1,   5,   2,
         1,   0,  -2,   0,   0,  -3,   0,   1
    },
    // Rook
    {
         1,   1,   1,   0,   0,   0,   1,   1,
         0,   0,   0,   0,   0,   0,   0,   1,
         1,   1,   0,   0,   1,   0,   1,   0,
         1,   0,   0,   0,   0,   0,   1,   2,
         0,   0,   0,  -1,   0,   0,   0,  -1,
        -2,   0,  -2,  -1,   0,  -1,  -1,   0,
        -4,  -1,  -1,  -2,   0,  -2,   0,  -3,
         1,   2,  -1,  -2,  -1,  -6,  -6,   6
    },
    // Queen
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,  -2,   0,   0,   0,   0,   0,   0,
        -1,   0,  -1,   0,   0,   0,   1,   0,
         0,  -1,  -1,  -3,  -1,   0,  -1,   2,
        -1,  -1,  -4,  -7,  -3,  -2,   1,   0,
        -1,   0,  -1,  -3,  -1,  -1,   1,   0,
         0,   0,   6,   3,   8,  -1,   0,   0,
         0,   1,  -2,   7,  -3,  -2,  -1,   0
    },
    // King
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   1,   0,   0,   0,
         0,   0,   0,   0,   2,   0,   0,   0,
         0,   0,   0,   0,   1,   0,   0,   0,
         0,   0,   0,   0,   1,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,  -8,   0,   0,   0,
         0,   0,   0,   0,  -5,   0,   0,   0
    }
  }
};

constexpr int PST_EG[2][6][64] = {
  // Bucket 0 (Wing/Castled King)
  {
    // Pawn
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,  -1,   0,   2,   3,   0,   1,  -2,
        10,   4,   1,   1,   3,   3,   4,   2,
         9,   4,   3,  -1,  -1,   4,   6,   4,
         3,  -2,  -4,  -7,  -6,  -4,  -2,  -7,
        -3,  -4,  -1,  -1,  -3,   1,  -6, -12,
        -2,   2,   3,  -1,   5,   5,  -4, -11,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    // Knight
    {
        -1,   0,  -1,   0,   0,  -1,   0,  -1,
         0,  -1,   1,   1,   1,   0,   0,   0,
        -1,  -1,   5,   3,   3,   4,   2,   2,
        -1,  -1,   0,   3,   3,   5,   0,   3,
        -2,  -2,   1,   3,   4,   5,   0,   1,
        -5,  -3,  -2,   0,   1,  -4,  -2,   1,
        -2,  -1,  -4,  -7,  -3,  -3,  -1,  -3,
        -1,  -3,   0,   1,  -2,  -1,   0,   0
    },
    // Bishop
    {
        -1,  -1,  -1,  -1,   0,  -1,   0,  -1,
        -1,  -2,  -1,  -1,   0,   0,  -1,   0,
        -1,  -1,   1,   3,   2,   4,   3,   1,
        -2,   0,   1,   4,   4,   4,   3,  -1,
        -2,  -1,   3,   2,   2,   3,   0,  -2,
        -2,  -1,   2,   3,   3,  -1,  -3,   0,
         0,  -5,  -3,  -2,  -4,  -4,  -9,  -2,
         2,   3,  -2,   2,   2,  -1,  -1,   0
    },
    // Rook
    {
         7,   6,   4,   3,   4,   3,   4,   5,
         2,   1,  -3,  -1,  -2,  -1,   0,   0,
         4,   3,   0,   1,   2,   2,   1,   1,
         3,   3,  -1,   0,   1,   1,   1,   1,
        -1,   0,  -2,  -2,  -2,   1,   0,  -2,
        -2,  -1,  -5,  -5,  -5,  -5,  -3,  -3,
        -1,   0,  -4,  -4,  -2,  -4,  -2,  -2,
         6,   1,  -3,  -5,  -5,  -3,   2,   1
    },
    // Queen
    {
        -1,   1,   1,   1,   1,   1,   1,   0,
         0,   0,   0,   1,   1,   1,   1,   1,
        -1,   0,   0,   1,   1,   0,   0,   2,
         1,   1,   0,  -1,  -1,   1,   1,   1,
         0,   0,   1,   0,  -1,   0,   0,   1,
         0,   0,   0,   1,   1,  -1,  -1,   0,
         0,   1,  -1,   1,  -1,  -2,  -2,   0,
        -1,   0,  -1,   0,   0,  -2,  -2,   0
    },
    // King
    {
         0,   0,   0,   0,   0,   1,   1,  -2,
         0,   0,   0,   0,   0,   6,   3,   0,
         0,   0,   0,   0,   0,  10,  10,   2,
         0,   0,   0,   0,   0,   9,   7,   2,
         0,   0,   0,   0,   0,   5,   4,  -4,
         0,   0,   0,   0,   0,  -2,  -2, -10,
         0,   0,   0,   0,   0,  -2,  -2,  -9,
         0,   0,   0,   0,   0,  -4,  -6, -15
    }
  },
  // Bucket 1 (Center King)
  {
    // Pawn
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,  -1,  -1,   0,   1,  -1,   0,  -1,
         2,   0,   0,   0,   1,   2,   2,   2,
         5,   1,   2,  -1,   2,   1,   5,   5,
         3,   0,  -4,  -5,  -2,  -5,   2,   2,
        -6,  -1,  -1,  -2,   3,  -1,  -3,  -5,
         1,   0,   2,   1,   2,  -2,  -2,  -4,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    // Knight
    {
        -1,   0,   0,   0,   0,   0,   0,  -1,
         0,   0,   1,   0,   0,   0,   0,   0,
         0,   1,   1,   2,   1,   1,   0,   0,
         0,   1,   1,   2,   2,   1,   1,   0,
         0,   0,   1,   2,   2,   1,   1,   0,
        -1,   0,   2,   1,   1,  -1,  -1,  -1,
        -1,  -1,  -1,  -5,  -3,  -1,   0,  -1,
         0,   0,   0,   0,   0,   0,   0,   0
    },
    // Bishop
    {
         0,   0,   0,   0,  -1,   0,   0,   0,
         0,   1,   0,  -1,   0,   0,   0,   0,
         0,   0,   0,   1,   1,   1,   1,   0,
        -1,   0,   2,   1,   2,   1,   1,  -1,
        -1,  -1,   3,   0,   2,   2,   0,   0,
        -1,   0,   1,   1,   2,   0,   1,   0,
         0,  -2,  -1,  -1,  -4,  -2,  -1,  -1,
         0,   0,   0,   0,   1,  -1,   0,   0
    },
    // Rook
    {
         3,   2,   1,   0,   0,   1,   3,   2,
         1,   0,  -1,  -1,   1,   0,   0,   2,
         1,   1,   0,   0,   1,   0,   1,   0,
         2,   1,   0,   0,   0,   0,   1,   1,
         0,   0,   1,  -1,   0,   0,   1,  -1,
        -1,  -1,  -1,  -2,  -1,  -1,  -2,  -1,
        -1,  -1,  -1,  -2,   0,  -1,   0,  -1,
         3,   1,  -1,  -3,   0,  -2,   1,  -3
    },
    // Queen
    {
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,   0,   0,   0,   0,   0,   0,
         0,   0,  -1,   0,   0,  -1,   0,   0,
         0,   0,  -1,   0,   0,  -1,   0,   0
    },
    // King
    {
         0,   0,   0,   0,   1,   0,   0,   0,
         0,   0,   0,   0,   5,   0,   0,   0,
         0,   0,   0,   0,   7,   0,   0,   0,
         0,   0,   0,   0,   7,   0,   0,   0,
         0,   0,   0,   0,   3,   0,   0,   0,
         0,   0,   0,   0,  -5,   0,   0,   0,
         0,   0,   0,   0,  -6,   0,   0,   0,
         0,   0,   0,   0, -11,   0,   0,   0
    }
  }
};

constexpr WPair ISOLATED        = { -13,  -10};
constexpr WPair DOUBLED         = {  -9,  -19};
constexpr WPair CONNECTED       = {   4,    5};
constexpr WPair BACKWARD        = {  -9,   -5};
constexpr WPair PASSED[8]       = {{0,0},{  -3,   -4},{ -18,   -5},{ -18,   12},{  14,   44},{  70,  106},{ 105,  204},{0,0}};
constexpr WPair PASSER_SUPP     = {  11,    9};
constexpr WPair PASSER_EK_DIST  = {   3,    7};
constexpr WPair PASSER_OK_DIST  = {  -1,   -7};
constexpr WPair PASSER_BLOCKED  = {  -5,   -8};
constexpr WPair PASSER_STOP_OWN = {   7,    8};
constexpr WPair PASSER_STOP_OPP = {  -2,   -3};
constexpr WPair CONN_PASSERS    = {   0,   27};
constexpr WPair ROOK_BEHIND_OWN = {   9,   22};
constexpr WPair ROOK_BEHIND_OPP = { -42,  -23};

constexpr WPair OUTPOST         = {  22,   14};
constexpr WPair BISHOP_PAIR     = {  16,   62};
constexpr WPair ROOK_SEMI_OPEN  = {  17,   -1};
constexpr WPair ROOK_OPEN       = {  25,   10};
constexpr WPair ROOK_7TH        = {  36,   12};
constexpr WPair ROOK_BATTERY    = {  24,    0};
constexpr WPair UNDEV_MINOR     = { -20,  -14};
constexpr WPair UNCASTLED_KING  = {  -7,  -23};
constexpr WPair CENTER_CTRL     = {   3,    3};
constexpr WPair SPACE_FIELD     = {  11,    0};
constexpr WPair KNIGHT_PAWN_AFF = {   1,    3};
constexpr WPair ROOK_PAWN_AFF   = { -10,    5};
constexpr WPair KNIGHT_PAIR     = {  -3,   -6};
constexpr WPair ROOK_PAIR       = {  -1,  -14};
constexpr WPair BAD_BISHOP_RAM  = {  -6,  -13};
constexpr WPair Q_VS_2R         = {  93,  -15};

constexpr WPair MOB_N[9] = {
    { -17,   -4},{ -18,  -12},{ -11,  -10},{  -6,   -6},{   0,    0},{   5,    6},{  10,    7},
    {  12,    8},{   4,    4}
};
constexpr WPair MOB_B[14] = {
    { -20,  -12},{ -18,  -16},{  -7,  -18},{  -5,  -13},{  -2,   -8},{  -1,   -3},{   0,    0},
    {   2,   -3},{   1,    0},{   1,   -3},{  -1,   -3},{  -2,   -5},{  -4,   -6},{  -4,   -7}
};
constexpr WPair MOB_R[15] = {
    { -18,   -4},{ -12,   -8},{ -10,   -9},{  -5,   -8},{  -6,   -5},{  -2,   -3},{  -2,    0},
    {   0,    0},{   1,    2},{   1,    3},{   1,    1},{   1,    1},{   0,    3},{   0,    4},
    {   0,   -1}
};
constexpr WPair MOB_Q[28] = {
    {   1,   -2},{  -1,   -2},{  -2,   -3},{  -2,   -4},{  -1,   -4},{  -1,   -4},{   1,   -3},
    {   2,   -3},{   2,   -3},{   2,   -2},{   3,   -1},{   3,   -1},{   2,   -1},{   1,   -1},
    {   0,    0},{   0,    0},{   0,   -1},{   1,   -1},{   1,   -1},{   1,   -2},{   0,   -3},
    {   0,   -3},{   1,   -2},{   0,   -3},{   0,   -3},{   0,   -3},{   0,   -2},{   0,   -2}
};

constexpr WPair THR_PAWN_MINOR  = { -38,  -25};
constexpr WPair THR_PAWN_ROOK   = { -36,  -11};
constexpr WPair THR_PAWN_QUEEN  = { -34,    0};
constexpr WPair THR_MINOR_ROOK  = { -41,    0};
constexpr WPair THR_MINOR_QUEEN = { -33,    0};
constexpr WPair THR_ROOK_QUEEN  = { -45,    0};
constexpr WPair HANGING_PAWN    = { -12,  -32};
constexpr WPair HANGING_PIECE   = { -15,  -24};
constexpr WPair PINNED_QUIET    = { -12,   -8};
constexpr WPair PINNED_ATTACKED = {  -8,   -9};
constexpr WPair XRAY_TENSION    = {   7,   13};

constexpr WPair CDF_STRESS_1D   = { -11,  -40};
constexpr WPair KTE_OVERLOAD_2D = { -20,   -6};
constexpr WPair CDF_KR_UNDEF    = {  -5,    0};

constexpr WPair SHELTER_R2      = {  18,  -11};
constexpr WPair SHELTER_R3      = {   7,   -7};
constexpr WPair SHELTER_SEMI    = { -10,    0};
constexpr WPair SHELTER_OPEN    = { -14,    0};
constexpr WPair PAWN_STORM      = {  -8,    0};
constexpr WPair KING_FLUX       = { -13,  -26};
constexpr WPair KING_DANGER_Q   = { -46,    0};
constexpr WPair EG_KPAWN_DIST   = { -68,  -18};
constexpr WPair TEMPO           = {19, 5};

}  // namespace W
}  // namespace boring::NNUEv2::Tensegrity

#endif  // TENSEGRITY_WEIGHTS_H

// ============================================================================
// SECTION: nnue_v2.h
// ============================================================================
// Tensegrity 4.0 — Ultra-Fast Bitboard Structural-Stress, 2-Bucket King-Relative
// Mirrored PST, Kaufman Imbalance, KingPawnHash, Nonlinear Mobility, Soft X-Ray,
// Multi-Attacker King Danger & Fortress/Endgame-Suite Evaluator (GPL-3.0-or-later).

#ifndef FORGE_NNUE_V2_H
#define FORGE_NNUE_V2_H



namespace boring::NNUEv2 {

namespace Tensegrity {

// Exact linear feature IDs for Grand Texel v4 tuning (896 MG/EG pairs + Phased Tempo)
enum FeatId : int {
    F_MAT_P = 0, F_MAT_N, F_MAT_B, F_MAT_R, F_MAT_Q,
    // 2 King-Zone Buckets (0=Wing, 1=Center) x 6 pieces x 64 squares = 768 entries -> 5..772
    F_PST_BASE = 5,

    // Pawns (19)
    F_ISO = F_PST_BASE + 768, F_DBL, F_CONN, F_BACKWARD,
    F_PASS1, F_PASS2, F_PASS3, F_PASS4, F_PASS5, F_PASS6,
    F_PASS_SUPP, F_PASS_EK, F_PASS_OK, F_PASS_BLK,
    F_PASS_STOP_OWN, F_PASS_STOP_OPP, F_CONN_PASSERS,
    F_ROOK_BEH_OWN, F_ROOK_BEH_OPP,

    // Pieces, Kaufman Imbalance, Development, Center & Space (16)
    F_OUTPOST, F_BPAIR, F_ROOK_SEMI, F_ROOK_OPEN, F_ROOK_7TH, F_ROOK_BATTERY,
    F_UNDEV_MINOR, F_UNCASTLED_K, F_CENTER_CTRL, F_SPACE,
    F_KNIGHT_PAWN_AFF, F_ROOK_PAWN_AFF, F_KNIGHT_PAIR, F_ROOK_PAIR,
    F_BAD_BISHOP_RAM, F_Q_VS_2R,

    // Nonlinear Mobility LUTs (9 + 14 + 15 + 28 = 66)
    F_MOB_N_BASE,
    F_MOB_B_BASE = F_MOB_N_BASE + 9,
    F_MOB_R_BASE = F_MOB_B_BASE + 14,
    F_MOB_Q_BASE = F_MOB_R_BASE + 15,

    // Threats, pins & soft X-ray tension (11)
    F_THR_PM = F_MOB_Q_BASE + 28,
    F_THR_PR, F_THR_PQ, F_THR_MR, F_THR_MQ, F_THR_RQ,
    F_HANG_P, F_HANG_PC, F_PIN_Q, F_PIN_A, F_XRAY_TENSION,

    // Tensegrity Structural Core (3)
    F_CDF_1D, F_KTE_2D, F_CDF_KR_UNDEF,

    // Nonlinear King Safety, Pawn Storm & Endgame King-to-Pawns (8)
    F_SHEL_R2, F_SHEL_R3, F_SHEL_SEMI, F_SHEL_OPEN,
    F_PAWN_STORM, F_KING_FLUX, F_KING_DANGER_Q, F_EG_KPAWN_DIST,

    FEAT_PAIR_NB
};

static_assert(FEAT_PAIR_NB == 896, "Update FEAT_PAIR_NB if feature layout changes");

inline bool is_scaled_100(int id) {
    return id == F_CDF_1D || id == F_KTE_2D || id == F_KING_FLUX
        || id == F_KING_DANGER_Q || id == F_EG_KPAWN_DIST;
}

struct SparseEntry {
    int16_t id;
    int16_t coeff;
};

struct FeatExtract {
    static constexpr int MAX_ENTRIES = 160;
    SparseEntry entries[MAX_ENTRIES];
    int         count    = 0;
    int         phase    = 0;
    int         egAdj    = 0;
    int         scalePct = 100;
    bool        deadDraw = false;

    void add(int id, int coeff) {
        if (coeff == 0)
            return;
        for (int i = 0; i < count; ++i) {
            if (entries[i].id == id) {
                entries[i].coeff = int16_t(entries[i].coeff + coeff);
                return;
            }
        }
        if (count < MAX_ENTRIES)
            entries[count++] = {int16_t(id), int16_t(coeff)};
    }
};

struct Trace {
    PScore matPst      = 0;
    PScore pawns       = 0;
    PScore mobility    = 0;
    PScore stress      = 0;
    PScore kingDanger  = 0;
    PScore spaceCenter = 0;
    PScore threatsXray = 0;
    PScore egKpawn     = 0;
    int    endgameAdj  = 0;
    int    scalePct    = 100;
    int    worstSq[COLOR_NB]     = {int(SQ_NONE), int(SQ_NONE)};
    int    worstStress[COLOR_NB] = {0, 0};
    int    worstDuties[COLOR_NB] = {0, 0};
    int    kAtkCnt[COLOR_NB]     = {0, 0};
    int    phase                 = 0;
    int    finalWhitePov         = 0;
    int    finalStmPov           = 0;
};

// 64-byte cache-line-aligned King-Pawn Hash Entry (1024 entries = 64 KB per thread)
struct alignas(64) KingPawnEntry {
    uint64_t key;
    uint64_t passedW;
    uint64_t passedB;
    PScore   pawnScore;     // Pawn Mat+PST + ISO/DBL/CONN/BACK/PASSED/SUPP/EK/OK/CONN_PASSERS
    PScore   shelterScore;  // SHELTER_R2/R3/SEMI/OPEN + PAWN_STORM (applied when phase >= 4)
    int16_t  sumDistW;
    int16_t  sumDistB;
    uint8_t  ramLight[2];
    uint8_t  ramDark[2];
    uint8_t  pawnCnt;
    uint8_t  pad[19];
};
static_assert(sizeof(KingPawnEntry) == 64);

constexpr size_t KP_HASH_SIZE = 1024;
constexpr size_t KP_HASH_MASK = KP_HASH_SIZE - 1;

inline KingPawnEntry* kp_table() {
    static thread_local KingPawnEntry table[KP_HASH_SIZE] = {};
    return table;
}

// Precomputed packed-score PST table for O(1) 32-bit lookup
struct PackedPST {
    PScore p[2][6][64];
    constexpr PackedPST() : p{} {
        for (int kb = 0; kb < 2; ++kb)
            for (int pt = 0; pt < 6; ++pt)
                for (int sq = 0; sq < 64; ++sq) {
                    const int m = (pt < 5 ? W::MAT_MG[pt + 1] : 0) + W::PST_MG[kb][pt][sq];
                    const int e = (pt < 5 ? W::MAT_EG[pt + 1] : 0) + W::PST_EG[kb][pt][sq];
                    p[kb][pt][sq] = S(m, e);
                }
    }
};
constexpr PackedPST PPST{};

constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr int ASSET_WEIGHT[PIECE_TYPE_NB] = {0, 26, 78, 82, 125, 210, 0};
constexpr int FLUX_WEIGHT[4]              = {20, 20, 32, 52};

constexpr uint16_t INV_CAP7[21] = {
    110, 99, 89, 81, 75, 69, 65, 60, 57, 53, 51, 48, 46, 44, 42, 40, 38, 37, 35, 34, 33
};
constexpr uint16_t INV_PAWNS_100[17] = {
    0, 100, 50, 33, 25, 20, 17, 14, 13, 11, 10, 9, 8, 8, 7, 7, 6
};

constexpr Bitboard CENTER_FILES = 0x3C3C3C3C3C3C3C3CULL;
constexpr Bitboard CENTER16     = 0x00003C3C3C3C0000ULL;
constexpr Bitboard LIGHT_SQ     = 0x55AA55AA55AA55AAULL;

// King-relative horizontal mirror: folds a..d -> e..h so own king is always on e..h!
// Bucket 0 = Wing/Castled (f/g/h after flip), Bucket 1 = Center (d/e -> e after flip).
inline int king_flip(Square k) { return (int(file_of(k)) <= int(FILE_D)) ? 7 : 0; }
inline int king_bucket(Square k) {
    const int f = int(file_of(k));
    return (f == int(FILE_D) || f == int(FILE_E)) ? 1 : 0;
}
inline int pst_index_k(Color c, Square sq, int flip) {
    return (int(relative_square(c, sq)) ^ 56) ^ flip;
}
inline PScore wmul(WPair w, int k) { return S(w.mg * k, w.eg * k); }

inline std::string sq_str(int sq) {
    if (sq < 0 || sq >= 64)
        return "none";
    std::string s(2, ' ');
    s[0] = char('a' + (sq & 7));
    s[1] = char('1' + (sq >> 3));
    return s;
}

template<bool DoTrace, bool DoExtract, bool UseHash>
inline Value evaluate_impl(const Position& pos, Trace* tr = nullptr, FeatExtract* ex = nullptr) {
    auto add_feat = [&](int id, int coeff) {
        if constexpr (DoExtract) {
            if (ex)
                ex->add(id, coeff);
        }
    };

    const Bitboard occ              = pos.pieces();
    const Bitboard ownAll[COLOR_NB] = {pos.pieces(WHITE), pos.pieces(BLACK)};
    const Bitboard pawns[COLOR_NB]  = {pos.pieces(WHITE, PAWN), pos.pieces(BLACK, PAWN)};
    const Square   ksq[COLOR_NB]    = {pos.king_square(WHITE), pos.king_square(BLACK)};
    const int      kFlip[COLOR_NB]  = {king_flip(ksq[WHITE]), king_flip(ksq[BLACK])};
    const int      kBuck[COLOR_NB]  = {king_bucket(ksq[WHITE]), king_bucket(ksq[BLACK])};
    const Bitboard pinned[COLOR_NB] = {
        pos.blockers_for_king(WHITE) & ownAll[WHITE],
        pos.blockers_for_king(BLACK) & ownAll[BLACK]
    };

    const Bitboard kingRing[COLOR_NB] = {
        attacks_bb<KING>(ksq[WHITE]) | square_bb(ksq[WHITE]),
        attacks_bb<KING>(ksq[BLACK]) | square_bb(ksq[BLACK])
    };

    // -------------------------------------------------------------------------
    // KING-PAWN HASH LOOKUP (caches all pawn Mat+PST+struct + shelter + storm +
    // passedBB + rammed pawns + king-to-all-pawns distances in 1 cache line!)
    // -------------------------------------------------------------------------
    KingPawnEntry  localKP{};
    KingPawnEntry* kp = &localKP;
    bool           kpHit = false;

    if constexpr (UseHash && !DoTrace && !DoExtract) {
        uint64_t kpKey = pos.pawn_key()
                       ^ (uint64_t(ksq[WHITE]) * 0x9E3779B97F4A7C15ULL)
                       ^ (uint64_t(ksq[BLACK]) * 0xBF58476D1CE4E5B9ULL);
        if (kpKey == 0) kpKey = 1ULL;
        kp = &kp_table()[(kpKey ^ (kpKey >> 17)) & KP_HASH_MASK];
        if (kp->key == kpKey) {
            kpHit = true;
        } else {
            kp->key = kpKey;
        }
    }

    if (!kpHit) {
        PScore   pScore  = 0;
        PScore   shScore = 0;
        Bitboard passW = 0, passB = 0;
        const Bitboard pAtkAll[2] = {
            pawn_attacks_bb<WHITE>(pawns[WHITE]),
            pawn_attacks_bb<BLACK>(pawns[BLACK])
        };

        for (int ci = 0; ci < 2; ++ci) {
            const Color    c      = Color(ci);
            const Color    them   = ~c;
            const int      sign   = (c == WHITE) ? 1 : -1;
            const Bitboard ownP   = pawns[c];
            const Bitboard enemyP = pawns[them];
            const int      flip   = kFlip[c];
            const int      kb     = kBuck[c];
            const Bitboard enemyPA = pAtkAll[1 - ci];

            PScore sMat = 0, sPwn = 0, sSh = 0;
            Bitboard passC = 0;

            for (Bitboard b = ownP; b;) {
                const Square sq  = pop_lsb(b);
                const int    idx = pst_index_k(c, sq, flip);
                sMat += PPST.p[kb][0][idx];
                add_feat(F_MAT_P, sign);
                add_feat(F_PST_BASE + (kb * 384) + idx, sign);

                const File     f      = file_of(sq);
                const Bitboard adj    = adjacent_files_bb(f);
                const Bitboard adjOwn = ownP & adj;
                const bool     isIso  = (adjOwn == 0);
                if (isIso) { sPwn += PScore(W::ISOLATED); add_feat(F_ISO, sign); }
                if (ownP & forward_file_bb(c, sq)) { sPwn += PScore(W::DOUBLED); add_feat(F_DBL, sign); }
                const Bitboard support = (pawn_attacks_bb(them, sq) | (adj & rank_bb(sq))) & ownP;
                const bool     isConn  = (support != 0);
                if (isConn) {
                    sPwn += PScore(W::CONNECTED);
                    add_feat(F_CONN, sign);
                } else if (!isIso) {
                    const Square   stop   = (c == WHITE) ? Square(int(sq) + 8) : Square(int(sq) - 8);
                    const Bitboard behind = ~forward_ranks_bb(c, rank_of(sq));
                    if ((enemyPA & square_bb(stop)) && !(adjOwn & behind)) {
                        sPwn += PScore(W::BACKWARD);
                        add_feat(F_BACKWARD, sign);
                    }
                }

                if (!(enemyP & passed_pawn_span(c, sq))) {
                    passC |= square_bb(sq);
                    const int r = int(relative_rank(c, sq));
                    sPwn += PScore(W::PASSED[r]);
                    if (r >= 1 && r <= 6) add_feat(F_PASS1 + r - 1, sign);
                    if (isConn) { sPwn += PScore(W::PASSER_SUPP); add_feat(F_PASS_SUPP, sign); }
                    if (r >= 3) {
                        const Square ahead = (c == WHITE) ? Square(int(sq) + 8) : Square(int(sq) - 8);
                        const int    ekd   = distance<Square>(ksq[them], ahead);
                        const int    okd   = distance<Square>(ksq[c], ahead);
                        const int    w     = r - 2;
                        sPwn += wmul(W::PASSER_EK_DIST, ekd * w) + wmul(W::PASSER_OK_DIST, okd * w);
                        add_feat(F_PASS_EK, sign * ekd * w);
                        add_feat(F_PASS_OK, sign * okd * w);
                    }
                }
            }

            if (more_than_one(passC)) {
                const Bitboard adjPass = passC & (shift<EAST>(passC) | shift<NORTH_EAST>(passC) | shift<SOUTH_EAST>(passC));
                const int cpCnt = popcount(adjPass);
                if (cpCnt) { sPwn += wmul(W::CONN_PASSERS, cpCnt); add_feat(F_CONN_PASSERS, sign * cpCnt); }
            }

            if (c == WHITE) passW = passC;
            else            passB = passC;

            // Rammed (blocked by enemy pawn) own pawns by square color (for Bad Bishop)
            const Bitboard rammed = (c == WHITE) ? (ownP & shift<SOUTH>(enemyP))
                                                 : (ownP & shift<NORTH>(enemyP));
            kp->ramLight[ci] = uint8_t(popcount(rammed & LIGHT_SQ));
            kp->ramDark[ci]  = uint8_t(popcount(rammed & ~LIGHT_SQ));

            // King pawn shelter + enemy pawn storm (cached; applied in Pass 2 only when phase >= 4)
            const int kf = int(file_of(ksq[c]));
            const int f0 = std::max(0, kf - 1);
            const int f1 = std::min(7, kf + 1);
            int stormSum = 0;
            for (int f = f0; f <= f1; ++f) {
                const Bitboard fbb = file_bb(File(f));
                const Bitboard fp  = ownP & fbb;
                const Bitboard ep  = enemyP & fbb;
                if (fp) {
                    const Square psq = (c == WHITE) ? lsb(fp) : msb(fp);
                    const int    r   = int(relative_rank(c, psq));
                    if (r == 1)      sSh += PScore(W::SHELTER_R2);
                    else if (r == 2) sSh += PScore(W::SHELTER_R3);
                } else {
                    sSh += ep ? PScore(W::SHELTER_SEMI) : PScore(W::SHELTER_OPEN);
                }
                if (ep) {
                    const Square esq = (them == WHITE) ? msb(ep) : lsb(ep);
                    const int    er  = int(relative_rank(them, esq));
                    if (er >= 3) stormSum += (er - 2);
                }
            }
            if (stormSum) sSh += wmul(W::PAWN_STORM, stormSum);

            pScore  += (c == WHITE) ? (sMat + sPwn) : -(sMat + sPwn);
            shScore += (c == WHITE) ? sSh : -sSh;
            if constexpr (DoTrace) {
                if (tr) {
                    tr->matPst += (c == WHITE) ? sMat : -sMat;
                    tr->pawns  += (c == WHITE) ? sPwn : -sPwn;
                }
            }
        }

        const Bitboard allP = pawns[WHITE] | pawns[BLACK];
        int sdW = 0, sdB = 0;
        for (Bitboard b = allP; b;) {
            const Square sq = pop_lsb(b);
            sdW += distance<Square>(ksq[WHITE], sq);
            sdB += distance<Square>(ksq[BLACK], sq);
        }
        kp->passedW      = passW;
        kp->passedB      = passB;
        kp->pawnScore    = pScore;
        kp->shelterScore = shScore;
        kp->sumDistW     = int16_t(sdW);
        kp->sumDistB     = int16_t(sdB);
        kp->pawnCnt      = uint8_t(popcount(allP));
    }

    const Bitboard passedBB[COLOR_NB] = {kp->passedW, kp->passedB};
    const int      totPawns           = int(kp->pawnCnt);

    // Compact per-side non-king non-pawn piece list
    Square   sqList[COLOR_NB][16];
    uint8_t  ptList[COLOR_NB][16];
    Bitboard atkList[COLOR_NB][16];
    int      nList[COLOR_NB] = {0, 0};

    Bitboard atkBy[COLOR_NB][PIECE_TYPE_NB] = {};
    Bitboard allAtk[COLOR_NB]               = {};
    Bitboard dblAtk[COLOR_NB]               = {};
    Bitboard relAllAtk[COLOR_NB]            = {};
    Bitboard relDblAtk[COLOR_NB]            = {};
    Bitboard relNonKingAtk[COLOR_NB]        = {};
    Bitboard relNonKingDbl[COLOR_NB]        = {};
    Bitboard relPAtk[COLOR_NB]              = {};

    PScore score = kp->pawnScore;
    int    phase = 0;
    int    nCnt[2] = {}, bCnt[2] = {}, rCnt[2] = {}, qCnt[2] = {};

    // -------------------------------------------------------------------------
    // PASS 1: Pieces (Material+King-Relative PST, Kaufman Imbalance, Dev,
    //         Rook Batteries, Dynamic Passer Checks & Attack Bitboards)
    // -------------------------------------------------------------------------
    for (int ci = 0; ci < 2; ++ci) {
        const Color    c      = Color(ci);
        const Color    them   = ~c;
        const int      sign   = (c == WHITE) ? 1 : -1;
        const Bitboard ownP   = pawns[c];
        const Bitboard enemyP = pawns[them];
        const Bitboard pinC   = pinned[c];
        const Bitboard homeR  = (c == WHITE) ? rank_bb(RANK_1) : rank_bb(RANK_8);
        const int      flip   = kFlip[c];
        const int      kb     = kBuck[c];
        const int      kbOff  = kb * 384;

        PScore sMat = 0, sPwnDyn = 0;

        const Bitboard pAtk = pawn_attacks_bb(c, ownP);
        const Bitboard kAtk = attacks_bb<KING>(ksq[c]);
        atkBy[c][PAWN] = pAtk;
        atkBy[c][KING] = kAtk;
        allAtk[c]      = pAtk | kAtk;
        dblAtk[c]      = pAtk & kAtk;

        const Bitboard unpinP  = ownP & ~pinC;
        const Bitboard rPAtk   = pawn_attacks_bb(c, unpinP);
        const Bitboard rPLeft  = (c == WHITE) ? shift<NORTH_WEST>(unpinP) : shift<SOUTH_WEST>(unpinP);
        const Bitboard rPRight = (c == WHITE) ? shift<NORTH_EAST>(unpinP) : shift<SOUTH_EAST>(unpinP);
        const Bitboard rPDbl   = rPLeft & rPRight;
        relPAtk[c]             = rPAtk;
        relNonKingAtk[c]       = rPAtk;
        relNonKingDbl[c]       = rPDbl;
        relAllAtk[c]           = rPAtk | kAtk;
        relDblAtk[c]           = rPDbl | (rPAtk & kAtk);

        // Dynamic passed-pawn checks ONLY on passedBB[c] (typically 0..2 bits!)
        for (Bitboard b = passedBB[c]; b;) {
            const Square sq = pop_lsb(b);
            const int    r  = int(relative_rank(c, sq));
            if (r >= 3) {
                const Square ahead = (c == WHITE) ? Square(int(sq) + 8) : Square(int(sq) - 8);
                if (occ & square_bb(ahead)) {
                    const int w = r - 2;
                    sPwnDyn += wmul(W::PASSER_BLOCKED, w);
                    add_feat(F_PASS_BLK, sign * w);
                }
            }
            const Bitboard behindFile = forward_file_bb(them, sq);
            if (pos.pieces(c, ROOK) & behindFile) {
                sPwnDyn += PScore(W::ROOK_BEHIND_OWN);
                add_feat(F_ROOK_BEH_OWN, sign);
            }
            if (pos.pieces(them, ROOK) & behindFile) {
                sPwnDyn += PScore(W::ROOK_BEHIND_OPP);
                add_feat(F_ROOK_BEH_OPP, sign);
            }
        }

        auto push_piece = [&](Square sq, PieceType pt, Bitboard atk) {
            const int k   = nList[c]++;
            sqList[c][k]  = sq;
            ptList[c][k]  = uint8_t(pt);
            atkList[c][k] = atk;
            atkBy[c][pt] |= atk;
            dblAtk[c]    |= (allAtk[c] & atk);
            allAtk[c]    |= atk;
            if (!(pinC & square_bb(sq))) {
                relNonKingDbl[c] |= (relNonKingAtk[c] & atk);
                relNonKingAtk[c] |= atk;
                relDblAtk[c]     |= (relAllAtk[c] & atk);
                relAllAtk[c]     |= atk;
            }
        };

        // Knights
        for (Bitboard b = pos.pieces(c, KNIGHT); b;) {
            const Square sq  = pop_lsb(b);
            const int    idx = pst_index_k(c, sq, flip);
            ++nCnt[ci];
            phase += PHASE_WEIGHT[KNIGHT];
            sMat += PPST.p[kb][1][idx];
            add_feat(F_MAT_N, sign);
            add_feat(F_PST_BASE + kbOff + 64 + idx, sign);

            push_piece(sq, KNIGHT, attacks_bb<KNIGHT>(sq));

            const int r = int(relative_rank(c, sq));
            if (r >= 3 && r <= 5 && (pawn_attacks_bb(them, sq) & ownP)
                && !(enemyP & pawn_attack_span(c, sq))) {
                sMat += PScore(W::OUTPOST);
                add_feat(F_OUTPOST, sign);
            }
        }

        // Bishops + Bad Bishop (rammed own pawns on bishop's color)
        int badB = 0;
        for (Bitboard b = pos.pieces(c, BISHOP); b;) {
            const Square sq  = pop_lsb(b);
            const int    idx = pst_index_k(c, sq, flip);
            ++bCnt[ci];
            phase += PHASE_WEIGHT[BISHOP];
            sMat += PPST.p[kb][2][idx];
            add_feat(F_MAT_B, sign);
            add_feat(F_PST_BASE + kbOff + 128 + idx, sign);

            push_piece(sq, BISHOP, attacks_bb<BISHOP>(sq, occ));
            badB += (square_bb(sq) & LIGHT_SQ) ? int(kp->ramLight[ci]) : int(kp->ramDark[ci]);
        }
        if (bCnt[ci] >= 2) { sMat += PScore(W::BISHOP_PAIR); add_feat(F_BPAIR, sign); }
        if (badB)          { sMat += wmul(W::BAD_BISHOP_RAM, badB); add_feat(F_BAD_BISHOP_RAM, sign * badB); }

        // Development lead: undeveloped minors on home rank
        const int undev = popcount((pos.pieces(c, KNIGHT) | pos.pieces(c, BISHOP)) & homeR);
        if (undev) { sMat += wmul(W::UNDEV_MINOR, undev); add_feat(F_UNDEV_MINOR, sign * undev); }

        // Rooks + doubled rook battery
        const Bitboard rooksC = pos.pieces(c, ROOK);
        for (Bitboard b = rooksC; b;) {
            const Square sq  = pop_lsb(b);
            const int    idx = pst_index_k(c, sq, flip);
            ++rCnt[ci];
            phase += PHASE_WEIGHT[ROOK];
            sMat += PPST.p[kb][3][idx];
            add_feat(F_MAT_R, sign);
            add_feat(F_PST_BASE + kbOff + 192 + idx, sign);

            push_piece(sq, ROOK, attacks_bb<ROOK>(sq, occ));

            const Bitboard fbb = file_bb(sq);
            if (!(ownP & fbb)) {
                if (enemyP & fbb) { sMat += PScore(W::ROOK_SEMI_OPEN); add_feat(F_ROOK_SEMI, sign); }
                else              { sMat += PScore(W::ROOK_OPEN);      add_feat(F_ROOK_OPEN, sign); }
            }
            if (relative_rank(c, sq) == RANK_7) { sMat += PScore(W::ROOK_7TH); add_feat(F_ROOK_7TH, sign); }
        }
        if (rCnt[ci] >= 2) {
            Bitboard rb = rooksC;
            const Square r1 = pop_lsb(rb), r2 = pop_lsb(rb);
            if (file_of(r1) == file_of(r2) && (attacks_bb<ROOK>(r1, ownP | enemyP) & square_bb(r2))) {
                sMat += PScore(W::ROOK_BATTERY);
                add_feat(F_ROOK_BATTERY, sign);
            }
            sMat += PScore(W::ROOK_PAIR);
            add_feat(F_ROOK_PAIR, sign);
        }
        if (nCnt[ci] >= 2) { sMat += PScore(W::KNIGHT_PAIR); add_feat(F_KNIGHT_PAIR, sign); }

        // Kaufman Pawn-Count Affinity for Knights & Rooks (O(1)!)
        const int pDelta = totPawns - 10;
        if (nCnt[ci] && pDelta) {
            sMat += wmul(W::KNIGHT_PAWN_AFF, nCnt[ci] * pDelta);
            add_feat(F_KNIGHT_PAWN_AFF, sign * nCnt[ci] * pDelta);
        }
        if (rCnt[ci] && pDelta) {
            sMat += wmul(W::ROOK_PAWN_AFF, rCnt[ci] * pDelta);
            add_feat(F_ROOK_PAWN_AFF, sign * rCnt[ci] * pDelta);
        }

        // Queens
        for (Bitboard b = pos.pieces(c, QUEEN); b;) {
            const Square sq  = pop_lsb(b);
            const int    idx = pst_index_k(c, sq, flip);
            ++qCnt[ci];
            phase += PHASE_WEIGHT[QUEEN];
            sMat += PPST.p[kb][4][idx];
            add_feat(F_MAT_Q, sign);
            add_feat(F_PST_BASE + kbOff + 256 + idx, sign);

            push_piece(sq, QUEEN, attacks_bb<BISHOP>(sq, occ) | attacks_bb<ROOK>(sq, occ));
        }

        // King PST & uncastled central king risk
        {
            const Square k   = ksq[c];
            const int    idx = pst_index_k(c, k, flip);
            sMat += PPST.p[kb][5][idx];
            add_feat(F_PST_BASE + kbOff + 320 + idx, sign);

            if (pos.pieces(them, QUEEN) && relative_rank(c, k) == RANK_1) {
                const int kf = int(file_of(k));
                if (kf >= int(FILE_D) && kf <= int(FILE_F)) {
                    const int risk = !(ownP & file_bb(File(kf))) ? 2 : 1;
                    sMat += wmul(W::UNCASTLED_KING, risk);
                    add_feat(F_UNCASTLED_K, sign * risk);
                }
            }
        }

        score += (c == WHITE) ? (sMat + sPwnDyn) : -(sMat + sPwnDyn);
        if constexpr (DoTrace) {
            if (tr) {
                tr->matPst += (c == WHITE) ? sMat : -sMat;
                tr->pawns  += (c == WHITE) ? sPwnDyn : -sPwnDyn;
            }
        }
    }

    // Q vs 2R imbalance (O(1))
    if (qCnt[0] == 1 && qCnt[1] == 0 && rCnt[0] == 0 && rCnt[1] == 2) {
        score += PScore(W::Q_VS_2R);
        add_feat(F_Q_VS_2R, 1);
        if constexpr (DoTrace) { if (tr) tr->matPst += PScore(W::Q_VS_2R); }
    } else if (qCnt[1] == 1 && qCnt[0] == 0 && rCnt[1] == 0 && rCnt[0] == 2) {
        score -= PScore(W::Q_VS_2R);
        add_feat(F_Q_VS_2R, -1);
        if constexpr (DoTrace) { if (tr) tr->matPst -= PScore(W::Q_VS_2R); }
    }

    // Cached Shelter + Pawn Storm (applied when phase >= 4)
    if (phase >= 4) {
        score += kp->shelterScore;
        if constexpr (DoTrace) { if (tr) tr->kingDanger += kp->shelterScore; }
        if constexpr (DoExtract) {
            // Re-emit exact shelter & pawn-storm features during Texel extraction
            for (int ci = 0; ci < 2; ++ci) {
                const Color c = Color(ci), them = ~c;
                const int   sign = (c == WHITE) ? 1 : -1;
                const int   kf = int(file_of(ksq[c]));
                int stormSum = 0;
                for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); ++f) {
                    const Bitboard fbb = file_bb(File(f));
                    const Bitboard fp  = pawns[c] & fbb;
                    const Bitboard ep  = pawns[them] & fbb;
                    if (fp) {
                        const int r = int(relative_rank(c, (c == WHITE) ? lsb(fp) : msb(fp)));
                        if (r == 1)      add_feat(F_SHEL_R2, sign);
                        else if (r == 2) add_feat(F_SHEL_R3, sign);
                    } else {
                        add_feat(ep ? F_SHEL_SEMI : F_SHEL_OPEN, sign);
                    }
                    if (ep) {
                        const int er = int(relative_rank(them, (them == WHITE) ? msb(ep) : lsb(ep)));
                        if (er >= 3) stormSum += (er - 2);
                    }
                }
                if (stormSum) add_feat(F_PAWN_STORM, sign * stormSum);
            }
        }
    }

    // -------------------------------------------------------------------------
    // PASS 2: Nonlinear Mobility LUT, Center Control, Soft X-Ray, Threats+Pins,
    //         Lazy-safeMob CDF+KTE Stress, Nonlinear King Danger, Space, PassStop
    // -------------------------------------------------------------------------
    for (int ci = 0; ci < 2; ++ci) {
        const Color    c            = Color(ci);
        const Color    them         = ~c;
        const int      sign         = (c == WHITE) ? 1 : -1;
        const Bitboard ownPcs       = ownAll[c];
        const Bitboard ownP         = pawns[c];
        const Bitboard enemyPAtk    = atkBy[them][PAWN];
        const Bitboard enemyMinAtk  = enemyPAtk | atkBy[them][KNIGHT] | atkBy[them][BISHOP];
        const Bitboard enemyRookAtk = enemyMinAtk | atkBy[them][ROOK];
        const Bitboard enemyAllAtk  = allAtk[them];
        const Bitboard ownAllAtk    = allAtk[c];
        const Bitboard mobArea      = ~ownPcs & ~enemyPAtk;
        const Bitboard pinnedOwn    = pinned[c];
        const Bitboard enemyQR      = pos.pieces(them, QUEEN) | pos.pieces(them, ROOK);

        PScore sMob = 0, sThr = 0, sStress = 0, sKing = 0, sSpc = 0, sPassCtrl = 0;

        uint16_t loadList[16];
        uint8_t  dutyList[16];
        uint32_t loadedMask = 0;

        int centerCtrl = 0;
        int xrayHits   = 0;

        // 2A. Single tight loop over own non-king non-pawn pieces (NO safeMob here — lazy!)
        const int nOwn = nList[c];
        for (int k = 0; k < nOwn; ++k) {
            const Square    sq  = sqList[c][k];
            const PieceType pt  = PieceType(ptList[c][k]);
            const Bitboard  atk = atkList[c][k];
            const int       mob = popcount(atk & mobArea);

            if (pt == KNIGHT) {
                const int m = std::min(mob, 8);
                sMob += PScore(W::MOB_N[m]);
                add_feat(F_MOB_N_BASE + m, sign);
            } else if (pt == BISHOP) {
                const int m = std::min(mob, 13);
                sMob += PScore(W::MOB_B[m]);
                add_feat(F_MOB_B_BASE + m, sign);
            } else if (pt == ROOK) {
                const int m = std::min(mob, 14);
                sMob += PScore(W::MOB_R[m]);
                add_feat(F_MOB_R_BASE + m, sign);
            } else {
                const int m = std::min(mob, 27);
                sMob += PScore(W::MOB_Q[m]);
                add_feat(F_MOB_Q_BASE + m, sign);
            }

            centerCtrl += popcount(atk & CENTER16);

            // Ray-gated 1-blocker Soft X-Ray onto enemy Q/R!
            if (pt >= BISHOP && enemyQR) {
                const Bitboard rayMask = (pt == BISHOP) ? BISHOP_MAGICS[sq].attacks[0]
                                       : (pt == ROOK)   ? ROOK_MAGICS[sq].attacks[0]
                                                        : (BISHOP_MAGICS[sq].attacks[0] | ROOK_MAGICS[sq].attacks[0]);
                if (rayMask & enemyQR & ~atk) {
                    const Bitboard blockers = atk & occ;
                    if (blockers) {
                        const Bitboard xray = (pt == BISHOP ? attacks_bb<BISHOP>(sq, occ ^ blockers)
                                              : pt == ROOK  ? attacks_bb<ROOK>(sq, occ ^ blockers)
                                                            : (attacks_bb<BISHOP>(sq, occ ^ blockers)
                                                               | attacks_bb<ROOK>(sq, occ ^ blockers)))
                                              & ~atk;
                        if (xray & enemyQR)
                            xrayHits += popcount(xray & enemyQR);
                    }
                }
            }
        }

        if (centerCtrl) { sSpc += wmul(W::CENTER_CTRL, centerCtrl); add_feat(F_CENTER_CTRL, sign * centerCtrl); }
        if (xrayHits)   { sThr += wmul(W::XRAY_TENSION, xrayHits);  add_feat(F_XRAY_TENSION, sign * xrayHits); }

        // 2B. O(1) Bitboard Threats, Hanging Pieces & Pins
        {
            const Bitboard nonKingNonPawn = ownPcs & ~ownP & ~square_bb(ksq[c]);
            const Bitboard pThr           = nonKingNonPawn & enemyPAtk;
            if (pThr) {
                const int nM = popcount(pThr & (pos.pieces(c, KNIGHT) | pos.pieces(c, BISHOP)));
                const int nR = popcount(pThr & pos.pieces(c, ROOK));
                const int nQ = popcount(pThr & pos.pieces(c, QUEEN));
                if (nM) { sThr += wmul(W::THR_PAWN_MINOR, nM); add_feat(F_THR_PM, sign * nM); }
                if (nR) { sThr += wmul(W::THR_PAWN_ROOK,  nR); add_feat(F_THR_PR, sign * nR); }
                if (nQ) { sThr += wmul(W::THR_PAWN_QUEEN, nQ); add_feat(F_THR_PQ, sign * nQ); }
            }
            const Bitboard mAtk = atkBy[them][KNIGHT] | atkBy[them][BISHOP];
            const int mR = popcount(pos.pieces(c, ROOK) & mAtk);
            const int mQ = popcount(pos.pieces(c, QUEEN) & mAtk);
            if (mR) { sThr += wmul(W::THR_MINOR_ROOK,  mR); add_feat(F_THR_MR, sign * mR); }
            if (mQ) { sThr += wmul(W::THR_MINOR_QUEEN, mQ); add_feat(F_THR_MQ, sign * mQ); }
            if (pos.pieces(c, QUEEN) & atkBy[them][ROOK]) {
                sThr += PScore(W::THR_ROOK_QUEEN);
                add_feat(F_THR_RQ, sign);
            }

            const Bitboard attackedOwn = (ownPcs & ~square_bb(ksq[c])) & enemyAllAtk;
            const Bitboard hangingBB   = attackedOwn & ~relAllAtk[c];
            if (hangingBB) {
                const int hangP  = popcount(hangingBB & ownP);
                const int hangPc = popcount(hangingBB & ~ownP);
                if (hangP)  { sThr += wmul(W::HANGING_PAWN,  hangP);  add_feat(F_HANG_P,  sign * hangP);  }
                if (hangPc) { sThr += wmul(W::HANGING_PIECE, hangPc); add_feat(F_HANG_PC, sign * hangPc); }
            }

            if (pinnedOwn) {
                const int pinA = popcount(pinnedOwn & enemyAllAtk);
                const int pinQ = popcount(pinnedOwn & ~enemyAllAtk);
                if (pinA) { sThr += wmul(W::PINNED_ATTACKED, pinA); add_feat(F_PIN_A, sign * pinA); }
                if (pinQ) { sThr += wmul(W::PINNED_QUIET,    pinQ); add_feat(F_PIN_Q, sign * pinQ); }
            }

            // 2C. Fast Cached-List CDF + KTE Sole-Defender Load Attribution
            const Bitboard soleDefOwn = attackedOwn & relAllAtk[c] & ~relDblAtk[c];
            int pawnLoad = 0, pawnDuties = 0, kingLoad = 0, kingDuties = 0;

            auto attribute_load = [&](Bitboard sqBit, int addLoad, bool allowKing) {
                if (relPAtk[c] & sqBit) { pawnLoad += addLoad; ++pawnDuties; return; }
                if (allowKing && (atkBy[c][KING] & sqBit)) { kingLoad += addLoad; ++kingDuties; return; }
                for (int k = 0; k < nOwn; ++k) {
                    if ((atkList[c][k] & sqBit) && !(pinnedOwn & square_bb(sqList[c][k]))) {
                        if (!(loadedMask & (1u << k))) {
                            loadedMask |= (1u << k);
                            loadList[k] = uint16_t(addLoad);
                            dutyList[k] = 1;
                        } else {
                            loadList[k] = uint16_t(loadList[k] + addLoad);
                            ++dutyList[k];
                        }
                        return;
                    }
                }
            };

            for (Bitboard b = soleDefOwn; b;) {
                const Square    sq    = pop_lsb(b);
                const Bitboard  sqBit = square_bb(sq);
                const PieceType pt    = type_of(pos.piece_on(sq));
                int             mult  = 128;
                if (dblAtk[them] & sqBit) mult += 58;
                if ((pt >= KNIGHT && (enemyPAtk & sqBit))
                    || (pt >= ROOK && (enemyMinAtk & sqBit))
                    || (pt == QUEEN && (enemyRookAtk & sqBit)))
                    mult += 70;
                attribute_load(sqBit, (ASSET_WEIGHT[pt] * mult) >> 7, true);
            }

            // 2D. O(1) King-Ring Undefended Pressure + KTE King-Ring Sole-Defender Injection
            if (phase >= 4) {
                const Bitboard atkKR   = kingRing[c] & enemyAllAtk;
                const Bitboard krUndef = atkKR & ~relNonKingAtk[c];
                if (krUndef) {
                    const int nU = popcount(krUndef);
                    sStress += wmul(W::CDF_KR_UNDEF, nU);
                    add_feat(F_CDF_KR_UNDEF, sign * nU);
                }
                const Bitboard krSole = atkKR & relNonKingAtk[c] & ~relNonKingDbl[c];
                for (Bitboard b = krSole; b;) {
                    const Bitboard rsqBit = square_bb(pop_lsb(b));
                    attribute_load(rsqBit, (dblAtk[them] & rsqBit) ? 85 : 55, false);
                }
            }

            // 2E. Ultra-fast loadedMask CDF (1-duty) + KTE (2+ duty) with LAZY safeMob!
            int stress1d = 0, stress2d = 0;
            int worstS = 0, worstD = int(SQ_NONE), worstDu = 0;

            if (loadedMask) {
                const Bitboard baseDanger = enemyPAtk | (enemyAllAtk & ~ownAllAtk);
                for (uint32_t m = loadedMask; m;) {
                    const int       k         = __builtin_ctz(m);
                    m &= m - 1;
                    const Square    d         = sqList[c][k];
                    const PieceType dpt       = PieceType(ptList[c][k]);
                    const Bitboard  dBit      = square_bb(d);
                    const bool      dAttacked = bool(enemyAllAtk & dBit);
                    const bool      dUndef    = !(relAllAtk[c] & dBit);

                    // Lazy safeMob (computed ONLY for the 0..2 loaded pieces!)
                    Bitboard dSq = baseDanger;
                    if (dpt == ROOK)       dSq |= enemyMinAtk;
                    else if (dpt == QUEEN) dSq |= enemyRookAtk;
                    const int sm = std::min(20, popcount(atkList[c][k] & ~ownPcs & ~dSq));

                    int defl = 100;
                    if (dAttacked) {
                        defl += 65;
                        if ((dpt >= KNIGHT && (enemyPAtk & dBit))
                            || (dpt >= ROOK && (enemyMinAtk & dBit))
                            || (dpt == QUEEN && (enemyRookAtk & dBit)))
                            defl += 55;
                    }
                    if (dUndef)       defl += 45;
                    if (dpt == QUEEN) defl += 35;
                    else if (dpt == ROOK) defl += 18;

                    const int du      = int(dutyList[k]);
                    const int effLoad = (du >= 2) ? ((int(loadList[k]) * (128 + 58 * (du - 1))) >> 7)
                                                  : int(loadList[k]);
                    const int sUnit   = (effLoad * defl * int(INV_CAP7[sm])) >> 16;
                    const int sSq     = std::min((sUnit * sUnit * 52429) >> 18, 110);
                    if (du >= 2) stress2d += sSq;
                    else         stress1d += sSq;

                    if constexpr (DoTrace) {
                        if (sSq > worstS) { worstS = sSq; worstD = int(d); worstDu = du; }
                    }
                }
            }

            if (pawnLoad > 0) {
                const int eff   = (pawnDuties >= 2) ? ((pawnLoad * (128 + 58 * (pawnDuties - 1))) >> 7) : pawnLoad;
                const int sUnit = (eff * 48 * 53) >> 16;
                const int sSq   = std::min((sUnit * sUnit * 52429) >> 18, 80);
                if (pawnDuties >= 2) stress2d += sSq;
                else                 stress1d += sSq;
            }
            if (kingLoad > 0) {
                const int eff   = (kingDuties >= 2) ? ((kingLoad * (128 + 58 * (kingDuties - 1))) >> 7) : kingLoad;
                const int sUnit = (eff * 68 * 62) >> 16;
                const int sSq   = std::min((sUnit * sUnit * 52429) >> 18, 90);
                if (kingDuties >= 2) stress2d += sSq;
                else                 stress1d += sSq;
                if constexpr (DoTrace) {
                    if (sSq > worstS) { worstS = sSq; worstD = int(ksq[c]); worstDu = kingDuties; }
                }
            }

            stress1d = std::min(stress1d, 140);
            stress2d = std::min(stress2d, 160);
            if (stress1d) {
                sStress += S((W::CDF_STRESS_1D.mg * stress1d) / 100, (W::CDF_STRESS_1D.eg * stress1d) / 100);
                add_feat(F_CDF_1D, sign * stress1d);
            }
            if (stress2d) {
                sStress += S((W::KTE_OVERLOAD_2D.mg * stress2d) / 100, (W::KTE_OVERLOAD_2D.eg * stress2d) / 100);
                add_feat(F_KTE_2D, sign * stress2d);
            }
            if constexpr (DoTrace) {
                if (tr) {
                    tr->worstSq[c]     = worstD;
                    tr->worstStress[c] = worstS;
                    tr->worstDuties[c] = worstDu;
                }
            }
        }

        // 2F. Nonlinear Multi-Attacker King Danger (shelter/storm already cached in kp!)
        if (phase >= 4) {
            const Square   k      = ksq[c];
            const Bitboard ourKR  = kingRing[c];
            int            flux   = 0;
            int            atkCnt = 0;
            const int      nEnemy = nList[them];
            for (int kIdx = 0; kIdx < nEnemy; ++kIdx) {
                const Bitboard hit = atkList[them][kIdx] & ourKR;
                if (hit) {
                    ++atkCnt;
                    const int wi = int(ptList[them][kIdx]) - int(KNIGHT);
                    flux += FLUX_WEIGHT[wi] * popcount(hit);
                }
            }

            const Bitboard weakKR = ourKR & enemyAllAtk & ~ownAllAtk;
            flux += 12 * popcount(weakKR);
            const Bitboard safeChkMask = ~ownAll[them] & ~ownAllAtk;
            if (atkBy[them][KNIGHT] && (attacks_bb<KNIGHT>(k) & atkBy[them][KNIGHT] & safeChkMask)) flux += 26;
            const Bitboard bqAtk = atkBy[them][BISHOP] | atkBy[them][QUEEN];
            const Bitboard rqAtk = atkBy[them][ROOK]   | atkBy[them][QUEEN];
            const Bitboard bChk  = bqAtk ? attacks_bb<BISHOP>(k, occ) : Bitboard(0);
            const Bitboard rChk  = rqAtk ? attacks_bb<ROOK>(k, occ)   : Bitboard(0);
            if (bChk & atkBy[them][BISHOP] & safeChkMask)         flux += 22;
            if (rChk & atkBy[them][ROOK] & safeChkMask)           flux += 32;
            if ((bChk | rChk) & atkBy[them][QUEEN] & safeChkMask) flux += 48;
            if (!qCnt[1 - ci])
                flux = (flux * 3) >> 3;

            flux = std::min(flux, 320);
            if (flux > 0) {
                sKing += S((W::KING_FLUX.mg * flux) / 100, (W::KING_FLUX.eg * flux) / 100);
                add_feat(F_KING_FLUX, sign * flux);

                if (atkCnt >= 2) {
                    const int qDanger = std::min((flux * flux) >> 8, 350);
                    if (qDanger > 0) {
                        sKing += S((W::KING_DANGER_Q.mg * qDanger) / 100, (W::KING_DANGER_Q.eg * qDanger) / 100);
                        add_feat(F_KING_DANGER_Q, sign * qDanger);
                    }
                }
            }
            if constexpr (DoTrace) { if (tr) tr->kAtkCnt[c] = atkCnt; }
        }

        // 2G. Behind-Pawn Safe Central Space Field (MG)
        if (phase >= 10) {
            const Bitboard spaceMask =
                CENTER_FILES & (c == WHITE ? (rank_bb(RANK_2) | rank_bb(RANK_3) | rank_bb(RANK_4))
                                           : (rank_bb(RANK_7) | rank_bb(RANK_6) | rank_bb(RANK_5)));
            const Bitboard behind1 = (c == WHITE) ? shift<SOUTH>(ownP) : shift<NORTH>(ownP);
            const Bitboard behind2 = (c == WHITE) ? shift<SOUTH>(behind1) : shift<NORTH>(behind1);
            const Bitboard safe    = spaceMask & ~ownP & ~enemyPAtk & (ownAllAtk | ~enemyAllAtk);
            const int      sp      = popcount(safe & (behind1 | behind2));
            if (sp) { sSpc += wmul(W::SPACE_FIELD, sp); add_feat(F_SPACE, sign * sp); }
        }

        // 2H. Passed-Pawn Stop-Square Attack Control
        if (passedBB[c]) {
            int ownStop = 0, oppStop = 0;
            for (Bitboard b = passedBB[c]; b;) {
                const Square sq = pop_lsb(b);
                const int    r  = int(relative_rank(c, sq));
                if (r < 2) continue;
                const Bitboard sBit = square_bb((c == WHITE) ? Square(int(sq) + 8) : Square(int(sq) - 8));
                const int      w    = r - 1;
                if (ownAllAtk & sBit)   ownStop += w;
                if (enemyAllAtk & sBit) oppStop += w;
            }
            if (ownStop) { sPassCtrl += wmul(W::PASSER_STOP_OWN, ownStop); add_feat(F_PASS_STOP_OWN, sign * ownStop); }
            if (oppStop) { sPassCtrl += wmul(W::PASSER_STOP_OPP, oppStop); add_feat(F_PASS_STOP_OPP, sign * oppStop); }
        }

        const PScore totSide = sMob + sThr + sStress + sKing + sSpc + sPassCtrl;
        score += (c == WHITE) ? totSide : -totSide;
        if constexpr (DoTrace) {
            if (tr) {
                tr->mobility    += (c == WHITE) ? sMob      : -sMob;
                tr->threatsXray += (c == WHITE) ? sThr      : -sThr;
                tr->stress      += (c == WHITE) ? sStress   : -sStress;
                tr->kingDanger  += (c == WHITE) ? sKing     : -sKing;
                tr->spaceCenter += (c == WHITE) ? sSpc      : -sSpc;
                tr->pawns       += (c == WHITE) ? sPassCtrl : -sPassCtrl;
            }
        }
    }

    // 2I. O(1) Cached Endgame King-to-All-Pawns Proximity (ph <= 8, ZERO loops!)
    if (phase <= 8 && totPawns > 0) {
        const int invP  = int(INV_PAWNS_100[totPawns]);
        const int phMul = 9 - phase;
        const int dW    = (int(kp->sumDistW) * invP * phMul) >> 3;
        const int dB    = (int(kp->sumDistB) * invP * phMul) >> 3;
        const int diff  = dW - dB;
        if (diff) {
            const PScore sEgKP = S((W::EG_KPAWN_DIST.mg * diff) / 100, (W::EG_KPAWN_DIST.eg * diff) / 100);
            score += sEgKP;
            add_feat(F_EG_KPAWN_DIST, diff);
            if constexpr (DoTrace) { if (tr) tr->egKpawn += sEgKP; }
        }
    }

    // -------------------------------------------------------------------------
    // PASS 3: Verified Specialized Endgame & Fortress Suite (Fast-Gated!)
    // -------------------------------------------------------------------------
    const int mgPhase = std::min(phase, 24);
    const int egPhase = 24 - mgPhase;
    int       egAdj   = 0;
    int       scalePct = 100;

    if (mgPhase <= 8 || !pawns[WHITE] || !pawns[BLACK]) {
        const int wP = popcount(pawns[WHITE]), bP = popcount(pawns[BLACK]);
        const int wN = nCnt[0], bN = nCnt[1];
        const int wB = bCnt[0], bB = bCnt[1];
        const int wR = rCnt[0], bR = rCnt[1];
        const int wQ = qCnt[0], bQ = qCnt[1];

        if (wP == 0 && bP == 0 && wR == 0 && bR == 0 && wQ == 0 && bQ == 0) {
            const bool wDead = (wB == 0 && wN <= 2) || (wB == 1 && wN == 0);
            const bool bDead = (bB == 0 && bN <= 2) || (bB == 1 && bN == 0);
            if (wDead && bDead) {
                if constexpr (DoExtract) {
                    if (ex) { ex->deadDraw = true; ex->scalePct = 0; ex->phase = mgPhase; }
                }
                if constexpr (DoTrace) {
                    if (tr) { tr->phase = mgPhase; tr->scalePct = 0; tr->finalWhitePov = 0; tr->finalStmPov = 0; }
                }
                return Value(0);
            }
        }

        if (phase == 0 && (wP + bP) > 0) {
            for (int ci = 0; ci < 2; ++ci) {
                const Color c = Color(ci), them = ~c;
                const int   sign = (c == WHITE) ? 1 : -1;
                for (Bitboard b = passedBB[c]; b;) {
                    const Square sq = pop_lsb(b);
                    if (ownAll[c] & forward_file_bb(c, sq)) continue;
                    const int    r       = int(relative_rank(c, sq));
                    const Square promoSq = make_square(file_of(sq), c == WHITE ? RANK_8 : RANK_1);
                    const int    steps   = std::min(5, 7 - r);
                    const int    tempo   = (pos.side_to_move() == them) ? 1 : 0;
                    if (distance<Square>(ksq[them], promoSq) > steps + tempo)
                        egAdj += sign * (420 + r * 20);
                }
            }
        }

        if (phase <= 6) {
            auto center_dist = [](Square s) {
                const int f = int(file_of(s)), r = int(rank_of(s));
                return std::max(3 - f, f - 4) + std::max(3 - r, r - 4);
            };
            for (Color strong : {WHITE, BLACK}) {
                const Color weak = ~strong;
                if (ownAll[weak] != square_bb(ksq[weak])) continue;
                const int  sign = (strong == WHITE) ? 1 : -1;
                const int  sN   = (strong == WHITE) ? wN : bN;
                const int  sB   = (strong == WHITE) ? wB : bB;
                const int  sR   = (strong == WHITE) ? wR : bR;
                const int  sQ   = (strong == WHITE) ? wQ : bQ;
                const int  sP   = (strong == WHITE) ? wP : bP;
                const bool kbnk    = (sP == 0 && sQ == 0 && sR == 0 && sB == 1 && sN == 1);
                const bool winning = (sQ > 0 || sR > 0 || sB >= 2 || kbnk);
                if (winning) {
                    egAdj += sign * (center_dist(ksq[weak]) * 16 + (14 - distance<Square>(ksq[strong], ksq[weak])) * 8);
                    if (kbnk) {
                        const bool   lightB = bool(pos.pieces(strong, BISHOP) & LIGHT_SQ);
                        const Square c1     = lightB ? SQ_A8 : SQ_A1;
                        const Square c2     = lightB ? SQ_H1 : SQ_H8;
                        const int    dCor   = std::min(distance<Square>(ksq[weak], c1), distance<Square>(ksq[weak], c2));
                        egAdj += sign * ((7 - dCor) * 42);
                    }
                }
            }
        }

        if (mgPhase == 1) {
            for (Color strong : {WHITE, BLACK}) {
                const Color weak = ~strong;
                const int   sB   = (strong == WHITE) ? wB : bB;
                const int   sP   = (strong == WHITE) ? wP : bP;
                if (sB == 1 && sP >= 1 && ownAll[weak] == square_bb(ksq[weak])) {
                    const Bitboard sp   = pawns[strong];
                    const bool     allA = !(sp & ~file_bb(FILE_A));
                    const bool     allH = !(sp & ~file_bb(FILE_H));
                    if (allA || allH) {
                        const Square promo  = make_square(allA ? FILE_A : FILE_H, strong == WHITE ? RANK_8 : RANK_1);
                        const bool   bLight = bool(pos.pieces(strong, BISHOP) & LIGHT_SQ);
                        const bool   pLight = bool(square_bb(promo) & LIGHT_SQ);
                        if (bLight != pLight
                            && (distance<Square>(ksq[weak], promo) <= 1
                                || distance<Square>(ksq[weak], promo) < distance<Square>(ksq[strong], promo)))
                            scalePct = std::min(scalePct, 6);
                    }
                }
            }
        }

        if (mgPhase == 2 && wB == 1 && bB == 1 && wN == 0 && bN == 0 && wR == 0 && bR == 0 && wQ == 0 && bQ == 0) {
            if (bool(pos.pieces(WHITE, BISHOP) & LIGHT_SQ) != bool(pos.pieces(BLACK, BISHOP) & LIGHT_SQ)) {
                const int locked = popcount(pawns[WHITE] & shift<SOUTH>(pawns[BLACK]));
                scalePct = std::min(scalePct, locked >= 2 ? 45 : 65);
            }
        } else if (mgPhase == 6 && wB == 1 && bB == 1 && wR == 1 && bR == 1 && wN == 0 && bN == 0 && wQ == 0 && bQ == 0) {
            if (bool(pos.pieces(WHITE, BISHOP) & LIGHT_SQ) != bool(pos.pieces(BLACK, BISHOP) & LIGHT_SQ)) {
                if (popcount(pawns[WHITE] & shift<SOUTH>(pawns[BLACK])) >= 3)
                    scalePct = std::min(scalePct, 75);
            }
        }

        const int preEval = (mg_val(score) * mgPhase + (eg_val(score) + egAdj) * egPhase) / 24;
        if (preEval != 0) {
            const Color strong   = (preEval > 0) ? WHITE : BLACK;
            const int   sP       = (strong == WHITE) ? wP : bP;
            const int   wNonPawn = wN * 320 + wB * 330 + wR * 500 + wQ * 950;
            const int   bNonPawn = bN * 320 + bB * 330 + bR * 500 + bQ * 950;
            if (sP == 0 && std::abs(wNonPawn - bNonPawn) < 400)
                scalePct = std::min(scalePct, 25);
            const Color weak = ~strong;
            const int   wkP  = (weak == WHITE) ? wP : bP;
            if (mgPhase == 4 && wR == 1 && bR == 1 && sP == 1 && wkP == 0) {
                const Square psq = lsb(pawns[strong]);
                if (int(relative_rank(strong, psq)) <= int(RANK_6)
                    && (forward_file_bb(strong, psq) & square_bb(ksq[weak])))
                    scalePct = std::min(scalePct, 50);
            }
        }

        if (mgPhase <= 8 && !passedBB[WHITE] && !passedBB[BLACK]) {
            if (popcount(pawns[WHITE] & shift<SOUTH>(pawns[BLACK])) >= 4)
                scalePct = std::min(scalePct, 55);
        }
    }

    int eval = (mg_val(score) * mgPhase + (eg_val(score) + egAdj) * egPhase) / 24;
    if (scalePct != 100)
        eval = (eval * scalePct) / 100;

    const int r50 = pos.rule50_count();
    if (r50 > 20)
        eval = (eval * std::max(10, 110 - r50)) / 90;

    if constexpr (DoExtract) {
        if (ex) {
            ex->phase    = mgPhase;
            ex->egAdj    = egAdj;
            ex->scalePct = scalePct;
        }
    }
    if constexpr (DoTrace) {
        if (tr) {
            tr->phase         = mgPhase;
            tr->endgameAdj    = egAdj;
            tr->scalePct      = scalePct;
            tr->finalWhitePov = eval;
        }
    }

    const int tempo = (W::TEMPO.mg * mgPhase + W::TEMPO.eg * egPhase) / 24;
    eval = (pos.side_to_move() == WHITE ? eval : -eval) + tempo;
    eval = std::clamp(eval, int(VALUE_MATED_IN_MAX_PLY + 1), int(VALUE_MATE_IN_MAX_PLY - 1));
    if constexpr (DoTrace) {
        if (tr) tr->finalStmPov = eval;
    }
    return Value(eval);
}

inline Value evaluate(const Position& pos) {
    return evaluate_impl<false, false, true>(pos, nullptr, nullptr);
}

inline Value evaluate_unhashed(const Position& pos) {
    return evaluate_impl<false, false, false>(pos, nullptr, nullptr);
}

inline Value extract_features(const Position& pos, FeatExtract& ex) {
    ex = FeatExtract{};
    return evaluate_impl<false, true, false>(pos, nullptr, &ex);
}

inline std::string explain(const Position& pos) {
    Trace tr{};
    evaluate_impl<true, false, false>(pos, &tr, nullptr);
    const int mg = tr.phase;
    const int eg = 24 - mg;
    auto blend = [&](PScore s) { return (mg_val(s) * mg + eg_val(s) * eg) / 24; };
    std::ostringstream oss;
    oss << "Tensegrity 4.0 Eval Breakdown (White POV, phase=" << mg << "/24):\n"
        << "  Material+PST : " << blend(tr.matPst)      << " (mg " << mg_val(tr.matPst)      << ", eg " << eg_val(tr.matPst)      << ")\n"
        << "  Pawns+Passer : " << blend(tr.pawns)       << " (mg " << mg_val(tr.pawns)       << ", eg " << eg_val(tr.pawns)       << ")\n"
        << "  Mobility LUT : " << blend(tr.mobility)    << " (mg " << mg_val(tr.mobility)    << ", eg " << eg_val(tr.mobility)    << ")\n"
        << "  CDF+KTE Strs : " << blend(tr.stress)      << " (mg " << mg_val(tr.stress)      << ", eg " << eg_val(tr.stress)      << ")"
        << " | W-hotspot=" << sq_str(tr.worstSq[WHITE]) << "(s=" << tr.worstStress[WHITE] << ",d=" << tr.worstDuties[WHITE] << ")"
        << " B-hotspot=" << sq_str(tr.worstSq[BLACK]) << "(s=" << tr.worstStress[BLACK] << ",d=" << tr.worstDuties[BLACK] << ")\n"
        << "  King Danger  : " << blend(tr.kingDanger)  << " (mg " << mg_val(tr.kingDanger)  << ", eg " << eg_val(tr.kingDanger)  << ")"
        << " | W-atkIn=" << tr.kAtkCnt[WHITE] << " B-atkIn=" << tr.kAtkCnt[BLACK] << "\n"
        << "  Space+Center : " << blend(tr.spaceCenter) << " (mg " << mg_val(tr.spaceCenter) << ", eg " << eg_val(tr.spaceCenter) << ")\n"
        << "  Threats+XRay : " << blend(tr.threatsXray) << " (mg " << mg_val(tr.threatsXray) << ", eg " << eg_val(tr.threatsXray) << ")\n"
        << "  EG KingPawn  : " << blend(tr.egKpawn)     << " (mg " << mg_val(tr.egKpawn)     << ", eg " << eg_val(tr.egKpawn)     << ")\n"
        << "  Endgame Suite: adj=" << tr.endgameAdj     << " eg, scale=" << tr.scalePct << "%\n"
        << "  Total (W POV): " << tr.finalWhitePov      << " cp\n"
        << "raw " << tr.finalStmPov;
    return oss.str();
}

}  // namespace Tensegrity

struct WeightsStub {};

struct ActiveStack {
    explicit ActiveStack(const WeightsStub* = nullptr) {}
    void  set_weights(const WeightsStub*) {}
    void  reset(const Position&) {}
    void  push(const Position&) {}
    void  push_null() {}
    void  pop() {}
    Value evaluate(const Position& pos) const { return Tensegrity::evaluate(pos); }
    Value evaluate_full(const Position& pos) const { return Tensegrity::evaluate(pos); }
};

inline bool               load_model(const std::string&, std::string&) { return true; }
inline bool               loaded() { return true; }
inline const std::string& model_path() {
    static const std::string k = "built-in-tensegrity-4.0";
    return k;
}
inline const WeightsStub& weights() {
    static const WeightsStub w{};
    return w;
}
inline Value evaluate_full_global(const Position& pos) { return Tensegrity::evaluate(pos); }

}  // namespace boring::NNUEv2

#endif  // FORGE_NNUE_V2_H

// ============================================================================
// SECTION: movegen.h
// ============================================================================
// movegen.h — pseudo-legal move generation, split by the categories the search
// actually asks for.
//
// CAPTURES and QUIETS partition the move list exactly: every capture and every
// queen promotion lands in CAPTURES, every quiet move and every under-promotion
// push lands in QUIETS. That partition is what lets MovePicker walk the stages
// without ever generating a move twice or missing one.

#ifndef BORING_MOVEGEN_H
#define BORING_MOVEGEN_H



namespace boring {

class Position;

enum GenType {
    CAPTURES,      // captures + queen promotions — the quiescence set
    QUIETS,        // everything else, including under-promotion pushes
    EVASIONS,      // legal-ish replies when in check
    NON_EVASIONS,  // CAPTURES + QUIETS, for when we are not in check
    LEGAL          // fully filtered
};

// A move plus the score the picker sorts on. Implicitly converts to Move so
// call sites that do not care about the score read naturally.
struct ExtMove {
    Move move;
    int  value;

    void operator=(Move m) { move = m; }
    operator Move() const { return move; }

    // Prevent the implicit conversion from being used where a bool is wanted.
    operator float() const = delete;
};

inline bool operator<(const ExtMove& a, const ExtMove& b) { return a.value < b.value; }

template<GenType>
ExtMove* generate(const Position& pos, ExtMove* moveList);

// Exact existence check. Common non-check positions admit a cheap proof;
// otherwise use the normal generator and legality filter, including Chess960.
bool has_legal_move(const Position& pos);

// Generates on construction; iterate it directly with a range-for.
template<GenType T>
struct MoveList {
    explicit MoveList(const Position& pos) : last(generate<T>(pos, moveList)) {}

    const ExtMove* begin() const { return moveList; }
    const ExtMove* end() const { return last; }
    size_t         size() const { return size_t(last - moveList); }

    bool contains(Move m) const { return std::find(begin(), end(), m) != end(); }

   private:
    ExtMove  moveList[MAX_MOVES];
    ExtMove* last;
};

}  // namespace boring

#endif  // BORING_MOVEGEN_H

// ============================================================================
// SECTION: tt.h
// ============================================================================
// Cadenza 4.1 — Lazy SMP multi-threaded chess engine (GPL-3.0-or-later).
// tt.h — compact 10-byte lock-free XOR-verified transposition table (3 entries per 32-byte cluster).

#ifndef BORING_TT_H
#define BORING_TT_H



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

    // XOR checksum over all search-critical payload fields (excludes top 5 generation bits
    // so age refresh never invalidates concurrent readers).
    static inline uint16_t payload_xor(uint16_t m, int16_t v, int16_t ev, uint8_t d, uint8_t gb) {
        return uint16_t(m ^ uint16_t(v) ^ uint16_t(ev)
                        ^ (uint16_t(d) | (uint16_t(gb & 0x07u) << 8)));
    }

    inline TTEntry load_relaxed() const {
        TTEntry out;
        out.key16     = std::atomic_ref<uint16_t>(const_cast<uint16_t&>(key16)).load(std::memory_order_relaxed);
        out.move16    = std::atomic_ref<uint16_t>(const_cast<uint16_t&>(move16)).load(std::memory_order_relaxed);
        out.value16   = std::atomic_ref<int16_t>(const_cast<int16_t&>(value16)).load(std::memory_order_relaxed);
        out.eval16    = std::atomic_ref<int16_t>(const_cast<int16_t&>(eval16)).load(std::memory_order_relaxed);
        out.depth8    = std::atomic_ref<uint8_t>(const_cast<uint8_t&>(depth8)).load(std::memory_order_relaxed);
        out.genBound8 = std::atomic_ref<uint8_t>(const_cast<uint8_t&>(genBound8)).load(std::memory_order_relaxed);
        return out;
    }

    inline uint16_t decoded_key16() const {
        return uint16_t(key16 ^ payload_xor(move16, value16, eval16, depth8, genBound8));
    }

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

    TTEntry* probe(Key key, bool& found, TTEntry& outData) const;
    TTEntry* probe(Key key, bool& found) const {
        TTEntry dummy;
        return probe(key, found, dummy);
    }

    void store_eval(TTEntry* entry, Value eval);
    bool save(TTEntry* entry, Key k, Value v, bool pv, Bound b, int d, Move m,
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

// ============================================================================
// SECTION: history.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// history.h — threat-aware butterfly history, pawn-structure history, capture
// history, continuation history, countermoves, and multi-table correction history.

#ifndef BORING_HISTORY_H
#define BORING_HISTORY_H



namespace boring {

// Tiered enemy attack masks (squares attacked by enemy pieces of lesser value).
struct ThreatInfo {
    Bitboard byPawn  = 0;  // threatens N, B, R, Q
    Bitboard byMinor = 0;  // byPawn | enemy N, B (threatens R, Q)
    Bitboard byRook  = 0;  // byMinor | enemy R (threatens Q)

    Bitboard for_piece(PieceType pt) const {
        if (pt <= PAWN)
            return 0;
        if (pt <= BISHOP)
            return byPawn;
        if (pt == ROOK)
            return byMinor;
        if (pt == QUEEN)
            return byRook;
        return 0;
    }

    bool threatened(PieceType pt, Square sq) const { return bool(for_piece(pt) & sq); }
};

inline ThreatInfo compute_threats(const Position& pos) {
    ThreatInfo     t;
    const Color    them = ~pos.side_to_move();
    const Bitboard occ  = pos.pieces();

    t.byPawn  = pawn_attacks_bb(them, pos.pieces(them, PAWN));
    t.byMinor = t.byPawn;

    for (Bitboard b = pos.pieces(them, KNIGHT); b;)
        t.byMinor |= attacks_bb<KNIGHT>(pop_lsb(b));
    for (Bitboard b = pos.pieces(them, BISHOP); b;)
        t.byMinor |= attacks_bb<BISHOP>(pop_lsb(b), occ);

    t.byRook = t.byMinor;
    for (Bitboard b = pos.pieces(them, ROOK); b;)
        t.byRook |= attacks_bb<ROOK>(pop_lsb(b), occ);

    return t;
}

// Saturating gravity counter in [-D, +D].
template<int D>
struct StatsEntry {
    int16_t v = 0;

    operator int() const { return v; }
    void operator=(int x) { v = int16_t(x); }

    void update(int bonus) {
        bonus = std::clamp(bonus, -D, D);
        v += int16_t(bonus - v * std::abs(bonus) / D);
    }
};

constexpr int MAIN_HISTORY_LIMIT         = 8192;
constexpr int PAWN_HISTORY_LIMIT         = 8192;
constexpr int CAPTURE_HISTORY_LIMIT      = 12000;
constexpr int CONTINUATION_HISTORY_LIMIT = 24000;

// Quiet history indexed by (color, from_to, fromThreatened, toThreatened).
struct ButterflyHistory {
    StatsEntry<MAIN_HISTORY_LIMIT> table[COLOR_NB][int(SQUARE_NB) * int(SQUARE_NB)][2][2];

    StatsEntry<MAIN_HISTORY_LIMIT>& operator()(Color c, Move m, bool fromThr, bool toThr) {
        return table[c][from_to(m)][fromThr][toThr];
    }
    int operator()(Color c, Move m, bool fromThr, bool toThr) const {
        return table[c][from_to(m)][fromThr][toThr];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

// Pawn-structure quiet history: "in this pawn skeleton, how good is (piece -> to)?"
#ifdef S1C_MOD
constexpr int PAWN_HISTORY_SIZE = 512;
#else
constexpr int PAWN_HISTORY_SIZE = 256;
#endif
constexpr int PAWN_HISTORY_MASK = PAWN_HISTORY_SIZE - 1;

struct PawnHistory {
    StatsEntry<PAWN_HISTORY_LIMIT> table[PAWN_HISTORY_SIZE][PIECE_NB][SQUARE_NB];

    static size_t index(Key pawnKey) { return size_t((pawnKey ^ (pawnKey >> 32)) & PAWN_HISTORY_MASK); }

    StatsEntry<PAWN_HISTORY_LIMIT>& operator()(Key pawnKey, Piece pc, Square to) {
        return table[index(pawnKey)][pc][to];
    }
    int operator()(Key pawnKey, Piece pc, Square to) const {
        return table[index(pawnKey)][pc][to];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

struct CaptureHistory {
    StatsEntry<CAPTURE_HISTORY_LIMIT> table[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB];

    StatsEntry<CAPTURE_HISTORY_LIMIT>& operator()(Piece pc, Square to, PieceType captured) {
        return table[pc][to][captured];
    }
    int operator()(Piece pc, Square to, PieceType captured) const {
        return table[pc][to][captured];
    }

    void clear() { std::memset(table, 0, sizeof(table)); }
};

struct PieceToHistory {
    StatsEntry<CONTINUATION_HISTORY_LIMIT> table[PIECE_NB][SQUARE_NB];

    StatsEntry<CONTINUATION_HISTORY_LIMIT>& operator()(Piece pc, Square to) {
        return table[pc][to];
    }
    int operator()(Piece pc, Square to) const { return table[pc][to]; }
};

struct ContinuationHistory {
    PieceToHistory table[PIECE_NB][SQUARE_NB];

    PieceToHistory& operator()(Piece pc, Square to) { return table[pc][to]; }
    void            clear() { std::memset(table, 0, sizeof(table)); }
};

struct CounterMoveHistory {
    Move table[PIECE_NB][SQUARE_NB] = {};

    Move& operator()(Piece pc, Square to) { return table[pc][to]; }
    Move  operator()(Piece pc, Square to) const { return table[pc][to]; }
    void  clear() { std::memset(table, 0, sizeof(table)); }
};

#ifdef S1C_MOD
constexpr int LOW_PLY_HIST_PLIES = 4;
struct LowPlyHistory {
    StatsEntry<MAIN_HISTORY_LIMIT> table[LOW_PLY_HIST_PLIES][int(SQUARE_NB) * int(SQUARE_NB)];

    StatsEntry<MAIN_HISTORY_LIMIT>& operator()(int ply, Move m) {
        return table[ply][from_to(m)];
    }
    int operator()(int ply, Move m) const { return table[ply][from_to(m)]; }
    void clear() { std::memset(table, 0, sizeof(table)); }
};
#endif

// Multi-table static-evaluation correction history (scaled by 256 internally).
constexpr int CORR_SIZE  = 1 << 14;
constexpr int CORR_MASK  = CORR_SIZE - 1;
constexpr int CORR_SCALE = 64;
constexpr int CORR_LIMIT = 400 * 64;

struct CorrectionEntry {
    int16_t v = 0;

    void update(int diff, int depth) {
        const int scaledTarget = std::clamp(diff * CORR_SCALE, -CORR_LIMIT, CORR_LIMIT);
        const int weight       = std::min(16, depth + 1);
        v = int16_t(std::clamp((int(v) * (128 - weight) + scaledTarget * weight) / 128, -CORR_LIMIT, CORR_LIMIT));
    }
};

struct CorrectionHistory {
    CorrectionEntry pawn[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry minor[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry nonPawn[COLOR_NB][COLOR_NB][CORR_SIZE]{};
    CorrectionEntry cont2[COLOR_NB][CORR_SIZE]{};
    CorrectionEntry prevMove[COLOR_NB][PIECE_NB][SQUARE_NB]{};
#ifdef S1B_CORRHIST
    CorrectionEntry major[COLOR_NB][CORR_SIZE]{};
#endif
#ifdef C4_CORRHIST_V3
    CorrectionEntry cont4[COLOR_NB][CORR_SIZE]{};
#endif

    static size_t index(Key k) { return size_t((k ^ (k >> 32)) & CORR_MASK); }

    void clear() {
        std::memset(pawn, 0, sizeof(pawn));
        std::memset(minor, 0, sizeof(minor));
        std::memset(nonPawn, 0, sizeof(nonPawn));
        std::memset(cont2, 0, sizeof(cont2));
        std::memset(prevMove, 0, sizeof(prevMove));
#ifdef S1B_CORRHIST
        std::memset(major, 0, sizeof(major));
#endif
#ifdef C4_CORRHIST_V3
        std::memset(cont4, 0, sizeof(cont4));
#endif
    }
};

inline int history_bonus(int depth) { return std::min(16 * depth * depth + 120 * depth - 60, 2200); }
inline int history_malus(int depth) { return std::min(22 * depth * depth + 180 * depth - 60, 2400); }

}  // namespace boring

#endif  // BORING_HISTORY_H

// ============================================================================
// SECTION: movepick.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.h — staged move picker with threat-aware and pawn-structure histories.

#ifndef BORING_MOVEPICK_H
#define BORING_MOVEPICK_H


namespace boring {

class MovePicker {
   public:
    // Full main search picker.
    MovePicker(const Position&         pos,
               Move                    ttMove,
               int                     depth,
               const ButterflyHistory* mainHistory,
               const PawnHistory*      pawnHistory,
               const CaptureHistory*   captureHistory,
               const PieceToHistory**  continuationHistory,
               const Move*             killers,
               Move                    countermove,
               ThreatInfo*             threats,
               bool*                   threatsReady
#ifdef S1C_MOD
               ,
               const LowPlyHistory*    lowPlyHistory = nullptr,
               int                     ply           = 0
#endif
    );

    // Quiescence picker (captures + queen promotions, or evasions if in check).
    MovePicker(const Position&         pos,
               Move                    ttMove,
               const ButterflyHistory* mainHistory,
               const CaptureHistory*   captureHistory,
               const PieceToHistory**  continuationHistory);

    // ProbCut picker (only captures passing a SEE threshold).
    MovePicker(const Position&       pos,
               Move                  ttMove,
               int                   threshold,
               const CaptureHistory* captureHistory);

    Move next_move(bool skipQuiets = false);

   private:
    template<GenType>
    void score();

    ExtMove* begin() { return cur; }
    ExtMove* end() { return endMoves; }

    const Position&         pos;
    const ButterflyHistory* mainHistory;
    const PawnHistory*      pawnHistory         = nullptr;
    const CaptureHistory*   captureHistory;
    const PieceToHistory**  continuationHistory;
    ThreatInfo*             threats      = nullptr;
    bool*                   threatsReady = nullptr;
#ifdef S1C_MOD
    const LowPlyHistory*    lowPlyHistory = nullptr;
    int                     ply           = 0;
#endif

    Move    ttMove;
    ExtMove refutations[3];
    int     depth;
    int     stage;
    int     threshold = 0;

    ExtMove* cur            = nullptr;
    ExtMove* endMoves       = nullptr;
    ExtMove* endBadCaptures = nullptr;
    ExtMove  moves[MAX_MOVES];
};

}  // namespace boring

#endif  // BORING_MOVEPICK_H

// ============================================================================
// SECTION: timeman.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.h — search limits and time allocation.

#ifndef BORING_TIMEMAN_H
#define BORING_TIMEMAN_H



namespace boring {

using TimePoint = int64_t;  // milliseconds

inline TimePoint now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct LimitsType {
    std::vector<Move> searchmoves;
    TimePoint         time[COLOR_NB] = {0, 0};
    TimePoint         inc[COLOR_NB]  = {0, 0};
    TimePoint         movetime       = 0;
    TimePoint         startTime      = 0;
    int               movestogo      = 0;
    int               depth          = 0;
    int               mate           = 0;
    uint64_t          nodes          = 0;
    bool              infinite       = false;
    bool              ponder         = false;
    bool              hasOwnClock    = false;

    bool use_time_management() const {
        return !movetime && !depth && !nodes && !mate && !infinite && (time[WHITE] || time[BLACK]);
    }
};

class TimeManager {
   public:
    struct Config {
        int mtg      = 28;   // nominal moves to go in sudden-death / increment
        int incPct   = 80;   // percent of increment added to optimum budget
        int maxMul10 = 50;   // maximumTime = optimumTime * maxMul10 / 10
        int rampBase = 78;   // opening ramp start % (scales up to 100% by ply 32)
    };

    void      init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead);
    void      init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead,
                   const Config& cfg);
    TimePoint optimum() const { return optimumTime; }
    TimePoint maximum() const { return maximumTime; }
    TimePoint elapsed() const { return now_ms() - startTime; }
    TimePoint remaining() const { return clockTime; }

   private:
    TimePoint startTime   = 0;
    TimePoint clockTime   = 0;
    TimePoint optimumTime = 0;
    TimePoint maximumTime = 0;
};

}  // namespace boring

#endif  // BORING_TIMEMAN_H

// ============================================================================
// SECTION: search.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// search.h — public search interface and configuration.

#ifndef BORING_SEARCH_H
#define BORING_SEARCH_H



namespace boring::Search {

struct Stack {
    Move*                 pv                  = nullptr;
    const PieceToHistory* continuationHistory = nullptr;
    int                   ply                 = 0;
    Move                  currentMove         = MOVE_NONE;
    Piece                 movedPiece          = NO_PIECE;
    Move                  excludedMove        = MOVE_NONE;
    Move                  killers[2]          = {MOVE_NONE, MOVE_NONE};
    Value                 staticEval          = VALUE_NONE;
    int                   moveCount           = 0;
    int                   cutoffCnt           = 0;
    bool                  inCheck             = false;
    bool                  ttPv                = false;
    bool                  fromThr             = false;
    bool                  toThr               = false;
    int                   doubleExtensions    = 0;
    int                   corrDelta           = 0;
    int                   reduction           = 0;
};

struct RootMove {
    explicit RootMove(Move m) : pv(1, m) {}

    bool operator==(Move m) const { return pv[0] == m; }
    bool operator<(const RootMove& o) const {
        return o.score != score ? o.score < score : o.previousScore < previousScore;
    }

    Value             score         = -VALUE_INFINITE;
    Value             previousScore = -VALUE_INFINITE;
    Value             uciScore      = -VALUE_INFINITE;
    int               selDepth      = 0;
    uint64_t          effortNodes   = 0;
    std::vector<Move> pv;
};

void init();
void clear();
void set_threads(int n);
void start(Position& pos, const LimitsType& limits);
void stop();
void wait();
void ponderhit();
bool running();

uint64_t nodes_searched();

// Synchronous helper for bench / self-tests (prints no UCI info lines).
struct BenchResult {
    Move     bestMove = MOVE_NONE;
    Value    score    = VALUE_NONE;
    int      depth    = 0;
    uint64_t nodes    = 0;
};
BenchResult search_sync(Position& pos, int maxDepth);

// UCI-configurable options.
extern int               Threads;
extern int               MoveOverhead;
extern int               MultiPV;
extern std::atomic<bool> Ponder;
extern bool              AdaptiveTime;
extern int               Contempt;

#ifdef FORGE_TUNE
void print_tune_options();
bool set_tune_param(const std::string& name, int value);
#endif

}  // namespace boring::Search

#endif  // BORING_SEARCH_H

// ============================================================================
// SECTION: uci.h
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.h — UCI protocol loop and formatting utilities.

#ifndef BORING_UCI_H
#define BORING_UCI_H



namespace boring::UCI {

constexpr int DEFAULT_HASH_MB = 64;

extern bool Chess960;

void        loop();
std::string square(Square s);
std::string move(Move m);
std::string value(Value v);
Move        to_move(const Position& pos, const std::string& str);

}  // namespace boring::UCI

#endif  // BORING_UCI_H

// ============================================================================
// SECTION: bitboard.cpp
// ============================================================================
// bitboard.cpp — one-time construction of every geometry table, including the
// magic bitboard attack tables.



namespace boring {

uint8_t SQUARE_DISTANCE[SQUARE_NB][SQUARE_NB];

Bitboard BETWEEN_BB[SQUARE_NB][SQUARE_NB];
Bitboard LINE_BB[SQUARE_NB][SQUARE_NB];
Bitboard PSEUDO_ATTACKS[PIECE_TYPE_NB][SQUARE_NB];
Bitboard PAWN_ATTACKS[COLOR_NB][SQUARE_NB];

Magic ROOK_MAGICS[SQUARE_NB];
Magic BISHOP_MAGICS[SQUARE_NB];

namespace {

// Backing store shared by all 64 per-square attack tables. The sizes are the
// well-known totals for fixed-shift fancy magics.
Bitboard ROOK_TABLE[0x19000];    // 102400 entries
Bitboard BISHOP_TABLE[0x1480];   //   5248 entries

#if !(defined(OPT_PEXT) && defined(__BMI2__))
// xorshift64* — a fixed seed keeps magic generation bit-for-bit reproducible,
// so the engine's tables are identical on every run and every machine.
class BitboardPRNG {
    uint64_t s;

    uint64_t rand64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }

   public:
    explicit BitboardPRNG(uint64_t seed) : s(seed) { assert(seed); }

    uint64_t rand() { return rand64(); }

    // Magic multipliers need few set bits; ANDing three draws biases towards
    // roughly 8 bits set, which is where usable magics live.
    uint64_t sparse_rand() { return rand64() & rand64() & rand64(); }
};
#endif

// True when stepping from s by `step` stays on the board without wrapping
// around an edge. The distance check is what catches the wrap.
bool safe_destination(Square s, int step) {
    const Square to = Square(int(s) + step);
    return is_ok(to) && distance(s, to) <= 2;
}

// Reference implementation of a slider: walk each ray until it leaves the board
// or hits an occupied square (which is included, as it can be captured). Slow,
// but it is only used to build the magic tables.
Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occupied) {
    Bitboard attacks = 0;

    const Direction rook_dirs[4]   = {NORTH, SOUTH, EAST, WEST};
    const Direction bishop_dirs[4] = {NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST};
    const Direction* dirs          = (pt == ROOK) ? rook_dirs : bishop_dirs;

    for (int i = 0; i < 4; ++i) {
        const Direction d = dirs[i];
        Square          s = sq;
        while (safe_destination(s, int(d))) {
            s += d;
            attacks |= s;
            if (occupied & s)
                break;
        }
    }
    return attacks;
}

// Find a magic multiplier per square such that
//     ((occupancy & mask) * magic) >> shift
// is a collision-free index into that square's slice of `table`. Collisions
// that map to the *same* attack set are fine and are accepted (constructive
// collisions), which is why we compare against `reference` rather than
// demanding distinct indices.
void init_magics(PieceType pt, Bitboard table[], Magic magics[]) {
#if defined(OPT_PEXT) && defined(__BMI2__)
    int size = 0;
    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        const Bitboard edges =
            ((RANK_1BB | RANK_8BB) & ~rank_bb(s)) | ((FILE_ABB | FILE_HBB) & ~file_bb(s));

        Magic& m  = magics[s];
        m.mask    = sliding_attack(pt, s, 0) & ~edges;
        m.attacks = (s == SQ_A1) ? table : magics[int(s) - 1].attacks + size;

        Bitboard b = 0;
        size       = 0;
        do {
            m.attacks[m.index(b)] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);
    }
#else
    // Per-rank seeds that are known to find magics quickly on 64-bit.
    static const int seeds[RANK_NB] = {728, 10316, 55013, 32803, 12281, 15100, 16645, 255};

    Bitboard occupancy[4096], reference[4096];
    int      epoch[4096] = {};
    int      cnt = 0, size = 0;

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        // Board edges cannot block anything a slider on s could reach beyond,
        // so they are excluded from the mask — except the edge s itself is on.
        const Bitboard edges =
            ((RANK_1BB | RANK_8BB) & ~rank_bb(s)) | ((FILE_ABB | FILE_HBB) & ~file_bb(s));

        Magic& m  = magics[s];
        m.mask    = sliding_attack(pt, s, 0) & ~edges;
        m.shift   = 64 - popcount(m.mask);
        m.attacks = (s == SQ_A1) ? table : magics[int(s) - 1].attacks + size;

        // Carry-rippler: enumerate every subset of the mask exactly once.
        Bitboard b = 0;
        size       = 0;
        do {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        BitboardPRNG rng{uint64_t(seeds[rank_of(s)])};

        for (int i = 0; i < size;) {
            // Require the magic to spread the top byte, a cheap prefilter that
            // rejects hopeless candidates before the expensive verification.
            for (m.magic = 0; popcount((m.magic * m.mask) >> 56) < 6;)
                m.magic = rng.sparse_rand();

            // `epoch` marks which slots this candidate has written, so we can
            // reuse the table without clearing it between attempts.
            for (++cnt, i = 0; i < size; ++i) {
                const unsigned idx = m.index(occupancy[i]);

                if (epoch[idx] < cnt) {
                    epoch[idx]   = cnt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i])
                    break;  // destructive collision — try another magic
            }
        }
    }
#endif
}

}  // namespace

void Bitboards::init() {
    for (Square s1 = SQ_A1; s1 <= SQ_H8; ++s1)
        for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2)
            SQUARE_DISTANCE[s1][s2] =
                uint8_t(std::max(distance<File>(s1, s2), distance<Rank>(s1, s2)));

    init_magics(ROOK, ROOK_TABLE, ROOK_MAGICS);
    init_magics(BISHOP, BISHOP_TABLE, BISHOP_MAGICS);

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        PAWN_ATTACKS[WHITE][s] = pawn_attacks_bb<WHITE>(square_bb(s));
        PAWN_ATTACKS[BLACK][s] = pawn_attacks_bb<BLACK>(square_bb(s));

        for (int step : {-17, -15, -10, -6, 6, 10, 15, 17})
            if (safe_destination(s, step))
                PSEUDO_ATTACKS[KNIGHT][s] |= Square(int(s) + step);

        for (int step : {-9, -8, -7, -1, 1, 7, 8, 9})
            if (safe_destination(s, step))
                PSEUDO_ATTACKS[KING][s] |= Square(int(s) + step);

        PSEUDO_ATTACKS[BISHOP][s] = attacks_bb<BISHOP>(s, 0);
        PSEUDO_ATTACKS[ROOK][s]   = attacks_bb<ROOK>(s, 0);
        PSEUDO_ATTACKS[QUEEN][s]  = PSEUDO_ATTACKS[BISHOP][s] | PSEUDO_ATTACKS[ROOK][s];

        for (PieceType pt : {BISHOP, ROOK})
            for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2) {
                if (PSEUDO_ATTACKS[pt][s] & s2) {
                    LINE_BB[s][s2] = (attacks_bb(pt, s, 0) & attacks_bb(pt, s2, 0)) | s | s2;
                    BETWEEN_BB[s][s2] =
                        attacks_bb(pt, s, square_bb(s2)) & attacks_bb(pt, s2, square_bb(s));
                }
            }

        // BETWEEN_BB always includes the destination. For an aligned pair that
        // makes it "block the ray or capture the piece on s2", which is exactly
        // the target mask a check evasion needs; for an unaligned pair it
        // degrades to just s2, which is still the correct answer there.
        for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2)
            BETWEEN_BB[s][s2] |= s2;
    }
}

std::string Bitboards::pretty(Bitboard b) {
    std::string s = "+---+---+---+---+---+---+---+---+\n";

    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f)
            s += (b & make_square(f, r)) ? "| X " : "|   ";

        s += "| " + std::to_string(1 + int(r)) + "\n+---+---+---+---+---+---+---+---+\n";
    }
    s += "  a   b   c   d   e   f   g   h\n";

    return s;
}

}  // namespace boring

// ============================================================================
// SECTION: position.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// position.cpp — board execution, legality, SEE, and repetition tracking.




namespace boring {

const std::string StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace Zobrist {
Key PSQ[PIECE_NB][SQUARE_NB];
Key EN_PASSANT[FILE_NB];
Key CASTLING[CASTLING_RIGHTS_NB];
Key SIDE;
}  // namespace Zobrist

namespace {

constexpr std::string_view PIECE_TO_CHAR = " PNBRQK  pnbrqk";

class PRNG {
    uint64_t s;

   public:
    explicit PRNG(uint64_t seed) : s(seed) { assert(seed); }

    uint64_t rand() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
};

}  // namespace

void Position::init() {
    PRNG rng(1070372ULL);

    for (Piece pc : {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING, B_PAWN, B_KNIGHT,
                     B_BISHOP, B_ROOK, B_QUEEN, B_KING})
        for (Square s = SQ_A1; s <= SQ_H8; ++s)
            Zobrist::PSQ[pc][s] = rng.rand();

    for (File f = FILE_A; f <= FILE_H; ++f)
        Zobrist::EN_PASSANT[f] = rng.rand();

    Key rightKey[4];
    for (int i = 0; i < 4; ++i)
        rightKey[i] = rng.rand();
    for (int cr = 0; cr < CASTLING_RIGHTS_NB; ++cr) {
        Zobrist::CASTLING[cr] = 0;
        for (int i = 0; i < 4; ++i)
            if (cr & (1 << i))
                Zobrist::CASTLING[cr] ^= rightKey[i];
    }

    Zobrist::SIDE = rng.rand();
}

// ------------------------------------------------------------------ setup

Position& Position::set(const std::string& fenStr, StateInfo* si, bool isChess960) {
    unsigned char      token;
    Square             sq = SQ_A8;
    std::istringstream ss(fenStr);

    std::memset(this, 0, sizeof(Position));
    st       = si;
    *st      = StateInfo{};
    chess960 = isChess960;

    ss >> std::noskipws;

    while ((ss >> token) && !isspace(token)) {
        if (isdigit(token))
            sq += (token - '0') * EAST;
        else if (token == '/')
            sq += 2 * SOUTH;
        else {
            const size_t idx = PIECE_TO_CHAR.find(token);
            if (idx != std::string_view::npos) {
                put_piece(Piece(idx), sq);
                ++sq;
            }
        }
    }

    ss >> token;
    sideToMove = (token == 'w' ? WHITE : BLACK);
    ss >> token;

    while ((ss >> token) && !isspace(token)) {
        const Color c    = std::islower(token) ? BLACK : WHITE;
        const Piece rook = make_piece(c, ROOK);
        const char  t    = char(std::toupper(token));

        Square rsq;
        if (t == 'K')
            for (rsq = relative_square(c, SQ_H1); piece_on(rsq) != rook; --rsq) {}
        else if (t == 'Q')
            for (rsq = relative_square(c, SQ_A1); piece_on(rsq) != rook; ++rsq) {}
        else if (t >= 'A' && t <= 'H')
            rsq = make_square(File(t - 'A'), relative_rank(c, RANK_1));
        else
            continue;

        set_castling_right(c, rsq);
    }

    st->epSquare = SQ_NONE;
    unsigned char col, row;
    if (((ss >> col) && (col >= 'a' && col <= 'h')) && ((ss >> row) && (row == '3' || row == '6'))) {
        st->epSquare = make_square(File(col - 'a'), Rank(row - '1'));

        const Color them = ~sideToMove;
        if (!(attackers_to(st->epSquare) & pieces(sideToMove, PAWN))
            || !(pieces(them, PAWN) & (st->epSquare + pawn_push(them)))
            || (pieces() & (square_bb(st->epSquare) | (st->epSquare + pawn_push(sideToMove)))))
            st->epSquare = SQ_NONE;
    }

    int halfmove = 0, fullmove = 1;
    ss >> std::skipws >> halfmove >> fullmove;
    if (ss.fail()) {
        halfmove = 0;
        fullmove = 1;
    }
    st->rule50 = halfmove;
    gamePly    = std::max(2 * (fullmove - 1), 0) + (sideToMove == BLACK);

    set_state();
    assert(pos_is_ok());
    return *this;
}

void Position::set_state() const {
    st->key = st->pawnKey = st->minorPieceKey = 0;
    st->nonPawnKey[WHITE] = st->nonPawnKey[BLACK] = 0;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;
    st->checkersBB    = attackers_to(king_square(sideToMove)) & pieces(~sideToMove);
    st->repetition    = 0;
    st->pliesFromNull = 0;
    st->previous      = nullptr;
    st->capturedPiece = NO_PIECE;
    st->dirty.clear();

    set_check_info();

    for (Bitboard b = pieces(); b;) {
        const Square s  = pop_lsb(b);
        const Piece  pc = piece_on(s);

        st->key ^= Zobrist::PSQ[pc][s];

        if (type_of(pc) == PAWN)
            st->pawnKey ^= Zobrist::PSQ[pc][s];
        else {
            st->nonPawnKey[color_of(pc)] ^= Zobrist::PSQ[pc][s];
            if (type_of(pc) == KNIGHT || type_of(pc) == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[pc][s];
            if (type_of(pc) != KING)
                st->nonPawnMaterial[color_of(pc)] += SEE_PIECE_VALUE[type_of(pc)];
        }
    }

    if (st->epSquare != SQ_NONE)
        st->key ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];

    if (sideToMove == BLACK)
        st->key ^= Zobrist::SIDE;

    st->key ^= Zobrist::CASTLING[st->castlingRights];
    st->repetitionKey = compute_repetition_key();
}

void Position::set_castling_right(Color c, Square rfrom) {
    const Square         kfrom = king_square(c);
    const CastlingRights cr    = c & (kfrom < rfrom ? KING_SIDE : QUEEN_SIDE);

    st->castlingRights |= cr;
    castlingRightsMask[kfrom] |= cr;
    castlingRightsMask[rfrom] |= cr;
    castlingRookSquare[cr] = rfrom;

    const Square kto = castling_king_to(c, cr & KING_SIDE);
    const Square rto = castling_rook_to(c, cr & KING_SIDE);

    castlingPath[cr] = (BETWEEN_BB[rfrom][rto] | BETWEEN_BB[kfrom][kto])
                     & ~(square_bb(kfrom) | square_bb(rfrom));
}

std::string Position::fen() const {
    std::ostringstream ss;

    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f) {
            int emptyCnt = 0;
            while (f <= FILE_H && empty(make_square(f, r))) {
                ++emptyCnt;
                ++f;
            }
            if (emptyCnt)
                ss << emptyCnt;
            if (f <= FILE_H)
                ss << PIECE_TO_CHAR[piece_on(make_square(f, r))];
        }
        if (r > RANK_1)
            ss << '/';
    }

    ss << (sideToMove == WHITE ? " w " : " b ");

    if (can_castle(WHITE_OO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OO))) : 'K');
    if (can_castle(WHITE_OOO))
        ss << (chess960 ? char('A' + file_of(castling_rook_square(WHITE_OOO))) : 'Q');
    if (can_castle(BLACK_OO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OO))) : 'k');
    if (can_castle(BLACK_OOO))
        ss << (chess960 ? char('a' + file_of(castling_rook_square(BLACK_OOO))) : 'q');
    if (!st->castlingRights)
        ss << '-';

    ss << ' ';
    if (st->epSquare == SQ_NONE)
        ss << '-';
    else
        ss << char('a' + file_of(st->epSquare)) << char('1' + rank_of(st->epSquare));

    ss << ' ' << st->rule50 << ' ' << (1 + (gamePly - (sideToMove == BLACK)) / 2);
    return ss.str();
}

// ------------------------------------------------------- attacks and pins

Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks_bb(BLACK, s) & pieces(WHITE, PAWN))
         | (pawn_attacks_bb(WHITE, s) & pieces(BLACK, PAWN))
         | (attacks_bb<KNIGHT>(s) & pieces(KNIGHT))
         | (attacks_bb<ROOK>(s, occupied) & pieces(ROOK, QUEEN))
         | (attacks_bb<BISHOP>(s, occupied) & pieces(BISHOP, QUEEN))
         | (attacks_bb<KING>(s) & pieces(KING));
}

Bitboard Position::slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const {
    Bitboard blockers = 0;
    pinners           = 0;

    Bitboard snipers = ((attacks_bb<ROOK>(s, 0) & pieces(QUEEN, ROOK))
                        | (attacks_bb<BISHOP>(s, 0) & pieces(QUEEN, BISHOP)))
                     & sliders;
    const Bitboard occupancy = pieces() ^ snipers;

    while (snipers) {
        const Square   sniperSq = pop_lsb(snipers);
        const Bitboard b        = BETWEEN_BB[s][sniperSq] & occupancy;

        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pieces(color_of(piece_on(s))))
                pinners |= sniperSq;
        }
    }
    return blockers;
}

void Position::set_check_squares() const {
    const Square ksq = king_square(~sideToMove);

    st->checkSquares[PAWN]   = pawn_attacks_bb(~sideToMove, ksq);
    st->checkSquares[KNIGHT] = attacks_bb<KNIGHT>(ksq);
    st->checkSquares[BISHOP] = attacks_bb<BISHOP>(ksq, pieces());
    st->checkSquares[ROOK]   = attacks_bb<ROOK>(ksq, pieces());
    st->checkSquares[QUEEN]  = st->checkSquares[BISHOP] | st->checkSquares[ROOK];
    st->checkSquares[KING]   = 0;
}

void Position::set_check_info() const {
    st->blockersForKing[WHITE] =
        slider_blockers(pieces(BLACK), king_square(WHITE), st->pinners[BLACK]);
    st->blockersForKing[BLACK] =
        slider_blockers(pieces(WHITE), king_square(BLACK), st->pinners[WHITE]);
    set_check_squares();
}

// ------------------------------------------------------- move properties

bool Position::legal(Move m) const {
    assert(is_ok(m));

    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    const Square to   = to_sq(m);

    assert(color_of(moved_piece(m)) == us);
    assert(piece_on(king_square(us)) == make_piece(us, KING));

    if (type_of(m) == EN_PASSANT) {
        const Square   ksq      = king_square(us);
        const Square   capsq    = to - pawn_push(us);
        const Bitboard occupied = (pieces() ^ from ^ capsq) | to;

        return !(attacks_bb<ROOK>(ksq, occupied) & pieces(~us, QUEEN, ROOK))
            && !(attacks_bb<BISHOP>(ksq, occupied) & pieces(~us, QUEEN, BISHOP));
    }

    if (type_of(m) == CASTLING) {
        const Square    kto  = castling_king_to(us, to > from);
        const Direction step = (kto > from) ? WEST : EAST;

        for (Square s = kto; s != from; s += step)
            if (attackers_to(s) & pieces(~us))
                return false;

        return !chess960 || !(blockers_for_king(us) & to);
    }

    if (type_of(piece_on(from)) == KING)
        return !(attackers_to(to, pieces() ^ from) & pieces(~us));

    return !(blockers_for_king(us) & from) || aligned(from, to, king_square(us));
}

bool Position::pseudo_legal(Move m) const {
    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    const Square to   = to_sq(m);
    const Piece  pc   = moved_piece(m);

    if (!is_ok(m))
        return false;

    if (type_of(m) != NORMAL)
        return MoveList<LEGAL>(*this).contains(m);

    if (pc == NO_PIECE || color_of(pc) != us)
        return false;

    if (pieces(us) & to)
        return false;

    if (type_of(pc) == PAWN) {
        if ((RANK_8BB | RANK_1BB) & to)
            return false;

        const Direction up = pawn_push(us);

        const bool isCapture  = bool(pawn_attacks_bb(us, from) & pieces(~us) & to);
        const bool single     = (from + up == to) && empty(to);
        const bool doublePush = (from + up + up == to) && relative_rank(us, from) == RANK_2
                             && empty(to) && empty(from + up);

        if (!isCapture && !single && !doublePush)
            return false;
    } else if (!(attacks_bb(type_of(pc), from, pieces()) & to))
        return false;

    if (checkers()) {
        if (type_of(pc) != KING) {
            if (more_than_one(checkers()))
                return false;
            if (!(BETWEEN_BB[king_square(us)][lsb(checkers())] & to))
                return false;
        } else if (attackers_to(to, pieces() ^ from) & pieces(~us))
            return false;
    }

    return true;
}

bool Position::gives_check(Move m) const {
    assert(is_ok(m));
    assert(color_of(moved_piece(m)) == sideToMove);

    const Square from = from_sq(m);
    const Square to   = to_sq(m);
    const Square ksq  = king_square(~sideToMove);

    if (check_squares(type_of(piece_on(from))) & to)
        return true;

    if ((blockers_for_king(~sideToMove) & from) && !aligned(from, to, ksq))
        return true;

    switch (type_of(m)) {
    case NORMAL:
        return false;

    case PROMOTION:
        return bool(attacks_bb(promotion_type(m), to, pieces() ^ from) & ksq);

    case EN_PASSANT: {
        const Square   capsq    = make_square(file_of(to), rank_of(from));
        const Bitboard occupied = (pieces() ^ from ^ capsq) | to;

        return bool((attacks_bb<ROOK>(ksq, occupied) & pieces(sideToMove, QUEEN, ROOK))
                    | (attacks_bb<BISHOP>(ksq, occupied) & pieces(sideToMove, QUEEN, BISHOP)));
    }

    default: {
        const bool     kingSide = to > from;
        const Square   rto      = castling_rook_to(sideToMove, kingSide);
        const Square   kto      = castling_king_to(sideToMove, kingSide);
        const Bitboard occupied = (pieces() ^ from ^ to) | rto | kto;

        return bool(attacks_bb<ROOK>(rto, occupied) & ksq);
    }
    }
}

// ------------------------------------------------------ doing and undoing

template<bool Do>
void Position::do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto) {
    const bool kingSide = to > from;

    rfrom = to;
    rto   = castling_rook_to(us, kingSide);
    to    = castling_king_to(us, kingSide);

    remove_piece(Do ? from : to);
    remove_piece(Do ? rfrom : rto);

    put_piece(make_piece(us, KING), Do ? to : from);
    put_piece(make_piece(us, ROOK), Do ? rto : rfrom);
}

Key Position::key_after(Move m) const {
    const Square from     = from_sq(m), to = to_sq(m);
    const Piece  pc       = piece_on(from);
    const bool   ep       = type_of(m) == EN_PASSANT;
    const Square capsq    = ep ? Square(to - pawn_push(sideToMove)) : to;
    const Piece  captured = ep ? make_piece(~sideToMove, PAWN) : piece_on(capsq);

    Key k = st->key ^ Zobrist::SIDE;
    if (captured != NO_PIECE)
        k ^= Zobrist::PSQ[captured][capsq];
    return k ^ Zobrist::PSQ[pc][to] ^ Zobrist::PSQ[pc][from];
}

void Position::do_move(Move m, StateInfo& newSt, bool givesCheck) {
    assert(is_ok(m));
    assert(&newSt != st);

    Key k = st->key ^ Zobrist::SIDE;

    newSt.pawnKey                = st->pawnKey;
    newSt.minorPieceKey          = st->minorPieceKey;
    newSt.nonPawnKey[WHITE]      = st->nonPawnKey[WHITE];
    newSt.nonPawnKey[BLACK]      = st->nonPawnKey[BLACK];
    newSt.nonPawnMaterial[WHITE] = st->nonPawnMaterial[WHITE];
    newSt.nonPawnMaterial[BLACK] = st->nonPawnMaterial[BLACK];
    newSt.castlingRights         = st->castlingRights;
    newSt.rule50                 = st->rule50;
    newSt.pliesFromNull          = st->pliesFromNull;
    newSt.epSquare               = st->epSquare;
    newSt.dirty.clear();

    newSt.previous = st;
    st             = &newSt;

    ++gamePly;
    ++st->rule50;
    ++st->pliesFromNull;

    const Color  us   = sideToMove;
    const Color  them = ~us;
    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    const Piece pc       = piece_on(from);
    Piece       captured = (type_of(m) == EN_PASSANT) ? make_piece(them, PAWN) : piece_on(to);

    assert(color_of(pc) == us);
    assert(captured == NO_PIECE || color_of(captured) == them || type_of(m) == CASTLING);

    if (type_of(m) == CASTLING) {
        Square      rfrom, rto;
        const Piece rook = make_piece(us, ROOK);

        do_castling<true>(us, from, to, rfrom, rto);

        st->dirty.remove(pc, from);
        st->dirty.remove(rook, rfrom);
        st->dirty.add(pc, to);
        st->dirty.add(rook, rto);

        k ^= Zobrist::PSQ[rook][rfrom] ^ Zobrist::PSQ[rook][rto];
        st->nonPawnKey[us] ^= Zobrist::PSQ[rook][rfrom] ^ Zobrist::PSQ[rook][rto];

        captured = NO_PIECE;
    }

    if (captured) {
        Square capsq = to;

        if (type_of(captured) == PAWN) {
            if (type_of(m) == EN_PASSANT)
                capsq -= pawn_push(us);
            st->pawnKey ^= Zobrist::PSQ[captured][capsq];
        } else {
            st->nonPawnKey[them] ^= Zobrist::PSQ[captured][capsq];
            if (type_of(captured) == KNIGHT || type_of(captured) == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[captured][capsq];
            st->nonPawnMaterial[them] -= SEE_PIECE_VALUE[type_of(captured)];
        }

        st->dirty.remove(captured, capsq);
        remove_piece(capsq);

        k ^= Zobrist::PSQ[captured][capsq];
        st->rule50 = 0;
    }

    k ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
    if (type_of(pc) != PAWN) {
        st->nonPawnKey[us] ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
        if (type_of(pc) == KNIGHT || type_of(pc) == BISHOP)
            st->minorPieceKey ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
    }

    if (st->epSquare != SQ_NONE) {
        k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    if (st->castlingRights && (castlingRightsMask[from] | castlingRightsMask[to])) {
        k ^= Zobrist::CASTLING[st->castlingRights];
        st->castlingRights &= ~(castlingRightsMask[from] | castlingRightsMask[to]);
        k ^= Zobrist::CASTLING[st->castlingRights];
    }

    if (type_of(m) != CASTLING) {
        move_piece(from, to);
        st->dirty.remove(pc, from);
        if (type_of(m) != PROMOTION)
            st->dirty.add(pc, to);
    }

    if (type_of(pc) == PAWN) {
        if ((int(to) ^ int(from)) == 16
            && (pawn_attacks_bb(us, to - pawn_push(us)) & pieces(them, PAWN))) {
            st->epSquare = to - pawn_push(us);
            k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        } else if (type_of(m) == PROMOTION) {
            const PieceType promo      = promotion_type(m);
            const Piece     promoPiece = make_piece(us, promo);

            remove_piece(to);
            put_piece(promoPiece, to);
            st->dirty.add(promoPiece, to);

            k ^= Zobrist::PSQ[pc][to] ^ Zobrist::PSQ[promoPiece][to];
            st->pawnKey ^= Zobrist::PSQ[pc][to];
            st->nonPawnMaterial[us] += SEE_PIECE_VALUE[promo];
            st->nonPawnKey[us] ^= Zobrist::PSQ[promoPiece][to];
            if (promo == KNIGHT || promo == BISHOP)
                st->minorPieceKey ^= Zobrist::PSQ[promoPiece][to];
        }

        st->pawnKey ^= Zobrist::PSQ[pc][from] ^ Zobrist::PSQ[pc][to];
        st->rule50 = 0;
    }

    st->capturedPiece = captured;
    st->key           = k;

    sideToMove = ~sideToMove;
    set_check_info();
    st->checkersBB =
        givesCheck ? attackers_to(king_square(sideToMove)) & pieces(~sideToMove) : Bitboard(0);
    st->repetitionKey = compute_repetition_key();

    st->repetition = 0;
    const int end  = std::min(st->rule50, st->pliesFromNull);
    if (end >= 4) {
        StateInfo* stp = st->previous->previous;
        for (int i = 4; i <= end; i += 2) {
            stp = stp->previous->previous;
            if (stp->repetitionKey == st->repetitionKey) {
                st->repetition = stp->repetition ? -i : i;
                break;
            }
        }
    }

    assert(pos_is_ok());
}

void Position::undo_move(Move m) {
    assert(is_ok(m));

    sideToMove = ~sideToMove;

    const Color  us   = sideToMove;
    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == PROMOTION) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), to);
    }

    if (type_of(m) == CASTLING) {
        Square rfrom, rto;
        do_castling<false>(us, from, to, rfrom, rto);
    } else {
        move_piece(to, from);

        if (st->capturedPiece) {
            Square capsq = to;
            if (type_of(m) == EN_PASSANT)
                capsq -= pawn_push(us);
            put_piece(st->capturedPiece, capsq);
        }
    }

    st = st->previous;
    --gamePly;

    assert(pos_is_ok());
}

void Position::do_null_move(StateInfo& newSt) {
    assert(!checkers());
    assert(&newSt != st);

    newSt          = *st;
    newSt.previous = st;
    newSt.dirty.clear();
    st             = &newSt;

    if (st->epSquare != SQ_NONE) {
        st->key ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    st->key ^= Zobrist::SIDE;
    ++st->rule50;
    st->pliesFromNull = 0;

    sideToMove = ~sideToMove;
    set_check_squares();

    st->repetition    = 0;
    st->repetitionKey = st->key;

    assert(pos_is_ok());
}

void Position::undo_null_move() {
    assert(!checkers());
    st         = st->previous;
    sideToMove = ~sideToMove;
}

// ------------------------------------------------ static exchange evaluation

bool Position::see_ge(Move m, int threshold) const {
    assert(is_ok(m));

    const MoveType moveType = type_of(m);
    const Square   from     = from_sq(m);
    const Square   to       = to_sq(m);

    int      swap;
    Bitboard occupied;

    if (moveType == NORMAL) {
        swap = SEE_PIECE_VALUE[type_of(piece_on(to))] - threshold;
        if (swap < 0)
            return false;
        swap = SEE_PIECE_VALUE[type_of(piece_on(from))] - swap;
        if (swap <= 0)
            return true;
        occupied = (pieces() ^ from) | to;
    } else {
        if (moveType == CASTLING)
            return VALUE_ZERO >= threshold;

        const PieceType victim   = moveType == EN_PASSANT ? PAWN : type_of(piece_on(to));
        const PieceType occupant = moveType == PROMOTION ? promotion_type(m)
                                                         : type_of(piece_on(from));
        int gain = SEE_PIECE_VALUE[victim];
        if (moveType == PROMOTION)
            gain += SEE_PIECE_VALUE[occupant] - SEE_PIECE_VALUE[PAWN];
        swap = gain - threshold;
        if (swap < 0)
            return false;
        swap = SEE_PIECE_VALUE[occupant] - swap;
        if (swap <= 0)
            return true;
        occupied = pieces() ^ from;
        if (moveType == EN_PASSANT)
            occupied ^= to - pawn_push(sideToMove);
        occupied |= to;
    }

    Color    stm       = sideToMove;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int      res = 1;

    while (true) {
        stm = ~stm;
        attackers &= occupied;

        if (!(stmAttackers = attackers & pieces(stm)))
            break;

        if (pinners(~stm) & occupied) {
            stmAttackers &= ~blockers_for_king(stm);
            if (!stmAttackers)
                break;
        }

        res ^= 1;

        if ((bb = stmAttackers & pieces(PAWN))) {
            if ((swap = SEE_PIECE_VALUE[PAWN] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(KNIGHT))) {
            if ((swap = SEE_PIECE_VALUE[KNIGHT] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
        } else if ((bb = stmAttackers & pieces(BISHOP))) {
            if ((swap = SEE_PIECE_VALUE[BISHOP] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(ROOK))) {
            if ((swap = SEE_PIECE_VALUE[ROOK] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN);
        } else if ((bb = stmAttackers & pieces(QUEEN))) {
            if ((swap = SEE_PIECE_VALUE[QUEEN] - swap) < res)
                break;
            occupied ^= least_significant_square_bb(bb);
            attackers |= (attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN))
                       | (attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN));
        } else
            return (attackers & ~pieces(stm)) ? bool(res ^ 1) : bool(res);
    }

    return bool(res);
}

// ---------------------------------------------------------------- draws

bool Position::is_draw(int ply) const {
    if (!pieces(PAWN, ROOK, QUEEN)) {
        const Bitboard minors = pieces(KNIGHT, BISHOP);
        if (!more_than_one(minors))
            return true;
        constexpr Bitboard dark = 0xAA55AA55AA55AA55ULL;
        if (!pieces(KNIGHT) && (!(minors & dark) || !(minors & ~dark)))
            return true;
    }

    if (st->rule50 > 99 && (!checkers() || MoveList<LEGAL>(*this).size()))
        return true;

    return st->repetition && st->repetition < ply;
}

bool Position::has_repeated() const {
    const StateInfo* stc = st;
    int              end = std::min(st->rule50, st->pliesFromNull);

    while (end-- >= 4) {
        if (stc->repetition)
            return true;
        stc = stc->previous;
    }
    return false;
}

// ------------------------------------------------------------- debugging

Key Position::compute_key() const {
    Key k = 0;

    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }

    if (st->epSquare != SQ_NONE)
        k ^= Zobrist::EN_PASSANT[file_of(st->epSquare)];
    if (sideToMove == BLACK)
        k ^= Zobrist::SIDE;

    return k ^ Zobrist::CASTLING[st->castlingRights];
}

Key Position::compute_repetition_key() const {
    if (st->epSquare == SQ_NONE)
        return st->key;

    const Color  us = sideToMove, them = ~us;
    const Square ep = st->epSquare, captured = ep - pawn_push(us);
    Bitboard     candidates = pawn_attacks_bb(them, ep) & pieces(us, PAWN);
    while (candidates) {
        const Square   from     = pop_lsb(candidates);
        const Bitboard occupied = (pieces() ^ from ^ captured) | ep;
        if (!(attackers_to(king_square(us), occupied) & (pieces(them) ^ captured)))
            return st->key;
    }
    return st->key ^ Zobrist::EN_PASSANT[file_of(ep)];
}

Key Position::compute_pawn_key() const {
    Key k = 0;
    for (Bitboard b = pieces(PAWN); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

Key Position::compute_minor_piece_key() const {
    Key k = 0;
    for (Bitboard b = pieces(KNIGHT, BISHOP); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

Key Position::compute_non_pawn_key(Color c) const {
    Key k = 0;
    for (Bitboard b = pieces(c) & ~pieces(PAWN); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::PSQ[piece_on(s)][s];
    }
    return k;
}

bool Position::pos_is_ok() const {
    if (piece_on(king_square(WHITE)) != W_KING || piece_on(king_square(BLACK)) != B_KING)
        return false;

    if (count<KING>(WHITE) != 1 || count<KING>(BLACK) != 1)
        return false;

    if (attackers_to(king_square(~sideToMove)) & pieces(sideToMove))
        return false;

    if (pieces(PAWN) & (RANK_1BB | RANK_8BB))
        return false;

    if ((pieces(WHITE) & pieces(BLACK)) || (pieces(WHITE) | pieces(BLACK)) != pieces())
        return false;

    for (PieceType p1 = PAWN; p1 <= KING; ++p1)
        for (PieceType p2 = PieceType(int(p1) + 1); p2 <= KING; ++p2)
            if (pieces(p1) & pieces(p2))
                return false;

    if (st->key != compute_key() || st->repetitionKey != compute_repetition_key()
        || st->pawnKey != compute_pawn_key()
        || st->minorPieceKey != compute_minor_piece_key()
        || st->nonPawnKey[WHITE] != compute_non_pawn_key(WHITE)
        || st->nonPawnKey[BLACK] != compute_non_pawn_key(BLACK))
        return false;

    return true;
}

void Position::clone_into(Position& dst, std::vector<StateInfo>& storage) const {
    std::vector<const StateInfo*> chain;
    for (const StateInfo* p = st; p != nullptr; p = p->previous)
        chain.push_back(p);

    storage.clear();
    storage.reserve(chain.size());
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        storage.push_back(**it);
        storage.back().previous = storage.size() > 1 ? &storage[storage.size() - 2] : nullptr;
    }

    std::memcpy(dst.board, board, sizeof(board));
    std::memcpy(dst.byTypeBB, byTypeBB, sizeof(byTypeBB));
    std::memcpy(dst.byColorBB, byColorBB, sizeof(byColorBB));
    std::memcpy(dst.pieceCount, pieceCount, sizeof(pieceCount));
    std::memcpy(dst.castlingRightsMask, castlingRightsMask, sizeof(castlingRightsMask));
    std::memcpy(dst.castlingRookSquare, castlingRookSquare, sizeof(castlingRookSquare));
    std::memcpy(dst.castlingPath, castlingPath, sizeof(castlingPath));
    dst.chess960   = chess960;
    dst.sideToMove = sideToMove;
    dst.gamePly    = gamePly;
    dst.st         = storage.empty() ? nullptr : &storage.back();
}

std::ostream& operator<<(std::ostream& os, const Position& pos) {
    os << "\n +---+---+---+---+---+---+---+---+\n";
    for (Rank r = RANK_8; r >= RANK_1; --r) {
        for (File f = FILE_A; f <= FILE_H; ++f)
            os << " | " << PIECE_TO_CHAR[pos.piece_on(make_square(f, r))];
        os << " | " << (1 + int(r)) << "\n +---+---+---+---+---+---+---+---+\n";
    }
    os << "   a   b   c   d   e   f   g   h\n";
    os << "\nFen: " << pos.fen() << "\nKey: " << std::hex << std::uppercase << pos.key()
       << std::dec << std::nouppercase << "\n";
    return os;
}

}  // namespace boring

// ============================================================================
// SECTION: movegen.cpp
// ============================================================================
// movegen.cpp — set-wise pseudo-legal move generation.
//
// Pawn moves are produced by shifting whole bitboards; every other piece is a
// loop over its squares. Nothing here checks whether a move leaves the king in
// check — that is Position::legal()'s job, and generate<LEGAL> applies it.



namespace boring {

namespace {

// Emit the promotions for a pawn arriving on `to` from direction D.
//
// Queen promotions belong to CAPTURES (they are the only promotions quiescence
// search should see). Under-promotions follow their move: a capture-promotion's
// under-promotions go with CAPTURES, a push-promotion's with QUIETS. That keeps
// the two sets disjoint and their union complete.
template<GenType Type, Direction D, bool Enemy>
ExtMove* make_promotions(ExtMove* moveList, Square to) {
    constexpr bool all = (Type == EVASIONS || Type == NON_EVASIONS);

    if constexpr (Type == CAPTURES || all)
        *moveList++ = make_move<PROMOTION>(to - D, to, QUEEN);

    if constexpr ((Type == CAPTURES && Enemy) || (Type == QUIETS && !Enemy) || all) {
        *moveList++ = make_move<PROMOTION>(to - D, to, ROOK);
        *moveList++ = make_move<PROMOTION>(to - D, to, BISHOP);
        *moveList++ = make_move<PROMOTION>(to - D, to, KNIGHT);
    }

    return moveList;
}

template<Color Us, GenType Type>
ExtMove* generate_pawn_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    constexpr Color     Them     = ~Us;
    constexpr Bitboard  TRank7BB = (Us == WHITE ? RANK_7BB : RANK_2BB);
    constexpr Bitboard  TRank3BB = (Us == WHITE ? RANK_3BB : RANK_6BB);
    constexpr Direction Up       = pawn_push(Us);
    constexpr Direction UpRight  = (Us == WHITE ? NORTH_EAST : SOUTH_WEST);
    constexpr Direction UpLeft   = (Us == WHITE ? NORTH_WEST : SOUTH_EAST);

    const Bitboard pawnsOn7    = pos.pieces(Us, PAWN) & TRank7BB;
    const Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;
    const Bitboard emptySquares = ~pos.pieces();

    // When in check, the only capture that helps is taking the checker.
    const Bitboard enemies = (Type == EVASIONS) ? pos.checkers() : pos.pieces(Them);

    // --- single and double pushes ---
    if constexpr (Type != CAPTURES) {
        Bitboard b1 = shift<Up>(pawnsNotOn7) & emptySquares;
        Bitboard b2 = shift<Up>(b1 & TRank3BB) & emptySquares;

        if constexpr (Type == EVASIONS) {
            // `target` is "block the check or capture the checker"; a push can
            // only ever do the former, and it is already masked to empty squares.
            b1 &= target;
            b2 &= target;
        }

        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++     = make_move(to - Up, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++     = make_move(to - Up - Up, to);
        }
    }

    // --- promotions ---
    if (pawnsOn7) {
        Bitboard b1 = shift<UpRight>(pawnsOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsOn7) & enemies;
        Bitboard b3 = shift<Up>(pawnsOn7) & emptySquares;

        if constexpr (Type == EVASIONS)
            b3 &= target;

        while (b1)
            moveList = make_promotions<Type, UpRight, true>(moveList, pop_lsb(b1));
        while (b2)
            moveList = make_promotions<Type, UpLeft, true>(moveList, pop_lsb(b2));
        while (b3)
            moveList = make_promotions<Type, Up, false>(moveList, pop_lsb(b3));
    }

    // --- ordinary captures and en passant ---
    if constexpr (Type != QUIETS) {
        Bitboard b1 = shift<UpRight>(pawnsNotOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsNotOn7) & enemies;

        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++     = make_move(to - UpRight, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++     = make_move(to - UpLeft, to);
        }

        if (pos.ep_square() != SQ_NONE) {
            const Square epSq = pos.ep_square();
            assert(rank_of(epSq) == relative_rank(Us, RANK_6));

            // When in check, capturing en passant only helps if the checker is
            // the pawn being captured. `target` covers blocking squares, which
            // en passant can also do, so test the captured pawn explicitly.
            if constexpr (Type == EVASIONS)
                if (!(enemies & (epSq - Up)))
                    return moveList;

            Bitboard b = pawn_attacks_bb(Them, epSq) & pawnsNotOn7;
            assert(b);

            while (b)
                *moveList++ = make_move<EN_PASSANT>(pop_lsb(b), epSq);
        }
    }

    return moveList;
}

template<Color Us, PieceType Pt>
ExtMove* generate_piece_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    static_assert(Pt != KING && Pt != PAWN, "kings and pawns are generated separately");

    Bitboard bb = pos.pieces(Us, Pt);

    while (bb) {
        const Square from = pop_lsb(bb);
        Bitboard     b    = attacks_bb(Pt, from, pos.pieces()) & target;

        while (b)
            *moveList++ = make_move(from, pop_lsb(b));
    }

    return moveList;
}

template<Color Us, GenType Type>
ExtMove* generate_all(const Position& pos, ExtMove* moveList) {
    const Square   ksq      = pos.king_square(Us);
    const Bitboard checkers = pos.checkers();

    // Under double check nothing but a king move can help, so skip everything
    // else rather than generating moves that all turn out to be illegal.
    const bool onlyKingMoves = (Type == EVASIONS) && more_than_one(checkers);

    Bitboard target = 0;

    if (!onlyKingMoves) {
        target = (Type == EVASIONS)     ? BETWEEN_BB[ksq][lsb(checkers)]
               : (Type == NON_EVASIONS) ? ~pos.pieces(Us)
               : (Type == CAPTURES)     ? pos.pieces(~Us)
                                        : ~pos.pieces();  // QUIETS

        moveList = generate_pawn_moves<Us, Type>(pos, moveList, target);
        moveList = generate_piece_moves<Us, KNIGHT>(pos, moveList, target);
        moveList = generate_piece_moves<Us, BISHOP>(pos, moveList, target);
        moveList = generate_piece_moves<Us, ROOK>(pos, moveList, target);
        moveList = generate_piece_moves<Us, QUEEN>(pos, moveList, target);
    }

    // The king can go anywhere not occupied by his own men; whether the square
    // is attacked is settled by Position::legal().
    {
        Bitboard b = attacks_bb<KING>(ksq)
                   & ((Type == EVASIONS) ? ~pos.pieces(Us) : target);

        while (b)
            *moveList++ = make_move(ksq, pop_lsb(b));
    }

    if constexpr (Type == QUIETS || Type == NON_EVASIONS) {
        constexpr CastlingRights KingSide  = (Us == WHITE ? WHITE_OO : BLACK_OO);
        constexpr CastlingRights QueenSide = (Us == WHITE ? WHITE_OOO : BLACK_OOO);

        // Encoded king-takes-own-rook: in Chess960 the king's destination alone
        // does not identify the move, but the rook's square always does.
        for (CastlingRights cr : {KingSide, QueenSide})
            if (pos.can_castle(cr) && !pos.castling_impeded(cr))
                *moveList++ = make_move<CASTLING>(ksq, pos.castling_rook_square(cr));
    }

    return moveList;
}

}  // namespace

// CAPTURES     — captures and queen promotions. Assumes we are not in check.
// QUIETS       — everything else. Assumes we are not in check.
// NON_EVASIONS — both of the above. Assumes we are not in check.
// EVASIONS     — replies to a check. Assumes we *are* in check.
template<GenType Type>
ExtMove* generate(const Position& pos, ExtMove* moveList) {
    static_assert(Type != LEGAL, "generate<LEGAL> has its own specialisation");
    assert((Type == EVASIONS) == bool(pos.checkers()));

    return pos.side_to_move() == WHITE ? generate_all<WHITE, Type>(pos, moveList)
                                       : generate_all<BLACK, Type>(pos, moveList);
}

template ExtMove* generate<CAPTURES>(const Position&, ExtMove*);
template ExtMove* generate<QUIETS>(const Position&, ExtMove*);
template ExtMove* generate<EVASIONS>(const Position&, ExtMove*);
template ExtMove* generate<NON_EVASIONS>(const Position&, ExtMove*);

bool has_legal_move(const Position& pos) {
    const Color us = pos.side_to_move();
    if (!pos.checkers()) {
        // An unpinned pawn pushing into an empty square cannot expose its
        // king. A last-rank arrival is a legal promotion, so also proves this.
        const Bitboard pawns = pos.pieces(us, PAWN) & ~pos.blockers_for_king(us);
        const Bitboard pushes = us == WHITE ? shift<NORTH>(pawns) : shift<SOUTH>(pawns);
        if (pushes & ~pos.pieces())
            return true;

        // This is especially useful in sparse endings. Reuse legal() so king
        // departure x-rays and protected captures have exactly one definition.
        const Square king = pos.king_square(us);
        Bitboard destinations = attacks_bb<KING>(king) & ~pos.pieces(us);
        while (destinations)
            if (pos.legal(make_move(king, pop_lsb(destinations))))
                return true;
    }

    // A blocked king does not establish stalemate: pinned moves along a ray,
    // captures, promotions, en passant or Chess960 castling can still be legal.
    ExtMove moves[MAX_MOVES];
    ExtMove* end = pos.checkers() ? generate<EVASIONS>(pos, moves)
                                 : generate<NON_EVASIONS>(pos, moves);
    for (ExtMove* it = moves; it != end; ++it)
        if (pos.legal(*it))
            return true;
    return false;
}

// Generate pseudo-legal moves, then drop the ones that leave our king in check.
// Only three kinds of move can possibly be illegal, so the filter is cheap:
// moves by a pinned piece, king moves, and en passant.
template<>
ExtMove* generate<LEGAL>(const Position& pos, ExtMove* moveList) {
    const Color    us     = pos.side_to_move();
    const Bitboard pinned = pos.blockers_for_king(us) & pos.pieces(us);
    const Square   ksq    = pos.king_square(us);

    ExtMove* cur = moveList;

    moveList = pos.checkers() ? generate<EVASIONS>(pos, moveList)
                              : generate<NON_EVASIONS>(pos, moveList);

    while (cur != moveList) {
        const Move m = *cur;

        if (((pinned & from_sq(m)) || from_sq(m) == ksq || type_of(m) == EN_PASSANT)
            && !pos.legal(m))
            *cur = *(--moveList);  // overwrite with the last move and re-test
        else
            ++cur;
    }

    return moveList;
}

}  // namespace boring

// ============================================================================
// SECTION: nnue_v2.cpp
// ============================================================================
// normal — Pure HCE build (all eval logic lives in header-inlined nnue_v2.h).

// ============================================================================
// SECTION: tt.cpp
// ============================================================================
// Cadenza 4.1 — Lazy SMP multi-threaded chess engine (GPL-3.0-or-later).
// tt.cpp — lock-free XOR-verified transposition table storage and replacement.


#if defined(__linux__)
#endif
#if defined(_WIN32)
#endif

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__))
#endif

namespace boring {

TranspositionTable TT;

namespace {

inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
    return uint64_t((__uint128_t(a) * __uint128_t(b)) >> 64);
}

}  // namespace

bool TTEntry::save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation) {
    const TTEntry  cur    = load_relaxed();
    const uint16_t k16    = uint16_t(k);
    const bool     sameK  = (cur.depth8 != 0) && (cur.decoded_key16() == k16);

    uint16_t newMove = cur.move16;
    if (m != MOVE_NONE || !sameK)
        newMove = uint16_t(m);

    if (b == BOUND_EXACT || !sameK || d - DEPTH_ENTRY_OFFSET + 2 * pv > int(cur.depth8) - 4) {
        assert(d > DEPTH_ENTRY_OFFSET);
        assert(d < 256 + DEPTH_ENTRY_OFFSET);

        const uint8_t  newDepth = uint8_t(d - DEPTH_ENTRY_OFFSET);
        const uint8_t  newGenB  = uint8_t(generation | (uint8_t(pv) << 2) | b);
        const int16_t  newVal   = int16_t(v);
        const int16_t  newEval  = int16_t(ev);
        const uint16_t encKey   = uint16_t(k16 ^ payload_xor(newMove, newVal, newEval, newDepth, newGenB));

        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(value16).store(newVal, std::memory_order_relaxed);
        std::atomic_ref<int16_t>(eval16).store(newEval, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(depth8).store(newDepth, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(genBound8).store(newGenB, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
        return true;
    } else if (newMove != cur.move16) {
        // Only move updated for an existing matching key: keep XOR checksum consistent.
        const uint16_t encKey =
            uint16_t(k16 ^ payload_xor(newMove, cur.value16, cur.eval16, cur.depth8, cur.genBound8));
        std::atomic_ref<uint16_t>(move16).store(newMove, std::memory_order_relaxed);
        std::atomic_ref<uint16_t>(key16).store(encKey, std::memory_order_relaxed);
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
    const TTEntry  cur    = entry->load_relaxed();
    const uint16_t k16    = cur.decoded_key16();
    const int16_t  newEv  = int16_t(eval);
    const uint16_t encKey =
        uint16_t(k16 ^ TTEntry::payload_xor(cur.move16, cur.value16, newEv, cur.depth8, cur.genBound8));
    std::atomic_ref<int16_t>(entry->eval16).store(newEv, std::memory_order_relaxed);
    std::atomic_ref<uint16_t>(entry->key16).store(encKey, std::memory_order_relaxed);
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

TTEntry* TranspositionTable::probe(Key key, bool& found, TTEntry& outData) const {
    TTEntry* const tte   = cluster_for(key)->entry;
    const uint16_t key16 = uint16_t(key);

    TTEntry snaps[CLUSTER_SIZE];
    for (int i = 0; i < CLUSTER_SIZE; ++i) {
        snaps[i] = tte[i].load_relaxed();
        if (!snaps[i].depth8) {
            found   = false;
            outData = TTEntry{};
            return &tte[i];
        }
        if (snaps[i].decoded_key16() == key16) {
            const uint8_t refreshed = uint8_t(generation8 | (snaps[i].genBound8 & (GENERATION_DELTA - 1)));
            // Avoid dirtying shared cache lines when generation already matches.
            if (refreshed != snaps[i].genBound8) {
                std::atomic_ref<uint8_t>(tte[i].genBound8).store(refreshed, std::memory_order_relaxed);
                snaps[i].genBound8 = refreshed;
            }
            found   = true;
            outData = snaps[i];
            return &tte[i];
        }
    }

    int replaceIdx = 0;
    for (int i = 1; i < CLUSTER_SIZE; ++i)
        if (snaps[replaceIdx].depth8
                - ((GENERATION_CYCLE + generation8 - snaps[replaceIdx].genBound8) & GENERATION_MASK)
            > snaps[i].depth8
                  - ((GENERATION_CYCLE + generation8 - snaps[i].genBound8) & GENERATION_MASK))
            replaceIdx = i;

    found   = false;
    outData = snaps[replaceIdx];
    return &tte[replaceIdx];
}

int TranspositionTable::hashfull() const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < CLUSTER_SIZE; ++j)
            cnt += std::atomic_ref<uint8_t>(const_cast<uint8_t&>(table[i].entry[j].depth8))
                       .load(std::memory_order_relaxed)
                != 0;
    return cnt / CLUSTER_SIZE;
}

}  // namespace boring

// ============================================================================
// SECTION: movepick.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// movepick.cpp — staged move generation and threat/history-guided ordering.



namespace boring {

namespace {

enum Stage {
    MAIN_TT,
    CAPTURE_INIT,
    GOOD_CAPTURE,
    REFUTATION,
    QUIET_INIT,
    QUIET,
    BAD_CAPTURE,

    EVASION_TT,
    EVASION_INIT,
    EVASION,

    QSEARCH_TT,
    QCAPTURE_INIT,
    QCAPTURE,

    PROBCUT_TT,
    PROBCUT_INIT,
    PROBCUT
};

constexpr int GOOD_CAPTURE_BASE = -55;

void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {
    for (ExtMove *sortedEnd = begin, *p = begin + 1; p < end; ++p)
        if (p->value >= limit) {
            const ExtMove tmp = *p;
            *p                = *++sortedEnd;

            ExtMove* q = sortedEnd;
            for (; q != begin && *(q - 1) < tmp; --q)
                *q = *(q - 1);
            *q = tmp;
        }
}

}  // namespace

MovePicker::MovePicker(const Position&         p,
                       Move                    ttm,
                       int                     d,
                       const ButterflyHistory* mh,
                       const PawnHistory*      ph,
                       const CaptureHistory*   ch,
                       const PieceToHistory**  continuation,
                       const Move*             killers,
                       Move                    counter,
                       ThreatInfo*             thr,
                       bool*                   thrReady
#ifdef S1C_MOD
                       ,
                       const LowPlyHistory*    lph,
                       int                     searchPly
#endif
)
    : pos(p),
      mainHistory(mh),
      pawnHistory(ph),
      captureHistory(ch),
      continuationHistory(continuation),
      threats(thr),
      threatsReady(thrReady),
#ifdef S1C_MOD
      lowPlyHistory(lph),
      ply(searchPly),
#endif
      ttMove(ttm),
      refutations{{killers[0], 0}, {killers[1], 0}, {counter, 0}},
      depth(d) {
    assert(d > 0);
    stage = (pos.checkers() ? EVASION_TT : MAIN_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position&         p,
                       Move                    ttm,
                       const ButterflyHistory* mh,
                       const CaptureHistory*   ch,
                       const PieceToHistory**  continuation)
    : pos(p),
      mainHistory(mh),
      captureHistory(ch),
      continuationHistory(continuation),
      ttMove(ttm),
      refutations{{MOVE_NONE, 0}, {MOVE_NONE, 0}, {MOVE_NONE, 0}},
      depth(0) {
    stage = (pos.checkers() ? EVASION_TT : QSEARCH_TT) + !(ttm && pos.pseudo_legal(ttm));
}

MovePicker::MovePicker(const Position& p, Move ttm, int th, const CaptureHistory* ch)
    : pos(p),
      mainHistory(nullptr),
      captureHistory(ch),
      continuationHistory(nullptr),
      ttMove(ttm),
      refutations{{MOVE_NONE, 0}, {MOVE_NONE, 0}, {MOVE_NONE, 0}},
      depth(0),
      threshold(th) {
    assert(!pos.checkers());
    stage = PROBCUT_TT
          + !(ttm && pos.capture_stage(ttm) && pos.pseudo_legal(ttm)
              && pos.see_ge(ttm, threshold));
}

template<>
void MovePicker::score<CAPTURES>() {
    for (ExtMove& m : *this) {
        const Piece     moved    = pos.moved_piece(m);
        const PieceType captured = pos.captured_piece_type(m);
        const int       promo    = type_of(m) == PROMOTION
                                     ? SEE_PIECE_VALUE[promotion_type(m)] - SEE_PIECE_VALUE[PAWN]
                                     : 0;
#ifdef S1B_CORRHIST
        m.value = 7 * (SEE_PIECE_VALUE[captured] + promo)
                + (*captureHistory)(moved, to_sq(m), captured);
#else
        m.value = 7 * (SEE_PIECE_VALUE[captured] + promo)
                + (*captureHistory)(moved, to_sq(m), captured) / 16;
#endif
    }
}

template<>
void MovePicker::score<QUIETS>() {
    const Color us      = pos.side_to_move();
    const Key   pawnKey = pos.pawn_key();

    for (ExtMove& m : *this) {
        const Piece     moved   = pos.moved_piece(m);
        const PieceType pt      = type_of(moved);
        const Square    from    = from_sq(m);
        const Square    to      = to_sq(m);
        const bool      fromThr = threats->threatened(pt, from);
        const bool      toThr   = threats->threatened(pt, to);

        int v = 2 * (*mainHistory)(us, m, fromThr, toThr);

        if (pawnHistory)
            v += (*pawnHistory)(pawnKey, moved, to);
#ifdef S1C_MOD
        if (lowPlyHistory && ply < LOW_PLY_HIST_PLIES)
            v += 2 * (*lowPlyHistory)(ply, m);
#endif

        if (continuationHistory) {
            v += 2 * (*continuationHistory[0])(moved, to);
            v += (*continuationHistory[1])(moved, to);
            v += (*continuationHistory[3])(moved, to);
            v += (*continuationHistory[5])(moved, to) / 2;
        }

        // Strong chess prior: escaping a lesser-piece threat is urgent;
        // walking into one is usually bad.
        if (fromThr && !toThr)
            v += (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 3500);
        else if (toThr && !fromThr)
            v -= (pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 4000);

        m.value = v;
    }
}

template<>
void MovePicker::score<EVASIONS>() {
    const Color us = pos.side_to_move();

    for (ExtMove& m : *this) {
        if (pos.capture(m))
            m.value = (1 << 28) + SEE_PIECE_VALUE[pos.captured_piece_type(m)]
                    - int(type_of(pos.moved_piece(m)));
        else {
            m.value = (*mainHistory)(us, m, false, false);
            if (continuationHistory)
                m.value += (*continuationHistory[0])(pos.moved_piece(m), to_sq(m));
        }
    }
}

Move MovePicker::next_move(bool skipQuiets) {
    switch (stage) {

    case MAIN_TT:
    case EVASION_TT:
    case QSEARCH_TT:
    case PROBCUT_TT:
        ++stage;
        return ttMove;

    case CAPTURE_INIT:
    case QCAPTURE_INIT:
        cur = endBadCaptures = moves;
        endMoves             = generate<CAPTURES>(pos, cur);

        score<CAPTURES>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        return next_move(skipQuiets);

    case GOOD_CAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m == ttMove)
                continue;

            const int capHist =
                (*captureHistory)(pos.moved_piece(m), to_sq(m), pos.captured_piece_type(m));
            if (pos.see_ge(m, GOOD_CAPTURE_BASE - capHist / 64))
                return m;

            *endBadCaptures++ = m;
        }

        cur      = refutations;
        endMoves = refutations + 3;
        if (refutations[2].move == refutations[0].move
            || refutations[2].move == refutations[1].move)
            --endMoves;

        ++stage;
        [[fallthrough]];

    case REFUTATION:
        while (cur < endMoves) {
            const Move m = (cur++)->move;
            if (m != MOVE_NONE && m != ttMove && !pos.capture(m) && pos.pseudo_legal(m))
                return m;
        }

        ++stage;
        [[fallthrough]];

    case QUIET_INIT:
        if (!skipQuiets) {
            if (threatsReady && !*threatsReady) {
                *threats      = compute_threats(pos);
                *threatsReady = true;
            }
            cur      = endBadCaptures;
            endMoves = generate<QUIETS>(pos, cur);

            score<QUIETS>();
            partial_insertion_sort(cur, endMoves, -3000 * depth);
        }

        ++stage;
        [[fallthrough]];

    case QUIET:
        if (!skipQuiets)
            while (cur < endMoves) {
                const Move m = *cur++;
                if (m != ttMove && m != refutations[0].move && m != refutations[1].move
                    && m != refutations[2].move)
                    return m;
            }

        cur      = moves;
        endMoves = endBadCaptures;

        ++stage;
        [[fallthrough]];

    case BAD_CAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove)
                return m;
        }
        return MOVE_NONE;

    case EVASION_INIT:
        cur      = moves;
        endMoves = generate<EVASIONS>(pos, cur);

        score<EVASIONS>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        [[fallthrough]];

    case EVASION:
    case QCAPTURE:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove)
                return m;
        }
        return MOVE_NONE;

    case PROBCUT_INIT:
        cur      = moves;
        endMoves = generate<CAPTURES>(pos, cur);

        score<CAPTURES>();
        partial_insertion_sort(cur, endMoves, std::numeric_limits<int>::min());

        ++stage;
        [[fallthrough]];

    case PROBCUT:
        while (cur < endMoves) {
            const Move m = *cur++;
            if (m != ttMove && pos.see_ge(m, threshold))
                return m;
        }
        return MOVE_NONE;
    }

    assert(false);
    return MOVE_NONE;
}

}  // namespace boring

// ============================================================================
// SECTION: timeman.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// timeman.cpp — smooth clock allocation across sudden-death, increment, and movestogo controls.



namespace boring {

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead) {
    init(limits, us, ply, moveOverhead, Config{});
}

void TimeManager::init(const LimitsType& limits, Color us, int ply, TimePoint moveOverhead,
                       const Config& cfg) {
    startTime = limits.startTime;
    clockTime = limits.time[us];

    if (limits.movetime) {
        optimumTime = 0;
        maximumTime = std::max<TimePoint>(1, limits.movetime - moveOverhead);
        return;
    }

    if (!limits.use_time_management()) {
        optimumTime = maximumTime = 0;
        return;
    }

    const TimePoint left = std::max<TimePoint>(1, limits.time[us] - moveOverhead);
    const TimePoint inc  = limits.inc[us];
#ifdef S1D_TM
    const int effPly = std::min(ply, 72);
    const int mtg    = limits.movestogo
                         ? std::min(limits.movestogo, 40)
                         : std::max(20, 36 - (16 * effPly) / 72);

    TimePoint base = left / mtg + inc * 85 / 100;

    // Opening ramp: keep moves 1-8 lean so peak budget lands in middlegame (moves 14-35).
    const int rampPly   = std::min(ply, 24);
    const int rampScale = 65 + 35 * rampPly / 24;
    base                = base * rampScale / 100;

    const TimePoint cap = std::max<TimePoint>(1, limits.movestogo ? left / 2 : left * 3 / 10);
    optimumTime         = std::clamp<TimePoint>(base, TimePoint(1), cap);
    maximumTime         = std::clamp<TimePoint>(optimumTime * 42 / 10, TimePoint(1),
                                                std::max<TimePoint>(1, left * 6 / 10));
    (void) cfg;
#else
    const int       effPly = std::min(ply, 60);
    const int       mtg    = limits.movestogo ? std::min(limits.movestogo, 40)
                                              : std::max(14, 24 - (10 * effPly) / 60);

    TimePoint base = left / mtg + inc * cfg.incPct / 100;

    // Gentle ramp-up from the opening into the middlegame (reaches 100% by ply 32).
    const int rampPly   = std::min(ply, 32);
    const int rampScale = cfg.rampBase + (100 - cfg.rampBase) * rampPly / 32;
    base                = base * rampScale / 100;

    const TimePoint cap = std::max<TimePoint>(1, limits.movestogo ? left / 2 : left * 4 / 10);
    optimumTime         = std::clamp<TimePoint>(base, TimePoint(1), cap);
#ifdef C4_TM_SAFE
    const TimePoint hardCap =
        (left < 300) ? std::max<TimePoint>(1, std::min<TimePoint>(left * 5 / 10, left > 30 ? left - 25 : left / 2))
                     : std::max<TimePoint>(1, left * 7 / 10);
    maximumTime         = std::clamp<TimePoint>(optimumTime * cfg.maxMul10 / 10, TimePoint(1), hardCap);
#else
    maximumTime         = std::clamp<TimePoint>(optimumTime * cfg.maxMul10 / 10, TimePoint(1),
                                                std::max<TimePoint>(1, left * 7 / 10));
#endif
#endif
}

}  // namespace boring

// ============================================================================
// SECTION: search.cpp
// ============================================================================
// FORGE v2 — Phase 1b: clean, high-selectivity single-thread alpha-beta search.
// GPL-3.0-or-later.
//
// Phase 1b upgrades over Phase 1a:
//  - Threat-aware butterfly history + pawn-structure history + 6-ply contHist
//  - 6-table correction history (pawn, minor, white/black non-pawn, cont2, prevMove)
//  - 1024-scaled fractional LMR + hindsight deeper/shallower LMR re-search
//  - Two-stage IIR, tighter qsearch SEE (>= 0), capture futility + capHist SEE pruning
//  - Singular extensions from depth 5 + double/negative extensions




namespace boring {

namespace Search {

int               Threads      = 1;
int               MoveOverhead = 30;
int               MultiPV      = 1;
std::atomic<bool> Ponder{false};
bool              AdaptiveTime = true;
int               Contempt     = 0;

}  // namespace Search

using namespace Search;

namespace {

enum NodeType { NonPV, PV, Root };

// --------------------------------------------------------------- SPSA tunable params
// Zero-overhead constexpr in standard builds; UCI spin options when -DFORGE_TUNE;
// thread_local ints when -DFORGE_EMBED_SPSA.
#ifdef FORGE_EMBED_SPSA
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) thread_local int Name = Default;
#elif defined(FORGE_TUNE)
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) int Name = Default;
#else
#define FORGE_TUNE_PARAM(Name, Default, MinV, MaxV) constexpr int Name = Default;
#endif

#ifdef FORGE_TUNE_HEADER
#include FORGE_TUNE_HEADER
#else
#define FORGE_TUNE_PARAMS(X)           \
    X(CorrScale, 40, 10, 100)          \
    X(EvalHistMul, 4, 1, 16)           \
    X(RazorBase, 105, 20, 300)         \
    X(RazorQuad, 55, 15, 150)          \
    X(RfpMargin, 42, 15, 100)          \
    X(RfpImp, 24, 0, 80)               \
    X(NmpEvalDiv, 48, 16, 128)         \
    X(NmpSeMul, 5, 0, 20)              \
    X(NmpSeBase, 70, 0, 200)           \
    X(ProbcutMargin, 45, 15, 150)      \
    X(ProbcutImp, 15, 0, 60)           \
    X(LmrQuietBase, 72, 20, 150)       \
    X(LmrQuietDiv, 215, 120, 400)      \
    X(LmrNoisyBase, 25, 0, 100)        \
    X(LmrNoisyDiv, 325, 150, 600)      \
    X(LmrTtPv, 768, 0, 2048)           \
    X(LmrNotImp, 768, 0, 2048)         \
    X(LmrCutQuiet, 1280, 0, 2560)      \
    X(LmrCutNoisy, 768, 0, 2048)       \
    X(LmrTtCap, 768, 0, 2048)          \
    X(LmrCutoff, 1024, 0, 2560)        \
    X(LmrHistDiv, 11000, 4000, 25000)  \
    X(CapFutBase, 45, 0, 150)          \
    X(CapFutMul, 40, 10, 120)          \
    X(SeeNoisyMul, 160, 40, 350)       \
    X(HistPruneMul, 3500, 1000, 9000)  \
    X(FutBase, 42, 0, 150)             \
    X(FutMul, 44, 10, 120)             \
    X(SeeQuietMul, 25, 8, 80)          \
    X(SeBetaMul, 32, 8, 80)            \
    X(SeDoubleMargin, 18, 4, 60)       \
    X(AspDelta, 8, 4, 32)
#endif

#ifdef FORGE_V2_TUNE_HEADER
#include FORGE_V2_TUNE_HEADER
#else
#define FORGE_V2_TUNE_PARAMS(X)        \
    X(RfpCorrMul, 24, 0, 80)           \
    X(LmrCorrMul, 32, 0, 128)          \
    X(TmMtg, 20, 12, 36)               \
    X(TmIncPct, 92, 60, 100)           \
    X(TmMaxMul, 38, 20, 65)            \
    X(TmRampBase, 82, 60, 100)         \
    X(TmStabMin, 78, 50, 100)          \
    X(TmStabMax, 135, 105, 180)        \
    X(TmEffortBase, 155, 110, 220)     \
    X(TmEffortMul, 85, 30, 150)        \
    X(TmNextPred, 105, 50, 175)        \
    X(TmMinFloor, 55, 30, 85)
#endif

#define FORGE_ALL_TUNE_PARAMS(X)       \
    FORGE_TUNE_PARAMS(X)               \
    FORGE_V2_TUNE_PARAMS(X)

namespace TP {
FORGE_ALL_TUNE_PARAMS(FORGE_TUNE_PARAM)
}  // namespace TP

// --------------------------------------------------------------- LMR tables & worker state

struct alignas(64) Worker {
    ButterflyHistory    mainHistory;
    PawnHistory         pawnHistory;
    CaptureHistory      captureHistory;
    ContinuationHistory continuationHistory;
    CounterMoveHistory  counterMoves;
    CorrectionHistory   corrHistory;
#ifdef S1C_MOD
    LowPlyHistory       lowPlyHistory;
#endif
    PieceToHistory      sentinelContinuation;
    NNUEv2::ActiveStack accum;

    std::vector<RootMove> rootMoves;
    std::vector<RootMove> completedRootMoves;

    int                   threadIdx      = 0;
    uint64_t              nodes          = 0;
    std::atomic<uint64_t> atomicNodes{0};
    uint64_t              evalCount      = 0;
    int                   rootDepth      = 0;
    int                   completedDepth = 0;
    int                   selDepth       = 0;
    int                   pvIdx          = 0;
    int                   nmpMinPly      = 0;
    Color                 rootColor      = WHITE;
    bool                  silent         = false;
    bool                  restrictedRoot = false;
#ifdef C4_OPTIMISM
    int                   optimism[COLOR_NB] = {0, 0};
#endif

    void clear() {
        mainHistory.clear();
        pawnHistory.clear();
        captureHistory.clear();
        continuationHistory.clear();
        counterMoves.clear();
        corrHistory.clear();
#ifdef S1C_MOD
        lowPlyHistory.clear();
#endif
        sentinelContinuation = PieceToHistory{};
        rootMoves.clear();
        completedRootMoves.clear();
        nodes = evalCount = 0;
        atomicNodes.store(0, std::memory_order_relaxed);
        rootDepth = completedDepth = selDepth = pvIdx = nmpMinPly = 0;
#ifdef C4_OPTIMISM
        optimism[WHITE] = optimism[BLACK] = 0;
#endif
    }
};

#ifdef FORGE_EMBED_SPSA
struct EmbedState {
    Worker             workerObj;
    TranspositionTable ttObj;
    TimeManager        timeObj;
    LimitsType         limitsObj;
    int                lmrObj[2][64][64]{};
    std::atomic<bool>  stoppedObj{false};
};

thread_local EmbedState* g_embed = nullptr;

#define worker  (g_embed->workerObj)
#define TT      (g_embed->ttObj)
#define Time    (g_embed->timeObj)
#define Limits  (g_embed->limitsObj)
#define LMR     (g_embed->lmrObj)
#define Stopped (g_embed->stoppedObj)
#else
// Scaled by 1024: [0]=quiet, [1]=noisy.
int                                    LMR[2][64][64];
std::vector<std::unique_ptr<Worker>>   Workers;
std::vector<std::thread>               HelperThreads;
#if defined(__GNUC__) && !defined(_WIN32)
thread_local __attribute__((tls_model("initial-exec"))) Worker* CurrentWorker = nullptr;
#else
thread_local Worker* CurrentWorker = nullptr;
#endif
TimeManager                            Time;
LimitsType                             Limits;

std::atomic<bool> Stopped{false};

#define worker (*CurrentWorker)

void ensure_workers(int count) {
    count = std::clamp(count, 1, 256);
    if (int(Workers.size()) != count) {
        Workers.resize(size_t(count));
        for (int i = 0; i < count; ++i) {
            if (!Workers[i]) {
                Workers[i]            = std::make_unique<Worker>();
                Workers[i]->threadIdx = i;
            }
        }
    }
    if (!CurrentWorker)
        CurrentWorker = Workers[0].get();
}

uint64_t total_nodes() {
    uint64_t sum = 0;
    for (const auto& w : Workers) {
        if (!w)
            continue;
        if (w.get() == CurrentWorker)
            sum += w->nodes;
        else
            sum += w->atomicNodes.load(std::memory_order_relaxed);
    }
    return sum;
}

void join_helpers() {
    for (auto& th : HelperThreads)
        if (th.joinable())
            th.join();
    HelperThreads.clear();
}
#endif

std::atomic<bool>       Running{false};
std::atomic<bool>       Pondering{false};
std::atomic<bool>       StopOnPonderHit{false};
std::thread             SearchThread;
std::mutex              OutputMutex;
std::condition_variable OutputReady;
bool                    ExplicitStop = false;

// --------------------------------------------------------------- helpers

constexpr int RULE50_TT_THRESHOLD = 48;

inline Key tt_key(const Position& pos) {
    const int clock = pos.rule50_count();
    if (clock < RULE50_TT_THRESHOLD)
        return pos.key();

    uint64_t tag = uint64_t(clock) + 0x9e3779b97f4a7c15ULL;
    tag          = (tag ^ (tag >> 30)) * 0xbf58476d1ce4e5b9ULL;
    tag          = (tag ^ (tag >> 27)) * 0x94d049bb133111ebULL;
    return pos.key() ^ (tag ^ (tag >> 31));
}

inline Value eval_raw(const Position& pos) {
    const Value v = worker.accum.evaluate(pos);
    ++worker.evalCount;
#ifndef NDEBUG
    if ((worker.evalCount & 255) == 0)
        assert(v == NNUEv2::evaluate_full_global(pos));
#endif
    return v;
}

inline Value cached_static_eval(const Position& pos, TTEntry* tte, const TTEntry& ttData) {
    Value value = ttData.eval();
    if (value == VALUE_NONE) {
        value = eval_raw(pos);
        if (Search::Threads == 1)
            TT.store_eval(tte, value);
    }
    return value;
}

inline Value value_to_tt(Value v, int ply) {
    assert(v != VALUE_NONE);
    return is_win(v) ? Value(v + ply) : is_loss(v) ? Value(v - ply) : v;
}

inline Value value_from_tt(Value v, int ply, int rule50) {
    if (v == VALUE_NONE)
        return VALUE_NONE;
    if (is_win(v)) {
        if (VALUE_MATE - v > 99 - rule50)
            return VALUE_MATE_IN_MAX_PLY - 1;
        return Value(v - ply);
    }
    if (is_loss(v)) {
        if (VALUE_MATE + v > 99 - rule50)
            return VALUE_MATED_IN_MAX_PLY + 1;
        return Value(v + ply);
    }
    return v;
}

inline void update_pv(Move* pv, Move move, const Move* childPv) {
    *pv++ = move;
    if (childPv)
        while (*childPv != MOVE_NONE)
            *pv++ = *childPv++;
    *pv = MOVE_NONE;
}

inline Value draw_value(const Position& pos) {
    if (Search::Contempt == 0)
        return VALUE_DRAW;
    return pos.side_to_move() == worker.rootColor ? Value(-Search::Contempt)
                                                  : Value(Search::Contempt);
}

// ------------------------------------------------------ correction history

inline bool cont2_key(const Position& pos, const Stack* ss, Key& out) {
#ifdef S1B_CORRHIST
    (void) pos;
    const Stack* prev1 = ss - 1;
    const Stack* prev2 = ss - 2;
    if (prev1->currentMove == MOVE_NONE || prev1->currentMove == MOVE_NULL
        || prev1->movedPiece == NO_PIECE || prev2->currentMove == MOVE_NONE
        || prev2->currentMove == MOVE_NULL || prev2->movedPiece == NO_PIECE)
        return false;
    const uint64_t m1 = uint64_t(int(prev1->movedPiece) * 64 + int(to_sq(prev1->currentMove)));
    const uint64_t m2 = uint64_t(int(prev2->movedPiece) * 64 + int(to_sq(prev2->currentMove)));
    out               = (m1 * 0x9e3779b97f4a7c15ULL) ^ (m2 * 0xbf58476d1ce4e5b9ULL);
    return true;
#else
    const Stack* prev = ss - 2;
    if (prev->currentMove == MOVE_NONE || prev->currentMove == MOVE_NULL
        || prev->movedPiece == NO_PIECE)
        return false;
    out = pos.key()
        ^ (Key(int(prev->movedPiece) * 64 + int(to_sq(prev->currentMove))) * 0x9e3779b97f4a7c15ULL);
    return true;
#endif
}

#ifdef C4_CORRHIST_V3
inline bool cont4_key(const Stack* ss, Key& out) {
    const Stack* prev1 = ss - 1;
    const Stack* prev4 = ss - 4;
    if (prev1->currentMove == MOVE_NONE || prev1->currentMove == MOVE_NULL
        || prev1->movedPiece == NO_PIECE || prev4->currentMove == MOVE_NONE
        || prev4->currentMove == MOVE_NULL || prev4->movedPiece == NO_PIECE)
        return false;
    const uint64_t m1 = uint64_t(int(prev1->movedPiece) * 64 + int(to_sq(prev1->currentMove)));
    const uint64_t m4 = uint64_t(int(prev4->movedPiece) * 64 + int(to_sq(prev4->currentMove)));
    out               = (m1 * 0x9e3779b97f4a7c15ULL) ^ (m4 * 0x94d049bb133111ebULL);
    return true;
}
#endif

Value corrected_eval(const Position& pos, Stack* ss, Value raw) {
    ss->corrDelta = 0;
    if (raw == VALUE_NONE || is_decisive(raw))
        return raw;

    const Color us = pos.side_to_move();
#ifdef S1B_CORRHIST
    int64_t sum = 0;
#ifdef S1B_V2
    sum += 110LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    sum += 55LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    sum += 55LL * worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].v;
    sum += 75LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    sum += 75LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        sum += 50LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        sum += 30LL * worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].v;
#ifdef C4_CORRHIST_V3
    Key ck4 = 0;
    if (cont4_key(ss, ck4))
        sum += 40LL * worker.corrHistory.cont4[us][CorrectionHistory::index(ck4)].v;
#endif

    const int corr     = std::clamp(int(sum / (512LL * CORR_SCALE)), -400, 400);
#else
    sum += 100LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    sum += 55LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    sum += 55LL * worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].v;
    sum += 70LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    sum += 70LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        sum += 50LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;

    const int corr     = std::clamp(int(sum / (256LL * CORR_SCALE)), -250, 250);
#endif
    ss->corrDelta      = std::abs(corr);
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
#ifdef C4_OPTIMISM
    const int optPhase = std::min(popcount(pos.pieces()) - 2, 24);
    const int optBias  = (worker.optimism[us] * optPhase) / 24;
    return Value(std::clamp(dampened + corr + optBias,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#else
    return Value(std::clamp(dampened + corr,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#endif
#else
    int64_t sum = 0;
    int     w   = 0;

    sum += 3LL * worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].v;
    w += 3;
    sum += 2LL * worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].v;
    w += 2;
    sum += 2LL * worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].v;
    w += 2;
    sum += 2LL * worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].v;
    w += 2;

    Key ck = 0;
    if (cont2_key(pos, ss, ck)) {
        sum += 2LL * worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].v;
        w += 2;
    }

    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE) {
        sum += 2LL * worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].v;
        w += 2;
    }

    const int corr     = int((sum / w) * TP::CorrScale / (100 * CORR_SCALE));
    ss->corrDelta      = std::abs(corr);
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    return Value(std::clamp(dampened + corr,
                            int(VALUE_MATED_IN_MAX_PLY + 1),
                            int(VALUE_MATE_IN_MAX_PLY - 1)));
#endif
}

void update_correction(const Position& pos, const Stack* ss, Value raw, Value searched, int depth) {
    if (raw == VALUE_NONE || is_decisive(raw) || is_decisive(searched) || pos.rule50_count() >= 85)
        return;

    const Color us = pos.side_to_move();
#ifdef S1B_CORRHIST
#ifdef S1B_V2
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    const int diff     = int(searched) - dampened;
#else
    // Update against dampened+corrected residual so rule50 dampening never poisons winning endgames
    // and additive tables converge cleanly without over-shooting.
    const int diff = int(searched) - int(ss->staticEval);
#endif
    worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].update(diff, depth);
    worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].update(diff, depth);
    worker.corrHistory.major[us][CorrectionHistory::index(pos.major_piece_key())].update(diff, depth);
    worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].update(diff, depth);
    worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].update(diff, depth);
    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].update(diff, depth);
#ifdef S1B_V2
    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].update(diff, depth);
#endif
#ifdef C4_CORRHIST_V3
    Key ck4 = 0;
    if (cont4_key(ss, ck4))
        worker.corrHistory.cont4[us][CorrectionHistory::index(ck4)].update(diff, depth);
#endif
#else
#ifdef CADENZA_V2_SEARCH
#ifdef C4_RULE50
    const int r50      = std::min(pos.rule50_count(), 100);
    const int dampened = (r50 <= 50) ? (int(raw) * (200 - r50) / 200)
                                     : (int(raw) * ((100 - r50) * 3) / 200);
#else
    const int dampened = int(raw) * (200 - std::min(pos.rule50_count(), 100)) / 200;
#endif
    const int diff     = int(searched) - dampened;
#else
    const int diff = int(searched) - int(raw);
#endif

    worker.corrHistory.pawn[us][CorrectionHistory::index(pos.pawn_key())].update(diff, depth);
    worker.corrHistory.minor[us][CorrectionHistory::index(pos.minor_piece_key())].update(diff, depth);
    worker.corrHistory.nonPawn[us][WHITE][CorrectionHistory::index(pos.non_pawn_key(WHITE))].update(diff, depth);
    worker.corrHistory.nonPawn[us][BLACK][CorrectionHistory::index(pos.non_pawn_key(BLACK))].update(diff, depth);

    Key ck = 0;
    if (cont2_key(pos, ss, ck))
        worker.corrHistory.cont2[us][CorrectionHistory::index(ck)].update(diff, depth);

    const Stack* prev1 = ss - 1;
    if (prev1->currentMove != MOVE_NONE && prev1->currentMove != MOVE_NULL
        && prev1->movedPiece != NO_PIECE)
        worker.corrHistory.prevMove[us][prev1->movedPiece][to_sq(prev1->currentMove)].update(diff, depth);
#endif
}

// ------------------------------------------------------ history updates

void update_continuation_histories(const Stack* ss, Piece moved, Square to, int bonus) {
    for (int plyBack : {1, 2, 4, 6}) {
        const Stack* prev = ss - plyBack;
        if (prev->currentMove != MOVE_NONE && prev->currentMove != MOVE_NULL
            && prev->movedPiece != NO_PIECE) {
            const int w = (plyBack == 6) ? bonus / 2 : bonus;
            worker.continuationHistory(prev->movedPiece, to_sq(prev->currentMove))(moved, to)
                .update(w);
        }
    }
}

void update_quiet_stats(const Position&   pos,
                        const Stack*      ss,
                        Move              move,
                        const ThreatInfo& threats,
                        int               bonus) {
    const Color     us      = pos.side_to_move();
    const Piece     moved   = pos.moved_piece(move);
    const PieceType pt      = type_of(moved);
    const Square    from    = from_sq(move);
    const Square    to      = to_sq(move);
    const bool      fromThr = threats.threatened(pt, from);
    const bool      toThr   = threats.threatened(pt, to);

    worker.mainHistory(us, move, fromThr, toThr).update(bonus);
    worker.pawnHistory(pos.pawn_key(), moved, to).update(bonus);
#ifdef S1C_MOD
    if (ss->ply < LOW_PLY_HIST_PLIES)
        worker.lowPlyHistory(ss->ply, move).update(bonus);
#endif
    update_continuation_histories(ss, moved, to, bonus);
}

void update_all_stats(const Position&   pos,
                      Stack*            ss,
                      Move              bestMove,
                      const Move*       quiets,
                      int               quietCount,
                      const Move*       captures,
                      int               captureCount,
                      const ThreatInfo& threats,
                      int               depth) {
    const int bonus = history_bonus(depth);
    const int malus = -history_malus(depth);

    if (!pos.capture_stage(bestMove)) {
        if (ss->killers[0] != bestMove) {
            ss->killers[1] = ss->killers[0];
            ss->killers[0] = bestMove;
        }
        if ((ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL) {
            const Square prevSq = to_sq((ss - 1)->currentMove);
#ifdef S1A_BUGFIX
            if ((ss - 1)->movedPiece != NO_PIECE)
                worker.counterMoves((ss - 1)->movedPiece, prevSq) = bestMove;
#else
            worker.counterMoves(pos.piece_on(prevSq), prevSq) = bestMove;
#endif
        }

        update_quiet_stats(pos, ss, bestMove, threats, bonus);
        for (int i = 0; i < quietCount; ++i)
            update_quiet_stats(pos, ss, quiets[i], threats, malus);
    } else {
        worker.captureHistory(pos.moved_piece(bestMove), to_sq(bestMove),
                              pos.captured_piece_type(bestMove))
            .update(bonus);
    }

    for (int i = 0; i < captureCount; ++i)
        worker.captureHistory(pos.moved_piece(captures[i]), to_sq(captures[i]),
                              pos.captured_piece_type(captures[i]))
            .update(malus);
}

// ------------------------------------------------------ stopping & time

inline void check_time() {
    worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);
    if (Stopped.load(std::memory_order_relaxed))
        return;

    if (worker.threadIdx != 0)
        return;

#ifdef FORGE_EMBED_SPSA
    const uint64_t nodesNow = worker.nodes;
#else
    const uint64_t nodesNow = (Search::Threads > 1) ? total_nodes() : worker.nodes;
#endif
    if (Limits.nodes && nodesNow >= Limits.nodes) {
        Stopped.store(true, std::memory_order_relaxed);
        return;
    }

    if (Time.maximum() && !Pondering.load(std::memory_order_relaxed)
        && Time.elapsed() >= Time.maximum())
        Stopped.store(true, std::memory_order_relaxed);
}

inline void maybe_check_time() {
#ifdef C4_TM_SAFE
    const uint64_t mask = (Time.maximum() && Time.maximum() < 150) ? 511ULL : 1023ULL;
    if ((worker.nodes & mask) == 0)
        check_time();
#else
    if ((worker.nodes & 1023) == 0)
        check_time();
#endif
}

void wait_for_output_permission() {
    std::unique_lock<std::mutex> lock(OutputMutex);
    OutputReady.wait(lock, [] {
        return ExplicitStop || (!Pondering.load(std::memory_order_relaxed) && !Limits.infinite);
    });
}

// ------------------------------------------------------ quiescence search

template<NodeType nodeType>
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, int depth) {
    constexpr bool PvNode = (nodeType == PV);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || beta == alpha + 1);
    assert(depth <= 0);

    if (Stopped.load(std::memory_order_relaxed))
        return VALUE_ZERO;

    Move      pv[MAX_PLY + 1];
    StateInfo st;

    if (PvNode) {
        (ss + 1)->pv = pv;
        ss->pv[0]    = MOVE_NONE;
    }

    ss->inCheck = bool(pos.checkers());

    if (pos.is_draw(ss->ply)
        || (!ss->inCheck && !pos.non_pawn_material(pos.side_to_move()) && !has_legal_move(pos)))
        return draw_value(pos);
    if (ss->ply >= MAX_PLY)
        return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                           : eval_raw(pos);

    if (PvNode && worker.selDepth < ss->ply + 1)
        worker.selDepth = ss->ply + 1;

#ifdef S1A_BUGFIX
    const int ttDepth = DEPTH_QS;
#else
    const int ttDepth = (ss->inCheck || depth >= DEPTH_QS) ? DEPTH_QS : DEPTH_QS - 1;
#endif

    const Key      posKey  = tt_key(pos);
    bool           ttHit   = false;
    TTEntry        ttData{};
    TTEntry* const tte     = TT.probe(posKey, ttHit, ttData);
    const Value    ttValue = ttHit ? value_from_tt(ttData.value(), ss->ply, pos.rule50_count())
                                   : VALUE_NONE;
    const Move     ttMove  = ttHit ? ttData.move() : MOVE_NONE;
    const bool     pvHit   = ttHit && ttData.is_pv();

    if (!PvNode && ttHit && pos.rule50_count() < 90 && ttData.depth() >= ttDepth
        && ttValue != VALUE_NONE
        && (ttData.bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttValue;

    Value bestValue     = -VALUE_INFINITE;
    Value futilityBase  = -VALUE_INFINITE;
    Value rawStaticEval = VALUE_NONE;

    if (ss->inCheck) {
        ss->staticEval = VALUE_NONE;
    } else {
        if (ttHit) {
            rawStaticEval  = cached_static_eval(pos, tte, ttData);
            ss->staticEval = bestValue = corrected_eval(pos, ss, rawStaticEval);

            if (pos.rule50_count() < 90 && ttValue != VALUE_NONE
                && (ttData.bound() & (ttValue > bestValue ? BOUND_LOWER : BOUND_UPPER)))
                bestValue = ttValue;
        } else {
            rawStaticEval  = eval_raw(pos);
            ss->staticEval = bestValue = corrected_eval(pos, ss, rawStaticEval);
        }

        if (bestValue >= beta) {
            if (!ttHit)
                TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), false, BOUND_LOWER,
                        DEPTH_NONE, MOVE_NONE, rawStaticEval, TT.generation());
            return bestValue;
        }

        if (bestValue > alpha)
            alpha = bestValue;

#ifdef S1A_BUGFIX
        futilityBase = bestValue + 130;
#else
        futilityBase = bestValue + 45;
#endif
    }

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory,
                                        (ss - 2)->continuationHistory};
    MovePicker mp(pos, ttMove, &worker.mainHistory, &worker.captureHistory, contHist);

    Move bestMove = MOVE_NONE;
    Move move     = MOVE_NONE;
#ifdef C4_PRUNE_V2
    int  qsMoveCount = 0;
#endif

    while ((move = mp.next_move()) != MOVE_NONE) {
        assert(is_ok(move));
        if (!pos.legal(move))
            continue;
#ifdef C4_PRUNE_V2
        ++qsMoveCount;
        if (ss->inCheck && bestValue > VALUE_MATED_IN_MAX_PLY && qsMoveCount >= 2
            && !pos.capture_stage(move) && !pos.see_ge(move, 0))
            continue;
#endif

        const bool givesCheck = pos.gives_check(move);

        if (bestValue > VALUE_MATED_IN_MAX_PLY && !ss->inCheck
            && pos.non_pawn_material(pos.side_to_move())) {

            if (!givesCheck && type_of(move) != PROMOTION) {
#ifdef S1A_BUGFIX
                const Value victimVal =
                    type_of(move) == CASTLING ? VALUE_ZERO
                                              : SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                const Value futilityValue = futilityBase + victimVal;
#else
                const Value victimWide =
                    Value(SEE_PIECE_VALUE[pos.captured_piece_type(move)] / 4);
                const Value futilityValue = futilityBase + victimWide;
#endif

                if (futilityValue <= alpha) {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }

                if (futilityBase <= alpha && !pos.see_ge(move, 1)) {
                    bestValue = std::max(bestValue, futilityBase);
                    continue;
                }
            }

            // Skip losing captures in quiescence (SEE < 0).
            if (!pos.see_ge(move, 0))
                continue;
        }

        ss->currentMove         = move;
        ss->movedPiece          = pos.moved_piece(move);
        ss->continuationHistory = &worker.continuationHistory(ss->movedPiece, to_sq(move));

        TT.prefetch(pos.key_after(move));
        pos.do_move(move, st, givesCheck);
        worker.accum.push(pos);
        ++worker.nodes;

        maybe_check_time();

        const Value value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha, depth - 1);

        worker.accum.pop();
        pos.undo_move(move);

        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode)
                    update_pv(ss->pv, move, (ss + 1)->pv);
                if (value >= beta) {
                    ++ss->cutoffCnt;
                    if (pos.capture_stage(move))
                        worker.captureHistory(pos.moved_piece(move), to_sq(move),
                                              pos.captured_piece_type(move))
                            .update(history_bonus(1));
                    break;
                }
                alpha = value;
            }
        }
    }

    if (ss->inCheck && bestValue == -VALUE_INFINITE)
        return mated_in(ss->ply);

    TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), pvHit,
            bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, ttDepth, bestMove, rawStaticEval,
            TT.generation());

    return bestValue;
}

// ------------------------------------------------------ main PVS search

template<NodeType nodeType>
Value search(Position& pos, Stack* ss, Value alpha, Value beta, int depth, bool cutNode) {
    constexpr bool PvNode   = (nodeType != NonPV);
    constexpr bool rootNode = (nodeType == Root);

    if (depth <= 0)
        return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta, 0);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || beta == alpha + 1);
    assert(!(PvNode && cutNode));

    const Value alphaOriginal = alpha;
    const Value betaOriginal  = beta;

    Move      pv[MAX_PLY + 1];
    StateInfo st;
    Move      capturesSearched[32];
    Move      quietsSearched[64];

    const Color us           = pos.side_to_move();
    const Move  excludedMove = ss->excludedMove;

    ss->inCheck   = bool(pos.checkers());
    ss->moveCount = 0;
    ss->reduction = 0;

    if (!rootNode) {
        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (pos.is_draw(ss->ply))
            return draw_value(pos);
        if (ss->ply >= MAX_PLY)
            return ss->inCheck ? (!has_legal_move(pos) ? mated_in(ss->ply) : draw_value(pos))
                               : eval_raw(pos);

        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

    (ss + 1)->excludedMove = MOVE_NONE;
#ifdef S1A_BUGFIX
    (ss + 1)->killers[0] = (ss + 1)->killers[1] = MOVE_NONE;
#else
    (ss + 2)->killers[0] = (ss + 2)->killers[1] = MOVE_NONE;
#endif
    (ss + 2)->cutoffCnt  = 0;
    ss->doubleExtensions = (ss - 1)->doubleExtensions;

    if (PvNode && worker.selDepth < ss->ply + 1)
        worker.selDepth = ss->ply + 1;

    // --- 1. Transposition Table Probe ---
    const Key      posKey  = tt_key(pos);
    bool           ttHit   = false;
    TTEntry        ttData{};
    TTEntry* const tte     = TT.probe(posKey, ttHit, ttData);
    const Value    ttValue = ttHit ? value_from_tt(ttData.value(), ss->ply, pos.rule50_count())
                                   : VALUE_NONE;
    const Move     ttMove  = rootNode ? worker.rootMoves[worker.pvIdx].pv[0]
                                      : (ttHit ? ttData.move() : MOVE_NONE);

    if (!excludedMove)
        ss->ttPv = PvNode || (ttHit && ttData.is_pv());

    if (!PvNode && !excludedMove && ttHit && pos.rule50_count() < 90
        && ttData.depth() > depth - (ttValue <= beta) && ttValue != VALUE_NONE
        && (ttData.bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (ttMove != MOVE_NONE && ttValue >= beta && pos.pseudo_legal(ttMove)
            && !pos.capture_stage(ttMove)) {
            const ThreatInfo thr = compute_threats(pos);
            update_quiet_stats(pos, ss, ttMove, thr, history_bonus(depth));
        }
        return ttValue;
    }

    // --- 2. Static Evaluation & Correction History ---
    Value eval          = VALUE_NONE;
    Value rawStaticEval = VALUE_NONE;
    bool  improving     = false;

    if (ss->inCheck) {
        ss->staticEval = VALUE_NONE;
        goto moves_loop;
    }

    if (excludedMove) {
        eval = ss->staticEval;
    } else if (ttHit) {
        rawStaticEval  = cached_static_eval(pos, tte, ttData);
        eval = ss->staticEval = corrected_eval(pos, ss, rawStaticEval);

        if (!(rootNode && worker.restrictedRoot) && pos.rule50_count() < 90
            && ttValue != VALUE_NONE
            && (ttData.bound() & (ttValue > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = ttValue;
    } else {
        rawStaticEval  = eval_raw(pos);
        eval = ss->staticEval = corrected_eval(pos, ss, rawStaticEval);
        TT.save(tte, posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_NONE, MOVE_NONE,
                rawStaticEval, TT.generation());
    }

    improving = (ss - 2)->staticEval == VALUE_NONE
                  ? ((ss - 4)->staticEval == VALUE_NONE || ss->staticEval > (ss - 4)->staticEval)
                  : ss->staticEval > (ss - 2)->staticEval;

    if (!rootNode && !excludedMove && (ss - 1)->staticEval != VALUE_NONE) {
        const int evalSum = int(ss->staticEval) + int((ss - 1)->staticEval);
        if ((ss - 1)->reduction >= 3 && evalSum < -40)
            ++depth;
        else if (!PvNode && depth >= 2 && (ss - 1)->reduction >= 1 && evalSum > 110)
            --depth;
    }

    // Static-eval difference feeds the opponent's prior quiet move history.
    if (!excludedMove && (ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL
        && (ss - 1)->staticEval != VALUE_NONE && !pos.captured_piece()
        && type_of((ss - 1)->currentMove) != PROMOTION) {
#ifdef S1B_CORRHIST
        const int gain = -(int(ss->staticEval) + int((ss - 1)->staticEval)) + 30;
        worker.mainHistory(~us, (ss - 1)->currentMove, (ss - 1)->fromThr, (ss - 1)->toThr)
            .update(std::clamp(gain * 4, -800, 800));
#else
        const int gain = -(int(ss->staticEval) + int((ss - 1)->staticEval));
        worker.mainHistory(~us, (ss - 1)->currentMove, (ss - 1)->fromThr, (ss - 1)->toThr)
            .update(std::clamp(gain * TP::EvalHistMul, -800, 800));
#endif
    }

    // --- 3. Forward Pruning (Non-PV, not in check, not singular verification) ---
    if (!PvNode && !excludedMove) {
        // 3a. Razoring
        if (depth <= 3 && eval < alpha - TP::RazorBase - TP::RazorQuad * depth * depth) {
            const Value qv = qsearch<NonPV>(pos, ss, alpha - 1, alpha, 0);
            if (Stopped.load(std::memory_order_relaxed))
                return VALUE_ZERO;
            if (qv < alpha)
                return qv;
        }

        // 3b. Reverse Futility Pruning (RFP) — fail-medium return
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        const int rfpMargin = TP::RfpMargin * depth - TP::RfpImp * int(improving)
                            + (ss->corrDelta * TP::RfpCorrMul) / 64;
#else
        const int rfpMargin = TP::RfpMargin * depth - TP::RfpImp * int(improving);
#endif
#ifdef C4_SINGULAR_V2
        if (!ss->ttPv && depth <= 9 && eval >= beta && !is_decisive(eval) && !is_loss(beta)
            && eval - rfpMargin >= beta)
            return Value((eval + beta) / 2);
#else
        if (!ss->ttPv && depth <= 8 && eval >= beta && !is_decisive(eval) && !is_loss(beta)
            && eval - rfpMargin >= beta)
            return Value((eval + beta) / 2);
#endif

        // 3c. Null Move Pruning (NMP)
        if ((ss - 1)->currentMove != MOVE_NULL && eval >= beta
            && ss->staticEval >= beta - TP::NmpSeMul * depth + TP::NmpSeBase && pos.non_pawn_material(us)
            && ss->ply >= worker.nmpMinPly && !is_loss(beta)
#ifdef C4_PRUNE_V2
            && !(ttHit && (ttData.bound() & BOUND_UPPER) && ttValue != VALUE_NONE
                 && ttValue < beta && ttData.depth() >= depth - 4)
#endif
        ) {

#ifdef S1A_BUGFIX
#ifdef S1A_TUNE
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / TP::NmpEvalDiv, 3);
#else
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / 170, 3);
#endif
#else
            const int R = 4 + depth / 3 + std::min(int(eval - beta) / TP::NmpEvalDiv, 5);
#endif

            ss->currentMove         = MOVE_NULL;
            ss->movedPiece          = NO_PIECE;
            ss->continuationHistory = &worker.sentinelContinuation;

            pos.do_null_move(st);
            TT.prefetch(tt_key(pos));
            Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, !cutNode);
            pos.undo_null_move();

            if (Stopped.load(std::memory_order_relaxed))
                return VALUE_ZERO;

            if (nullValue >= beta) {
                if (is_win(nullValue))
                    nullValue = beta;

                if (worker.nmpMinPly || depth < 14)
                    return nullValue;

#ifdef S1A_BUGFIX
                const int verifDepth = std::max(1, depth - R);
                worker.nmpMinPly     = ss->ply + std::max(1, 3 * verifDepth / 4);
                const Value v        = search<NonPV>(pos, ss, beta - 1, beta, verifDepth, false);
#else
                worker.nmpMinPly = ss->ply + 3 * (depth - R) / 4;
                const Value v    = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);
#endif
                worker.nmpMinPly = 0;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;
                if (v >= beta)
                    return nullValue;
            }
        }

        // 3d. ProbCut
#ifdef S1A_BUGFIX
#ifdef S1A_TUNE
        const Value probCutBeta = Value(beta + TP::ProbcutMargin - TP::ProbcutImp * int(improving));
#else
        const Value probCutBeta = Value(beta + 150 - TP::ProbcutImp * int(improving));
#endif
#else
        const Value probCutBeta = Value(beta + TP::ProbcutMargin - TP::ProbcutImp * int(improving));
#endif
        if (depth >= 5 && !is_decisive(beta)
            && !(ttHit && ttData.depth() >= depth - 3 && ttValue != VALUE_NONE
                 && ttValue < probCutBeta)) {

#ifdef S1A_BUGFIX
            const int  seeThreshold = std::max(0, int(probCutBeta - ss->staticEval));
#else
            const int  seeThreshold = 4 * int(probCutBeta - ss->staticEval);
#endif
            MovePicker pcPicker(pos, ttMove, seeThreshold, &worker.captureHistory);

            Move pcMove = MOVE_NONE;
            while ((pcMove = pcPicker.next_move()) != MOVE_NONE) {
                if (!pos.legal(pcMove))
                    continue;

                ss->currentMove = pcMove;
                ss->movedPiece  = pos.moved_piece(pcMove);
                ss->continuationHistory =
                    &worker.continuationHistory(ss->movedPiece, to_sq(pcMove));

                TT.prefetch(pos.key_after(pcMove));
                pos.do_move(pcMove, st);
                worker.accum.push(pos);
                ++worker.nodes;
                maybe_check_time();

                Value v = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, 0);
                if (v >= probCutBeta)
                    v = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, depth - 4,
                                       !cutNode);

                worker.accum.pop();
                pos.undo_move(pcMove);

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (v >= probCutBeta) {
#ifdef C4_PRUNE_V2
                    worker.captureHistory(ss->movedPiece, to_sq(pcMove),
                                          pos.captured_piece_type(pcMove))
                        .update(history_bonus(depth));
#endif
                    TT.save(tte, posKey, value_to_tt(v, ss->ply), ss->ttPv, BOUND_LOWER, depth - 3,
                            pcMove, rawStaticEval, TT.generation());
                    return v;
                }
            }
        }
    }

    // --- 4. Two-Stage Internal Iterative Reduction (IIR) ---
    if (!ttMove && !excludedMove) {
        if (depth >= 4 && (PvNode || cutNode))
            --depth;
        if (depth >= 8 && cutNode)
            --depth;
    }

moves_loop:

    const PieceToHistory* contHist[] = {
        (ss - 1)->continuationHistory, (ss - 2)->continuationHistory,
        (ss - 3)->continuationHistory, (ss - 4)->continuationHistory,
        (ss - 5)->continuationHistory, (ss - 6)->continuationHistory};

    Move countermove = MOVE_NONE;
    if ((ss - 1)->currentMove != MOVE_NONE && (ss - 1)->currentMove != MOVE_NULL) {
        const Square prevSq = to_sq((ss - 1)->currentMove);
#ifdef S1A_BUGFIX
        if ((ss - 1)->movedPiece != NO_PIECE)
            countermove = worker.counterMoves((ss - 1)->movedPiece, prevSq);
#else
        countermove = worker.counterMoves(pos.piece_on(prevSq), prevSq);
#endif
    }

    ThreatInfo threats{};
    bool       threatsReady = false;
    auto       ensure_threats = [&]() -> const ThreatInfo& {
        if (!threatsReady) {
            threats      = compute_threats(pos);
            threatsReady = true;
        }
        return threats;
    };
    const Key  pawnKey = pos.pawn_key();

    MovePicker mp(pos, ttMove, depth, &worker.mainHistory, &worker.pawnHistory,
                  &worker.captureHistory, contHist, ss->killers, countermove,
                  &threats, &threatsReady
#ifdef S1C_MOD
                  , &worker.lowPlyHistory, ss->ply
#endif
    );

    Value bestValue        = -VALUE_INFINITE;
    Move  bestMove         = MOVE_NONE;
    int   moveCount        = 0;
    int   captureCount     = 0;
    int   quietCount       = 0;
    bool  moveCountPruning = false;

    const bool ttCapture = ttMove != MOVE_NONE && pos.pseudo_legal(ttMove)
                        && pos.capture_stage(ttMove);

    Move move = MOVE_NONE;
    while ((move = mp.next_move(moveCountPruning)) != MOVE_NONE) {
        assert(is_ok(move));

        if (move == excludedMove)
            continue;

        if (rootNode
            && std::find(worker.rootMoves.begin() + worker.pvIdx, worker.rootMoves.end(), move)
                   == worker.rootMoves.end())
            continue;

        if (!rootNode && !pos.legal(move))
            continue;

        ss->moveCount = ++moveCount;

        const bool      givesCheck = pos.gives_check(move);
        const bool      capture    = pos.capture_stage(move);
        const Piece     movedPiece = pos.moved_piece(move);
        const PieceType pt         = type_of(movedPiece);
        const Square    from       = from_sq(move);
        const Square    to         = to_sq(move);

        int  quietHist = 0;
        int  capHist   = 0;
        bool fromThr   = false;
        bool toThr     = false;
        if (!capture) {
            const ThreatInfo& thr = ensure_threats();
            fromThr   = thr.threatened(pt, from);
            toThr     = thr.threatened(pt, to);
            quietHist = worker.mainHistory(us, move, fromThr, toThr)
                      + worker.pawnHistory(pawnKey, movedPiece, to)
                      + (*contHist[0])(movedPiece, to)
                      + (*contHist[1])(movedPiece, to)
                      + (*contHist[3])(movedPiece, to) / 2
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
                      + (*contHist[5])(movedPiece, to) / 2
#endif
#ifdef S1C_MOD
                      + (ss->ply < LOW_PLY_HIST_PLIES ? worker.lowPlyHistory(ss->ply, move) : 0)
#endif
                      ;
        } else {
            capHist = worker.captureHistory(movedPiece, to, pos.captured_piece_type(move));
        }

        // --- 5. Smooth 1024-Scaled Late Move Reduction (separate quiet/noisy tables) ---
        int r1024 = LMR[int(capture)][std::min(depth, 63)][std::min(moveCount, 63)];
        r1024 -= int(PvNode) * 1024;
        r1024 -= int(ss->ttPv) * TP::LmrTtPv;
#ifdef C4_LMR_V2
        if (ss->ttPv && ttHit && ttValue != VALUE_NONE && ttValue <= alpha)
            r1024 += 1024;
        if (!ttMove && !PvNode)
            r1024 += 512;
#endif
        r1024 += int(!improving) * TP::LmrNotImp;
        r1024 += int(!PvNode && cutNode) * (capture ? TP::LmrCutNoisy : TP::LmrCutQuiet);
        r1024 += int(!capture && ttCapture) * TP::LmrTtCap;
        r1024 -= int(givesCheck) * 640;
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        r1024 -= std::min((ss->corrDelta * TP::LmrCorrMul) / 16, 1024);
#endif
        if ((ss + 1)->cutoffCnt > 3)
            r1024 += TP::LmrCutoff;
        if (move == ss->killers[0] || move == ss->killers[1] || move == countermove)
            r1024 -= 512;
        if (!capture) {
            if (fromThr && !toThr)
                r1024 -= 512;
            else if (!fromThr && toThr)
                r1024 += 512;
            r1024 -= std::clamp(quietHist * 1024 / TP::LmrHistDiv, -2560, 2560);
        } else {
            r1024 -= std::clamp(capHist * 1024 / 10000, -1536, 1536);
        }

#ifdef S1A_BUGFIX
        const int r            = (r1024 >= 0) ? (r1024 / 1024) : -((-r1024) / 1024);
#else
        const int r            = std::max(0, r1024 / 1024);
#endif
        const int newDepthBase = depth - 1;
        const int lmrDepth     = std::max(newDepthBase - std::max(0, r), 0);

        // --- 6. Move-Loop Pruning (Non-root, non-losing) ---
        if (!rootNode && pos.non_pawn_material(us) && bestValue > VALUE_MATED_IN_MAX_PLY) {
            const int lmpLimit = (3 + depth * depth) / (2 - int(improving));
            moveCountPruning   = (moveCount >= lmpLimit);

#ifdef S1A_BUGFIX
            if (capture) {
                // Capture futility pruning at shallow lmrDepth (non-checking captures only).
                if (!ss->inCheck && !givesCheck && type_of(move) != PROMOTION && lmrDepth <= 6) {
                    const Value victimVal = SEE_PIECE_VALUE[pos.captured_piece_type(move)];
                    if (ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth + victimVal
                        <= alpha)
                        continue;
                }

                // Capture-history-adjusted SEE pruning (capped depth & non-PV).
#ifdef S1A_TUNE
                if (!PvNode && depth <= 8
                    && !pos.see_ge(move, -TP::SeeNoisyMul * depth - capHist / 48))
                    continue;
#else
                if (!PvNode && depth <= 8 && !pos.see_ge(move, -100 * depth - capHist / 48))
                    continue;
#endif
            } else if (!givesCheck) {
                // History pruning.
                if (lmrDepth <= 5 && quietHist < -TP::HistPruneMul * depth)
                    continue;

                // Futility pruning.
#ifdef C4_CORRHIST_V3
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth + ss->corrDelta / 6
                           <= alpha)
                    continue;
#else
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth <= alpha)
                    continue;
#endif

                // Quiet SEE pruning (capped depth & non-PV).
                if (!PvNode && lmrDepth <= 8
                    && !pos.see_ge(move, -TP::SeeQuietMul * lmrDepth * lmrDepth))
                    continue;
            }
#else
            if (capture || givesCheck) {
                // Capture futility pruning at shallow lmrDepth (non-checking captures only).
                if (!ss->inCheck && !givesCheck && capture && type_of(move) != PROMOTION
                    && lmrDepth <= 6) {
                    const Value victimWide =
                        Value(SEE_PIECE_VALUE[pos.captured_piece_type(move)] / 4);
                    if (ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth + victimWide <= alpha)
                        continue;
                }

                // Capture-history-adjusted SEE pruning.
                if (!pos.see_ge(move, -TP::SeeNoisyMul * depth - capHist / 48))
                    continue;
            } else {
                // History pruning.
                if (lmrDepth <= 5 && quietHist < -TP::HistPruneMul * depth)
                    continue;

                // Futility pruning.
#ifdef C4_CORRHIST_V3
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth + ss->corrDelta / 6
                           <= alpha)
                    continue;
#else
                if (!ss->inCheck && lmrDepth <= 10
                    && ss->staticEval + TP::FutBase + TP::FutMul * lmrDepth <= alpha)
                    continue;
#endif

                // Quiet SEE pruning.
                if (!pos.see_ge(move, -TP::SeeQuietMul * lmrDepth * lmrDepth))
                    continue;
            }
#endif
        }

        // --- 7. Extensions (Singular, Double, Negative, Safe Checks, 7th-Rank Pawns) ---
        int extension        = 0;
        ss->doubleExtensions = (ss - 1)->doubleExtensions;

        if (ss->ply < worker.rootDepth * 2) {
            if (!rootNode && depth >= 5 && move == ttMove && !excludedMove && ttHit
                && !is_decisive(ttValue) && (ttData.bound() & BOUND_LOWER)
                && ttData.depth() >= depth - 3) {

                const Value singularBeta  = Value(ttValue - (TP::SeBetaMul * depth) / 16);
                const int   singularDepth = (depth - 1) / 2;

                ss->excludedMove = move;
                const Value sv =
                    search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
                ss->excludedMove = MOVE_NONE;

                if (Stopped.load(std::memory_order_relaxed))
                    return VALUE_ZERO;

                if (sv < singularBeta) {
                    extension = 1;
                    if (!PvNode && sv < singularBeta - TP::SeDoubleMargin && ss->doubleExtensions < 10) {
                        extension = 2;
                        ++ss->doubleExtensions;
#ifdef C4_SINGULAR_V2
                        if (!capture && sv < singularBeta - 220)
                            extension = 3;
#endif
                    }
                } else if (singularBeta >= beta) {
                    return singularBeta;
                } else if (ttValue >= beta) {
                    extension = -2;
                } else if (cutNode) {
                    extension = -1;
#ifdef C4_SINGULAR_V2
                } else if (ttValue <= alpha) {
                    extension = -1;
#endif
                }
            } else if ((givesCheck && depth >= 6 && pos.see_ge(move, 0))
                       || (pt == PAWN && relative_rank(us, to) == RANK_7 && pos.see_ge(move, 0))) {
                extension = 1;
            }
        }

        const int newDepth = newDepthBase + extension;

        ss->currentMove         = move;
        ss->movedPiece          = movedPiece;
        ss->fromThr             = fromThr;
        ss->toThr               = toThr;
        ss->continuationHistory = &worker.continuationHistory(movedPiece, to);

        TT.prefetch(pos.key_after(move));
        const uint64_t nodesBeforeMove = worker.nodes;
        pos.do_move(move, st, givesCheck);
        worker.accum.push(pos);
        ++worker.nodes;

        maybe_check_time();

        // --- 8. PVS + LMR + Hindsight Deeper/Shallower Re-Search ---
        Value value = VALUE_ZERO;

#ifdef S1A_BUGFIX
        if (depth >= 2 && moveCount > 1 + int(rootNode) && r > 0) {
            const int d   = std::clamp(newDepth - r, 1, newDepth);
            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            if (value > alpha && d < newDepth) {
                const bool doDeeper    = value > (bestValue + 24 + 2 * newDepth);
                const bool doShallower = value < (bestValue + newDepth);
                const int  reDepth     = std::max(1, newDepth + int(doDeeper) - int(doShallower));

                if (reDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, reDepth, !cutNode);

                if (!capture && !Stopped.load(std::memory_order_relaxed)
                    && (value <= alpha || value >= beta)) {
                    const int b = history_bonus(newDepth) / 2;
                    update_continuation_histories(ss, movedPiece, to, value >= beta ? b : -b);
                }
            }
        } else if (!PvNode || moveCount > 1) {
            const int d = (depth >= 2 && moveCount > 1 + int(rootNode) && r < 0)
                            ? std::min(newDepth + 1, MAX_PLY - 1)
                            : newDepth;
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, !cutNode);
        }
#else
        if (depth >= 2 && moveCount > 1 + int(rootNode)) {
            const int d = std::clamp(newDepth - r, 1, newDepth + 1);
            value       = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);

            if (value > alpha && d < newDepth) {
                const bool doDeeper    = value > (bestValue + 24 + 2 * newDepth);
                const bool doShallower = value < (bestValue + newDepth);
                const int  reDepth     = std::max(1, newDepth + int(doDeeper) - int(doShallower));

                if (reDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, reDepth, !cutNode);

                if (!capture && !Stopped.load(std::memory_order_relaxed)
                    && (value <= alpha || value >= beta)) {
                    const int b = history_bonus(newDepth) / 2;
                    update_continuation_histories(ss, movedPiece, to, value >= beta ? b : -b);
                }
            }
        } else if (!PvNode || moveCount > 1) {
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);
        }
#endif

        if (PvNode && (moveCount == 1 || value > alpha)) {
            (ss + 1)->pv    = pv;
            (ss + 1)->pv[0] = MOVE_NONE;
            value           = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);
        }

        worker.accum.pop();
        pos.undo_move(move);

        if (Stopped.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (rootNode) {
            RootMove& rm = *std::find(worker.rootMoves.begin(), worker.rootMoves.end(), move);
            rm.effortNodes += worker.nodes - nodesBeforeMove;

            if (moveCount == 1 || value > alpha) {
                rm.score = rm.uciScore = value;
                rm.selDepth            = worker.selDepth;
                rm.pv.resize(1);
                for (Move* m = (ss + 1)->pv; m && *m != MOVE_NONE; ++m)
                    rm.pv.push_back(*m);
            } else {
                rm.score = -VALUE_INFINITE;
            }
        }

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode && !rootNode)
                    update_pv(ss->pv, move, (ss + 1)->pv);
                if (value >= beta) {
                    ++ss->cutoffCnt;
                    break;
                }
                alpha = value;
            }
        }

        if (move != bestMove) {
            if (capture && captureCount < 32)
                capturesSearched[captureCount++] = move;
            else if (!capture && quietCount < 64)
                quietsSearched[quietCount++] = move;
        }
    }

    // --- 9. Terminal & Statistics Updates ---
    if (moveCount == 0) {
        bestValue = excludedMove ? alpha : (ss->inCheck ? mated_in(ss->ply) : draw_value(pos));
    } else if (bestMove != MOVE_NONE) {
#if defined(CADENZA_V2_SEARCH) || defined(S1B_CORRHIST)
        const int statDepth =
            (bestValue >= beta
             && ((!ss->inCheck && ss->staticEval != VALUE_NONE && ss->staticEval <= alphaOriginal)
#ifdef C4_LMR_V2
                 || bestValue > beta + 100
#endif
                 ))
                ? (depth + 1)
                : depth;
        const ThreatInfo& thrForStats = !pos.capture_stage(bestMove) ? ensure_threats() : threats;
        update_all_stats(pos, ss, bestMove, quietsSearched, quietCount, capturesSearched,
                         captureCount, thrForStats, statDepth);
#else
        update_all_stats(pos, ss, bestMove, quietsSearched, quietCount, capturesSearched,
                         captureCount, threats, depth);
#endif
    } else if (depth >= 3 && (ss - 1)->currentMove != MOVE_NONE
               && (ss - 1)->currentMove != MOVE_NULL && !pos.captured_piece()) {
        // Prior move led to an all-node fail-low: reward opponent's previous quiet move slightly.
        const Stack* prev1 = ss - 1;
        if (prev1->movedPiece != NO_PIECE) {
            update_continuation_histories(ss - 1, prev1->movedPiece, to_sq(prev1->currentMove),
                                          history_bonus(depth) / 2);
#ifdef C4_LMR_V2
            worker.mainHistory(~us, prev1->currentMove, prev1->fromThr, prev1->toThr)
                .update(history_bonus(depth) / 3);
#endif
        }
    }

#ifdef S1B_CORRHIST
    if (!(rootNode && worker.restrictedRoot) && !excludedMove && !ss->inCheck && depth >= 1
        && rawStaticEval != VALUE_NONE && ss->staticEval != VALUE_NONE
        && (bestMove == MOVE_NONE || !pos.capture_stage(bestMove))) {
        const bool informative =
            bestValue >= betaOriginal ? bestValue > ss->staticEval
                                      : (bestValue <= alphaOriginal ? bestValue < ss->staticEval
                                                                    : true);
        if (informative)
            update_correction(pos, ss, rawStaticEval, bestValue, depth);
    }
#else
    if (!(rootNode && worker.restrictedRoot) && !excludedMove && !ss->inCheck && depth >= 2
        && rawStaticEval != VALUE_NONE
        && (bestMove == MOVE_NONE || !pos.capture_stage(bestMove))) {
        const bool informative =
            bestValue >= betaOriginal ? bestValue > rawStaticEval
                                      : (bestValue <= alphaOriginal ? bestValue < rawStaticEval
                                                                    : true);
        if (informative)
            update_correction(pos, ss, rawStaticEval, bestValue, depth);
    }
#endif

    if (!excludedMove && !(rootNode && (worker.pvIdx || worker.restrictedRoot))) {
        const Bound bound = bestValue >= beta    ? BOUND_LOWER
                          : (PvNode && bestMove) ? BOUND_EXACT
                                                 : BOUND_UPPER;
        TT.save(tte, posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, bound, depth, bestMove,
                rawStaticEval, TT.generation());
    }

    assert(bestValue > -VALUE_INFINITE && bestValue < VALUE_INFINITE);
    return bestValue;
}

// ------------------------------------------------------ iterative deepening

std::string format_pv_line(const RootMove& rm, int depth, TimePoint elapsed, int pvIdx) {
#ifdef FORGE_EMBED_SPSA
    const uint64_t reportedNodes = worker.nodes;
#else
    const uint64_t reportedNodes = (Search::Threads > 1) ? total_nodes() : worker.nodes;
#endif
    std::ostringstream ss;
    ss << "info depth " << depth << " seldepth " << rm.selDepth << " multipv " << (pvIdx + 1)
       << " score " << UCI::value(rm.uciScore) << " nodes " << reportedNodes << " nps "
       << (reportedNodes * 1000 / std::max<TimePoint>(elapsed, 1)) << " hashfull " << TT.hashfull()
       << " time " << elapsed << " pv";
    for (Move m : rm.pv)
        ss << ' ' << UCI::move(m);
    return ss.str();
}

#ifndef FORGE_EMBED_SPSA
Worker* select_best_worker() {
    Worker* best = Workers[0].get();
    if (Workers.size() <= 1 || best->completedRootMoves.empty())
        return best;

    Value minScore = VALUE_INFINITE;
    for (const auto& w : Workers) {
        if (w && w->completedDepth > 0 && !w->completedRootMoves.empty())
            minScore = std::min(minScore, w->completedRootMoves[0].score);
    }
    if (minScore == VALUE_INFINITE)
        return best;

    auto vote_for = [&](Move m) {
        int64_t v = 0;
        for (const auto& w : Workers) {
            if (!w || w->completedDepth <= 0 || w->completedRootMoves.empty())
                continue;
            if (w->completedRootMoves[0].pv[0] == m)
                v += int64_t(w->completedRootMoves[0].score - minScore + 14) * w->completedDepth;
        }
        return v;
    };

    for (size_t i = 1; i < Workers.size(); ++i) {
        Worker* cand = Workers[i].get();
        if (!cand || cand->completedDepth <= 0 || cand->completedRootMoves.empty())
            continue;

        const Value bestScore = best->completedRootMoves[0].score;
        const Value candScore = cand->completedRootMoves[0].score;

        if (is_win(bestScore)) {
            if (candScore > bestScore)
                best = cand;
        } else if (is_win(candScore)) {
            best = cand;
        } else if (is_loss(bestScore)) {
            if (candScore > bestScore)
                best = cand;
        } else if (!is_loss(candScore)) {
            const int64_t bestVote = vote_for(best->completedRootMoves[0].pv[0]);
            const int64_t candVote = vote_for(cand->completedRootMoves[0].pv[0]);
            if (candVote > bestVote
                || (candVote == bestVote && cand->completedDepth > best->completedDepth)
                || (candVote == bestVote && cand->completedDepth == best->completedDepth
                    && candScore > bestScore))
                best = cand;
        }
    }
    return best;
}
#endif

void iterative_deepening(Position* pos) {
    const bool isMain = (worker.threadIdx == 0);
    if (worker.rootMoves.empty()) {
        if (isMain && !worker.silent) {
            std::cout << "info depth 0 score "
                      << UCI::value(pos->checkers() ? -VALUE_MATE : VALUE_DRAW) << std::endl;
            wait_for_output_permission();
            std::cout << "bestmove 0000" << std::endl;
        }
        return;
    }

    worker.accum.set_weights(&NNUEv2::weights());
    worker.accum.reset(*pos);
    worker.rootColor = pos->side_to_move();

    Stack  stack[MAX_PLY + 12] = {};
    Stack* ss                  = stack + 8;
    Move   pv[MAX_PLY + 1];

    for (int i = 1; i <= 8; ++i) {
        (ss - i)->continuationHistory = &worker.sentinelContinuation;
        (ss - i)->staticEval          = VALUE_NONE;
        (ss - i)->currentMove         = MOVE_NONE;
        (ss - i)->movedPiece          = NO_PIECE;
    }
    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;
    ss->pv = pv;

    Value          bestValue         = -VALUE_INFINITE;
    Value          previousBest      = VALUE_NONE;
    Move           lastBestMove      = MOVE_NONE;
    int            lastBestMoveDepth = 0;
#ifdef CADENZA_V2_TM
    Value          lastMateScore     = VALUE_NONE;
    int            mateStreak        = 0;
#endif
    Value          scoreHistory[3]   = {VALUE_NONE, VALUE_NONE, VALUE_NONE};
    int            scoreHistoryCount = 0;
    int            scoreHistoryNext  = 0;
    worker.completedRootMoves.clear();
    const RootMove legalFallback     = worker.rootMoves.front();

    const int multiPV = std::min<int>(std::max(1, Search::MultiPV), int(worker.rootMoves.size()));

    static constexpr int SkipSize[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static constexpr int SkipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

    while (++worker.rootDepth < MAX_PLY && !Stopped.load(std::memory_order_relaxed)
           && !(Limits.depth && worker.rootDepth > Limits.depth)) {

        // Lazy SMP depth diversity for helper threads (main thread stays strictly unmodified).
        if (!isMain && worker.rootDepth > 1) {
            const int idx = (worker.threadIdx - 1) % 20;
            if (((worker.rootDepth + SkipPhase[idx]) / SkipSize[idx]) % 2 == 0)
                continue;
        }

        const TimePoint iterationStartTime  = Time.elapsed();
        const uint64_t  iterationStartNodes = worker.nodes;

        for (RootMove& rm : worker.rootMoves) {
            rm.previousScore = rm.score;
            rm.effortNodes   = 0;
        }

        for (worker.pvIdx = 0;
             worker.pvIdx < multiPV && !Stopped.load(std::memory_order_relaxed); ++worker.pvIdx) {

            worker.selDepth = 0;

            Value delta = Value(TP::AspDelta + (isMain ? 0 : (worker.threadIdx & 3) * 2));
            Value alpha = -VALUE_INFINITE;
            Value beta  = VALUE_INFINITE;

            if (worker.rootDepth >= 4) {
                const Value prev = worker.rootMoves[worker.pvIdx].previousScore;
                delta            = Value(TP::AspDelta + std::abs(prev) / 64
                                         + (isMain ? 0 : (worker.threadIdx & 3) * 2));
                alpha            = std::max(Value(prev - delta), -VALUE_INFINITE);
                beta             = std::min(Value(prev + delta), VALUE_INFINITE);
            }

            int failHighCount = 0;

            while (true) {
#ifdef S1A_BUGFIX
                const int adjustedDepth =
                    std::max(1, worker.rootDepth - std::min(failHighCount, 3));
#else
                const int adjustedDepth = std::max(1, worker.rootDepth - failHighCount);
#endif
                bestValue = search<Root>(*pos, ss, alpha, beta, adjustedDepth, false);

                std::stable_sort(worker.rootMoves.begin() + worker.pvIdx, worker.rootMoves.end());

                if (Stopped.load(std::memory_order_relaxed))
                    break;

                if (bestValue <= alpha) {
                    beta          = Value((alpha + beta) / 2);
                    alpha         = std::max(Value(bestValue - delta), -VALUE_INFINITE);
                    failHighCount = 0;
#ifdef S1A_BUGFIX
                    if (delta > 500 || is_decisive(bestValue))
                        alpha = -VALUE_INFINITE;
#endif
                } else if (bestValue >= beta) {
                    beta = std::min(Value(bestValue + delta), VALUE_INFINITE);
#ifdef S1A_BUGFIX
                    if (!is_decisive(bestValue))
                        ++failHighCount;
                    if (delta > 500 || is_decisive(bestValue))
                        beta = VALUE_INFINITE;
#else
                    ++failHighCount;
#endif
                } else {
                    break;
                }

                delta = Value(delta + delta / 3);
            }

            std::stable_sort(worker.rootMoves.begin(), worker.rootMoves.begin() + worker.pvIdx + 1);
        }

        worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);

        if (!Stopped.load(std::memory_order_relaxed)) {
            worker.completedDepth     = worker.rootDepth;
            worker.completedRootMoves = worker.rootMoves;

            if (isMain && !worker.silent)
                for (int i = 0; i < multiPV; ++i)
                    std::cout << format_pv_line(worker.rootMoves[i], worker.rootDepth,
                                                Time.elapsed(), i)
                              << std::endl;
        } else if (multiPV == 1 && !worker.completedRootMoves.empty() && !worker.rootMoves.empty()
                   && worker.rootMoves[0].score > -VALUE_INFINITE
                   && worker.rootMoves[0].pv[0] != worker.completedRootMoves[0].pv[0]
                   && worker.rootMoves[0].score > worker.completedRootMoves[0].score) {
            // Preserve a strictly better move discovered before hard timeout.
            worker.completedRootMoves[0] = worker.rootMoves[0];
        }

        if (!isMain)
            continue;

#ifdef S1A_BUGFIX
        const Move prevBestMoveForMate = lastBestMove;
#endif
        if (worker.rootMoves[0].pv[0] != lastBestMove) {
            lastBestMove      = worker.rootMoves[0].pv[0];
            lastBestMoveDepth = worker.rootDepth;
        }

        if (Limits.mate && bestValue >= VALUE_MATE_IN_MAX_PLY
            && VALUE_MATE - bestValue <= 2 * Limits.mate)
            break;

#ifdef CADENZA_V2_TM
        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)
            && !Pondering.load(std::memory_order_relaxed)) {
            // Instant exit on a single legal move (just enough depth to populate TT/eval).
            if (worker.rootMoves.size() == 1 && worker.rootDepth >= 4)
                break;

            // Stop early on confirmed forced mates instead of burning 4-6s/move on M13..M7.
            const Value topScore = worker.rootMoves[0].score;
            if (!Limits.mate && multiPV == 1 && is_decisive(topScore) && worker.rootDepth >= 6) {
#ifdef S1A_BUGFIX
                if (topScore == lastMateScore && worker.rootMoves[0].pv[0] == prevBestMoveForMate)
#else
                if (topScore == lastMateScore && worker.rootMoves[0].pv[0] == lastBestMove)
#endif
                    ++mateStreak;
                else {
                    lastMateScore = topScore;
                    mateStreak    = 1;
                }
                if (mateStreak >= 2)
                    break;
            } else {
                mateStreak    = 0;
                lastMateScore = VALUE_NONE;
            }
        }
#endif

        if (Time.optimum() && !Stopped.load(std::memory_order_relaxed)) {
            const TimePoint elapsed       = Time.elapsed();
            const TimePoint lastIteration = elapsed - iterationStartTime;
            TimePoint       target        = Time.optimum();

            if (AdaptiveTime && multiPV == 1) {
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
#ifdef S1D_TM
                const double stabMin = 0.52;
                const double stabMax = 1.32;
                const double stabilityFactor =
                    stableFor == 0 ? stabMax
                  : stableFor == 1 ? (1.0 + (stabMax - 1.0) * 0.45)
                  : stableFor <= 3 ? 1.00
                  : stableFor <= 5 ? (1.0 - (1.0 - stabMin) * 0.55)
                                   : stabMin;
#elif defined(CADENZA_V2_TM)
                const double stabMin = double(TP::TmStabMin) / 100.0;
                const double stabMax = double(TP::TmStabMax) / 100.0;
                const double stabilityFactor =
                    stableFor == 0 ? stabMax
                  : stableFor == 1 ? (1.0 + (stabMax - 1.0) * 0.45)
                  : stableFor <= 3 ? 1.00
                  : stableFor <= 5 ? (1.0 - (1.0 - stabMin) * 0.55)
                                   : stabMin;
#else
                const double stabilityFactor = stableFor == 0 ? 1.30
                                             : stableFor == 1 ? 1.10
                                             : stableFor <= 3 ? 1.00
                                             : stableFor <= 5 ? 0.80
                                                              : 0.65;
#endif

                double scoreFactor = 1.0;
                if (scoreHistoryCount) {
                    int scoreSum = 0;
                    for (int i = 0; i < scoreHistoryCount; ++i)
                        scoreSum += int(scoreHistory[i]);
                    const double rollingMean = double(scoreSum) / scoreHistoryCount;
                    const double scoreDrop   = rollingMean - int(worker.rootMoves[0].score);
                    scoreFactor              = std::clamp(1.0 + scoreDrop / 100.0, 0.80, 1.50);
                }

                const uint64_t iterNodes = worker.nodes - iterationStartNodes;
                const double   effort =
                    iterNodes ? double(worker.rootMoves[0].effortNodes) / double(iterNodes) : 1.0;
#ifdef S1D_TM
                const double effortFactor = std::clamp(1.50 - 1.00 * effort, 0.50, 1.45);
                double       drawFactor   = 1.0;
                if (popcount(pos->pieces()) <= 10 && std::abs(int(worker.rootMoves[0].score)) <= 5
                    && worker.rootDepth >= 12)
                    drawFactor = 0.40;
                const double scaled = double(Time.optimum()) * stabilityFactor * scoreFactor
                                    * effortFactor * drawFactor;
                target = std::clamp<TimePoint>(
                    TimePoint(scaled),
                    std::max<TimePoint>(1, Time.optimum() * 25 / 100),
                    Time.maximum());
#elif defined(CADENZA_V2_TM)
                const double effortFactor =
                    std::clamp(double(TP::TmEffortBase) / 100.0
                                   - (double(TP::TmEffortMul) / 100.0) * effort,
                               0.72, 1.50);
                double shuffleFactor = 1.0;
                if (pos->rule50_count() >= 50 && stableFor >= 3 && scoreFactor <= 1.05)
                    shuffleFactor = 0.60;
                const double scaled =
                    double(Time.optimum()) * stabilityFactor * scoreFactor * effortFactor * shuffleFactor;
                target = std::clamp<TimePoint>(
                    TimePoint(scaled),
                    std::max<TimePoint>(1, Time.optimum() * TP::TmMinFloor / 100),
                    Time.maximum());
#else
                const double effortFactor = std::clamp(1.65 - 1.15 * effort, 0.55, 1.55);

                const double scaled =
                    double(Time.optimum()) * stabilityFactor * scoreFactor * effortFactor;
                target = std::clamp<TimePoint>(TimePoint(scaled),
                                               std::max<TimePoint>(1, Time.optimum() * 2 / 5),
                                               Time.maximum());
#endif
            } else {
                double    scale     = 1.0;
                const int stableFor = worker.rootDepth - lastBestMoveDepth;
                if (stableFor >= 4)
                    scale *= 0.65;
                else if (stableFor == 0)
                    scale *= 1.35;
                if (previousBest != VALUE_NONE && bestValue + 20 < previousBest)
                    scale *= 1.4;
                target = std::min<TimePoint>(TimePoint(double(Time.optimum()) * scale),
                                             Time.maximum());
            }

            const bool targetExpired = elapsed > target;
#ifdef S1D_TM
            const TimePoint predNext = elapsed + lastIteration * 160 / 100;
            const bool      nextTooLate =
                AdaptiveTime && multiPV == 1 && (predNext > target || predNext > Time.maximum());
#elif defined(CADENZA_V2_TM)
            const TimePoint predNext = elapsed + lastIteration * TP::TmNextPred / 100;
            const bool      nextTooLate =
                AdaptiveTime && multiPV == 1 && (predNext > target || predNext > Time.maximum());
#else
            const bool nextTooLate   = AdaptiveTime && multiPV == 1
                                    && (elapsed + TimePoint(1.5 * double(lastIteration)) > target
                                        || elapsed + TimePoint(1.5 * double(lastIteration))
                                               > Time.maximum());
#endif

            if (targetExpired || nextTooLate) {
                if (Pondering.load(std::memory_order_relaxed))
                    StopOnPonderHit.store(true, std::memory_order_relaxed);
                else
                    break;
            }
        }

        const Value completedScore = worker.rootMoves[0].score;
        if (!is_decisive(completedScore)) {
            scoreHistory[scoreHistoryNext] = completedScore;
            scoreHistoryNext               = (scoreHistoryNext + 1) % 3;
            scoreHistoryCount              = std::min(scoreHistoryCount + 1, 3);
#ifdef C4_OPTIMISM
            if (worker.rootDepth >= 2) {
                const int sc  = std::clamp(int(completedScore), -1500, 1500);
                const int opt = (120 * sc) / (std::abs(sc) + 220);
                worker.optimism[worker.rootColor]  = opt;
                worker.optimism[~worker.rootColor] = -opt;
            }
#endif
        }
        previousBest = bestValue;
    }

    worker.atomicNodes.store(worker.nodes, std::memory_order_relaxed);
    if (!isMain)
        return;

#ifndef FORGE_EMBED_SPSA
    // Stop and join all Lazy SMP helpers before choosing bestmove or printing output.
    if (!HelperThreads.empty()) {
        Stopped.store(true, std::memory_order_relaxed);
        join_helpers();
    }
#endif

    if (worker.silent)
        return;

    wait_for_output_permission();

    const RootMove* chosen = worker.completedRootMoves.empty() ? &legalFallback
                                                               : &worker.completedRootMoves[0];
#ifndef FORGE_EMBED_SPSA
    if (Search::Threads > 1 && multiPV == 1 && !worker.restrictedRoot) {
        Worker* bestW = select_best_worker();
        if (bestW && !bestW->completedRootMoves.empty()) {
            chosen = &bestW->completedRootMoves[0];
            if (bestW != Workers[0].get())
                std::cout << format_pv_line(*chosen, bestW->completedDepth, Time.elapsed(), 0)
                          << std::endl;
        }
    }
#endif

    std::cout << "bestmove " << UCI::move(chosen->pv[0]);
    if (Search::Ponder.load(std::memory_order_relaxed) && chosen->pv.size() > 1)
        std::cout << " ponder " << UCI::move(chosen->pv[1]);
    std::cout << std::endl;
}

}  // namespace

// ---------------------------------------------------------------- public

void Search::init() {
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    const double qBase = double(TP::LmrQuietBase) / 100.0;
    const double qDiv  = double(TP::LmrQuietDiv) / 100.0;
    const double nBase = double(TP::LmrNoisyBase) / 100.0;
    const double nDiv  = double(TP::LmrNoisyDiv) / 100.0;
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) {
            LMR[0][d][m] = int(1024.0 * (qBase + std::log(double(d)) * std::log(double(m)) / qDiv));
            LMR[1][d][m] = int(1024.0 * (nBase + std::log(double(d)) * std::log(double(m)) / nDiv));
        }
}

void Search::set_threads(int n) {
    wait();
    Search::Threads = std::clamp(n, 1, 256);
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
}

#ifdef FORGE_TUNE
void Search::print_tune_options() {
#define FORGE_PRINT_OPT(Name, Default, MinV, MaxV)                                                 \
    std::cout << "option name " #Name " type spin default " << Default << " min " << MinV          \
              << " max " << MaxV << "\n";
    FORGE_ALL_TUNE_PARAMS(FORGE_PRINT_OPT)
#undef FORGE_PRINT_OPT
}

bool Search::set_tune_param(const std::string& name, int value) {
#define FORGE_SET_OPT(Name, Default, MinV, MaxV)                                                   \
    if (name == #Name) {                                                                           \
        TP::Name = std::clamp(value, MinV, MaxV);                                                  \
        if (name == "LmrQuietBase" || name == "LmrQuietDiv" || name == "LmrNoisyBase"              \
            || name == "LmrNoisyDiv")                                                              \
            Search::init();                                                                        \
        return true;                                                                               \
    }
    FORGE_ALL_TUNE_PARAMS(FORGE_SET_OPT)
#undef FORGE_SET_OPT
    return false;
}
#endif

void Search::clear() {
    wait();
    TT.clear();
#ifdef FORGE_EMBED_SPSA
    worker.clear();
#else
    ensure_workers(Search::Threads);
    for (auto& w : Workers)
        if (w)
            w->clear();
#endif
}

void Search::start(Position& pos, const LimitsType& limits) {
    wait();
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        ExplicitStop = false;
    }
    Pondering.store(limits.ponder, std::memory_order_relaxed);
    StopOnPonderHit.store(false, std::memory_order_relaxed);
    Stopped.store(false, std::memory_order_relaxed);

    Limits = limits;
#ifdef CADENZA_V2_TM
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), Search::MoveOverhead,
              TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul, TP::TmRampBase});
#else
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), Search::MoveOverhead);
#endif

    std::vector<RootMove> baseRootMoves;
    size_t                legalTotal = 0;
    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        ++legalTotal;
        if (Limits.searchmoves.empty()
            || std::find(Limits.searchmoves.begin(), Limits.searchmoves.end(), Move(m))
                   != Limits.searchmoves.end())
            baseRootMoves.emplace_back(Move(m));
    }
    const bool restricted = !Limits.searchmoves.empty() && baseRootMoves.size() < legalTotal;

    const int nThreads = std::clamp(Search::Threads, 1, 256);
#ifndef FORGE_EMBED_SPSA
    for (int t = 0; t < nThreads; ++t) {
        Worker& w        = *Workers[t];
        w.threadIdx      = t;
        w.nodes          = 0;
        w.evalCount      = 0;
        w.atomicNodes.store(0, std::memory_order_relaxed);
        w.rootDepth      = 0;
        w.completedDepth = 0;
        w.selDepth       = 0;
        w.pvIdx          = 0;
        w.nmpMinPly      = 0;
        w.silent         = (t != 0);
        w.restrictedRoot = restricted;
        w.rootMoves      = baseRootMoves;
        w.completedRootMoves.clear();
    }
#endif

    struct HelperPos {
        std::vector<StateInfo> states;
        Position               pos;
    };
    std::shared_ptr<std::deque<HelperPos>> helperPositions;
    if (nThreads > 1 && !baseRootMoves.empty()) {
        helperPositions = std::make_shared<std::deque<HelperPos>>();
        for (int t = 1; t < nThreads; ++t) {
            helperPositions->emplace_back();
            pos.clone_into(helperPositions->back().pos, helperPositions->back().states);
        }
    }

    TT.new_search();
    Running.store(true, std::memory_order_relaxed);

    SearchThread = std::thread([&pos, nThreads, helperPositions] {
#ifndef FORGE_EMBED_SPSA
        HelperThreads.clear();
        if (nThreads > 1 && helperPositions) {
            HelperThreads.reserve(size_t(nThreads - 1));
            for (int t = 1; t < nThreads; ++t) {
                HelperThreads.emplace_back([helperPositions, t] {
                    CurrentWorker = Workers[t].get();
                    iterative_deepening(&(*helperPositions)[size_t(t - 1)].pos);
                });
            }
        }
        CurrentWorker = Workers[0].get();
#endif
        iterative_deepening(&pos);
        Running.store(false, std::memory_order_release);
    });
}

Search::BenchResult Search::search_sync(Position& pos, int maxDepth) {
    wait();
#ifndef FORGE_EMBED_SPSA
    ensure_workers(Search::Threads);
#endif
    Pondering.store(false, std::memory_order_relaxed);
    StopOnPonderHit.store(false, std::memory_order_relaxed);
    Stopped.store(false, std::memory_order_relaxed);

    Limits           = LimitsType{};
    Limits.startTime = now_ms();
    Limits.depth     = maxDepth;
    Time.init(Limits, pos.side_to_move(), pos.game_ply(), 0);

    std::vector<RootMove> baseRootMoves;
    for (const ExtMove& m : MoveList<LEGAL>(pos))
        baseRootMoves.emplace_back(Move(m));

    const int nThreads = std::clamp(Search::Threads, 1, 256);
#ifndef FORGE_EMBED_SPSA
    for (int t = 0; t < nThreads; ++t) {
        Worker& w        = *Workers[t];
        w.threadIdx      = t;
        w.nodes          = 0;
        w.evalCount      = 0;
        w.atomicNodes.store(0, std::memory_order_relaxed);
        w.rootDepth      = 0;
        w.completedDepth = 0;
        w.selDepth       = 0;
        w.pvIdx          = 0;
        w.nmpMinPly      = 0;
        w.silent         = true;
        w.restrictedRoot = false;
        w.rootMoves      = baseRootMoves;
        w.completedRootMoves.clear();
    }

    struct HelperPos {
        std::vector<StateInfo> states;
        Position               pos;
    };
    std::deque<HelperPos> helperPositions;
    HelperThreads.clear();
    if (nThreads > 1 && !baseRootMoves.empty()) {
        for (int t = 1; t < nThreads; ++t) {
            helperPositions.emplace_back();
            pos.clone_into(helperPositions.back().pos, helperPositions.back().states);
        }
        HelperThreads.reserve(size_t(nThreads - 1));
        for (int t = 1; t < nThreads; ++t) {
            HelperThreads.emplace_back([&helperPositions, t] {
                CurrentWorker = Workers[t].get();
                iterative_deepening(&helperPositions[size_t(t - 1)].pos);
            });
        }
    }
    CurrentWorker = Workers[0].get();
#endif

    TT.new_search();
    iterative_deepening(&pos);

    BenchResult res;
#ifndef FORGE_EMBED_SPSA
    Worker* chosenW = (nThreads > 1) ? select_best_worker() : Workers[0].get();
    if (chosenW && !chosenW->completedRootMoves.empty()) {
        res.bestMove = chosenW->completedRootMoves[0].pv[0];
        res.score    = chosenW->completedRootMoves[0].uciScore;
        res.depth    = chosenW->completedDepth;
    } else if (!Workers[0]->rootMoves.empty()) {
        res.bestMove = Workers[0]->rootMoves[0].pv[0];
        res.score    = Workers[0]->rootMoves[0].uciScore;
        res.depth    = Workers[0]->completedDepth;
    }
    res.nodes = total_nodes();
#else
    if (!worker.rootMoves.empty()) {
        res.bestMove = worker.rootMoves[0].pv[0];
        res.score    = worker.rootMoves[0].uciScore;
    }
    res.depth = worker.completedDepth;
    res.nodes = worker.nodes;
#endif
    return res;
}

void Search::stop() {
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        ExplicitStop = true;
        Pondering.store(false, std::memory_order_relaxed);
        Stopped.store(true, std::memory_order_relaxed);
    }
    OutputReady.notify_all();
    wait();
}

void Search::wait() {
    if (SearchThread.joinable())
        SearchThread.join();
#ifndef FORGE_EMBED_SPSA
    join_helpers();
#endif
}

void Search::ponderhit() {
    {
        std::lock_guard<std::mutex> lock(OutputMutex);
        Pondering.store(false, std::memory_order_relaxed);
        if (StopOnPonderHit.exchange(false, std::memory_order_relaxed))
            Stopped.store(true, std::memory_order_relaxed);
    }
    OutputReady.notify_all();
}

bool     Search::running() { return Running.load(std::memory_order_relaxed); }
uint64_t Search::nodes_searched() {
#ifdef FORGE_EMBED_SPSA
    return worker.nodes;
#else
    return total_nodes();
#endif
}

#ifdef FORGE_EMBED_SPSA
namespace Embed {

struct ParamMeta {
    const char* name;
    int         defVal;
    int         minVal;
    int         maxVal;
};

inline const std::vector<ParamMeta>& param_meta() {
    static const std::vector<ParamMeta> meta = {
#define FORGE_META_ITEM(Name, Default, MinV, MaxV) {#Name, Default, MinV, MaxV},
        FORGE_ALL_TUNE_PARAMS(FORGE_META_ITEM)
#undef FORGE_META_ITEM
    };
    return meta;
}

inline void load_tp_from_vec(const std::vector<int>& vals) {
    size_t idx = 0;
#define FORGE_LOAD_TP(Name, Default, MinV, MaxV) TP::Name = std::clamp(vals[idx++], MinV, MaxV);
    FORGE_ALL_TUNE_PARAMS(FORGE_LOAD_TP)
#undef FORGE_LOAD_TP
}

struct EngineSlot {
    EmbedState       state;
    std::vector<int> params;

    explicit EngineSlot(size_t hashMb = 16) {
        state.ttObj.resize(hashMb);
        const auto& meta = param_meta();
        params.resize(meta.size());
        for (size_t i = 0; i < meta.size(); ++i)
            params[i] = meta[i].defVal;
        g_embed = &state;
        load_tp_from_vec(params);
        Search::init();
    }

    void set_params(const std::vector<int>& vals) {
        params  = vals;
        g_embed = &state;
        load_tp_from_vec(params);
        Search::init();
    }

    void new_game() {
        g_embed = &state;
        state.ttObj.clear();
        state.workerObj.clear();
    }

    struct MoveResult {
        Move      bestMove  = MOVE_NONE;
        Value     score     = VALUE_ZERO;
        int       depth     = 0;
        uint64_t  nodes     = 0;
        TimePoint elapsedMs = 0;
    };

    MoveResult search_move(Position& pos, const LimitsType& lim, TimePoint overheadMs = 10) {
        g_embed = &state;
        load_tp_from_vec(params);
        state.stoppedObj.store(false, std::memory_order_relaxed);
        state.limitsObj           = lim;
        state.limitsObj.startTime = now_ms();
#ifdef CADENZA_V2_TM
        state.timeObj.init(state.limitsObj, pos.side_to_move(), pos.game_ply(), overheadMs,
                           TimeManager::Config{TP::TmMtg, TP::TmIncPct, TP::TmMaxMul,
                                               TP::TmRampBase});
#else
        state.timeObj.init(state.limitsObj, pos.side_to_move(), pos.game_ply(), overheadMs);
#endif
        Worker& w         = state.workerObj;
        w.nodes           = 0;
        w.evalCount       = 0;
        w.rootDepth       = 0;
        w.completedDepth  = 0;
        w.selDepth        = 0;
        w.pvIdx           = 0;
        w.nmpMinPly       = 0;
        w.silent          = true;
        w.restrictedRoot  = false;
        w.rootMoves.clear();
        for (const ExtMove& m : MoveList<LEGAL>(pos))
            w.rootMoves.emplace_back(Move(m));

        state.ttObj.new_search();
        iterative_deepening(&pos);

        MoveResult res;
        res.elapsedMs = std::max<TimePoint>(0, now_ms() - state.limitsObj.startTime);
        if (!w.rootMoves.empty()) {
            res.bestMove = w.rootMoves[0].pv[0];
            res.score    = w.rootMoves[0].uciScore;
        }
        res.depth = w.completedDepth;
        res.nodes = w.nodes;
        return res;
    }
};

}  // namespace Embed
#undef worker
#undef TT
#undef Time
#undef Limits
#undef LMR
#undef Stopped
#endif

}  // namespace boring

// ============================================================================
// SECTION: uci.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// uci.cpp — clean UCI protocol loop (including negative-opponent-clock clamping).




namespace boring {

bool UCI::Chess960 = false;

namespace {

Position              RootPos;
std::deque<StateInfo> States;
int                   HashMB = UCI::DEFAULT_HASH_MB;

void set_position(const std::string& fen, std::istringstream& is) {
    std::vector<std::string> moves;
    std::string              token;
    while (is >> token)
        moves.push_back(token);

    // Validate the full move list before mutating RootPos.
    Position              validation;
    std::deque<StateInfo> validationStates;
    std::vector<Move>     parsed;
    validationStates.emplace_back();
    validation.set(fen, &validationStates.back(), UCI::Chess960);

    for (const auto& text : moves) {
        const Move m = UCI::to_move(validation, text);
        if (m == MOVE_NONE)
            throw std::runtime_error("invalid position move: " + text);
        parsed.push_back(m);
        validationStates.emplace_back();
        validation.do_move(m, validationStates.back());
    }

    States.clear();
    States.emplace_back();
    RootPos.set(fen, &States.back(), UCI::Chess960);
    for (Move m : parsed) {
        States.emplace_back();
        RootPos.do_move(m, States.back());
    }
}

void cmd_position(std::istringstream& is) {
    std::string token, fen;
    is >> token;

    if (token == "startpos") {
        fen = StartFEN;
        if (is >> token && token != "moves")
            throw std::runtime_error("expected 'moves' after startpos");
    } else if (token == "fen") {
        while (is >> token && token != "moves")
            fen += token + " ";
    } else {
        throw std::runtime_error("position requires 'startpos' or 'fen'");
    }

    set_position(fen, is);
}

void cmd_go(std::istringstream& is) {
    if (!NNUEv2::loaded()) {
        std::cout << "info string error NNUEv2 model not loaded\nbestmove 0000" << std::endl;
        return;
    }

    LimitsType limits;
    limits.startTime = now_ms();

    std::vector<std::string> args;
    std::string              token;
    while (is >> token)
        args.push_back(token);

    auto is_field = [](const std::string& s) {
        return s == "searchmoves" || s == "wtime" || s == "btime" || s == "winc" || s == "binc"
            || s == "movestogo" || s == "depth" || s == "nodes" || s == "movetime" || s == "mate"
            || s == "infinite" || s == "ponder";
    };

    for (size_t i = 0; i < args.size(); ++i) {
        token = args[i];
        if (token == "searchmoves") {
            while (i + 1 < args.size() && !is_field(args[i + 1])) {
                const Move m = UCI::to_move(RootPos, args[++i]);
                if (m != MOVE_NONE
                    && std::find(limits.searchmoves.begin(), limits.searchmoves.end(), m)
                           == limits.searchmoves.end())
                    limits.searchmoves.push_back(m);
            }
            continue;
        }
        if (token == "infinite") {
            limits.infinite = true;
            continue;
        }
        if (token == "ponder") {
            limits.ponder = true;
            continue;
        }
        if (!is_field(token) || ++i >= args.size())
            throw std::runtime_error("invalid or incomplete go field: " + token);

        size_t          used = 0;
        const long long n    = std::stoll(args[i], &used);
        if (used != args[i].size())
            throw std::runtime_error("non-integer go value for " + token);

        // Clamp negative wtime/btime to 0 (e.g. opponent clock expired in Cute Chess).
        if (token == "wtime") {
            limits.time[WHITE] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == WHITE)
                limits.hasOwnClock = true;
        } else if (token == "btime") {
            limits.time[BLACK] = std::max<long long>(0, n);
            if (RootPos.side_to_move() == BLACK)
                limits.hasOwnClock = true;
        } else {
            if (n < 0)
                throw std::runtime_error("negative go value for " + token);
            if (token == "winc")
                limits.inc[WHITE] = n;
            else if (token == "binc")
                limits.inc[BLACK] = n;
            else if (token == "movestogo")
                limits.movestogo = int(std::max<long long>(1, n));
            else if (token == "depth")
                limits.depth = int(std::clamp<long long>(n, 1, MAX_PLY));
            else if (token == "nodes")
                limits.nodes = uint64_t(std::max<long long>(1, n));
            else if (token == "movetime")
                limits.movetime = std::max<long long>(1, n);
            else if (token == "mate")
                limits.mate = int(std::clamp<long long>(n, 1, MAX_PLY));
        }
    }

    // If own clock is already zero (and no movetime/infinite/depth/nodes), return a legal move immediately.
    if (limits.hasOwnClock && !limits.infinite && !limits.movetime && !limits.depth && !limits.nodes
        && !limits.mate && limits.time[RootPos.side_to_move()] == 0) {
        Move fallback = MOVE_NONE;
        for (const ExtMove& m : MoveList<LEGAL>(RootPos)) {
            if (limits.searchmoves.empty()
                || std::find(limits.searchmoves.begin(), limits.searchmoves.end(), Move(m))
                       != limits.searchmoves.end()) {
                fallback = Move(m);
                break;
            }
        }
        std::cout << "bestmove " << UCI::move(fallback) << std::endl;
        return;
    }

    Search::start(RootPos, limits);
}

void cmd_setoption(std::istringstream& is) {
    Search::stop();

    std::string token, name, value;
    is >> token;
    if (token != "name")
        return;
    while (is >> token && token != "value")
        name += (name.empty() ? "" : " ") + token;
    if (token == "value") {
        std::getline(is, value);
        if (!value.empty() && value.front() == ' ')
            value.erase(0, 1);
    }

    auto parse_int = [&](int lo, int hi) {
        return std::clamp(std::stoi(value), lo, hi);
    };
    auto parse_bool = [&]() { return value == "true"; };

    if (name == "Hash") {
        HashMB = parse_int(1, 32768);
        TT.resize(size_t(HashMB));
    } else if (name == "Clear Hash") {
        Search::clear();
    } else if (name == "Threads") {
        Search::set_threads(parse_int(1, 256));
    } else if (name == "Move Overhead") {
        Search::MoveOverhead = parse_int(0, 5000);
    } else if (name == "MultiPV") {
        Search::MultiPV = parse_int(1, 256);
    } else if (name == "Ponder") {
        Search::Ponder.store(parse_bool(), std::memory_order_relaxed);
    } else if (name == "AdaptiveTime") {
        Search::AdaptiveTime = parse_bool();
    } else if (name == "Contempt") {
        Search::Contempt = std::clamp(std::stoi(value), -100, 100);
    } else if (name == "UCI_Chess960") {
        UCI::Chess960 = parse_bool();
    } else if (name == "NetPath") {
        std::string err;
        if (!NNUEv2::load_model(value, err))
            std::cout << "info string error NetPath " << err << std::endl;
        else {
            Search::clear();
            std::cout << "info string loaded " << NNUEv2::model_path() << std::endl;
        }
#ifdef FORGE_TUNE
    } else if (!value.empty()) {
        Search::set_tune_param(name, std::stoi(value));
#endif
    }
}

#ifndef CADENZA_ID_NAME
#define CADENZA_ID_NAME "Tensegrity 4.1"
#endif

void print_uci() {
    std::cout << "id name " << CADENZA_ID_NAME << "\n"
              << "id author Sserwanja Remmy Victor\n"
              << "option name Hash type spin default " << UCI::DEFAULT_HASH_MB
              << " min 1 max 32768\n"
              << "option name Threads type spin default 1 min 1 max 256\n"
              << "option name Move Overhead type spin default 30 min 0 max 5000\n"
              << "option name MultiPV type spin default 1 min 1 max 256\n"
              << "option name Ponder type check default false\n"
              << "option name AdaptiveTime type check default true\n"
              << "option name Contempt type spin default 0 min -100 max 100\n"
              << "option name UCI_Chess960 type check default false\n"
              << "option name Clear Hash type button\n";
#ifdef FORGE_TUNE
    Search::print_tune_options();
#endif
    std::cout << "uciok" << std::endl;
}

}  // namespace

std::string UCI::square(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

std::string UCI::move(Move m) {
    if (m == MOVE_NONE)
        return "0000";
    if (m == MOVE_NULL)
        return "0000";

    const Square from = from_sq(m);
    Square       to   = to_sq(m);

    if (type_of(m) == CASTLING && !UCI::Chess960)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));

    std::string s = UCI::square(from) + UCI::square(to);
    if (type_of(m) == PROMOTION)
        s += " pnbrqk"[promotion_type(m)];
    return s;
}

std::string UCI::value(Value v) {
    std::ostringstream ss;
    if (is_win(v))
        ss << "mate " << (VALUE_MATE - v + 1) / 2;
    else if (is_loss(v))
        ss << "mate " << -(VALUE_MATE + v) / 2;
    else
        ss << "cp " << v;
    return ss.str();
}

Move UCI::to_move(const Position& pos, const std::string& str) {
    std::string low = str;
    for (char& c : low)
        c = char(std::tolower(static_cast<unsigned char>(c)));

    for (const ExtMove& m : MoveList<LEGAL>(pos))
        if (UCI::move(Move(m)) == low)
            return Move(m);
    return MOVE_NONE;
}

void UCI::loop() {
    States.clear();
    States.emplace_back();
    RootPos.set(StartFEN, &States.back(), UCI::Chess960);

    std::string line, token;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        token.clear();
        is >> std::skipws >> token;

        if (token.empty())
            continue;

        try {
            if (token == "quit") {
                Search::stop();
                break;
            } else if (token == "uci") {
                print_uci();
            } else if (token == "isready") {
                std::cout << "readyok" << std::endl;
            } else if (token == "ucinewgame") {
                Search::stop();
                Search::clear();
            } else if (token == "position") {
                Search::stop();
                cmd_position(is);
            } else if (token == "go") {
                Search::stop();
                cmd_go(is);
            } else if (token == "stop") {
                Search::stop();
            } else if (token == "ponderhit") {
                Search::ponderhit();
            } else if (token == "setoption") {
                cmd_setoption(is);
            } else if (token == "eval") {
                Search::stop();
                std::cout << NNUEv2::Tensegrity::explain(RootPos) << std::endl;
            } else if (token == "d") {
                std::cout << RootPos << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "info string error " << e.what() << std::endl;
        }
    }

    Search::stop();
}

}  // namespace boring

// ============================================================================
// SECTION: main.cpp
// ============================================================================
// FORGE v2 — clean single-thread chess engine (GPL-3.0-or-later).
// main.cpp — CLI entry point: UCI mode, bench, perft, and verification self-test.



using namespace boring;

namespace {

uint64_t perft(Position& pos, int depth) {
    if (depth == 0)
        return 1;
    MoveList<LEGAL> list(pos);
    if (depth == 1)
        return list.size();
    uint64_t  nodes = 0;
    StateInfo st;
    for (const ExtMove& m : list) {
        pos.do_move(Move(m), st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(Move(m));
    }
    return nodes;
}

// Recursively verifies that incremental AccumStack matches evaluate_full()
// on every legal move, including captures, promotions, castling, EP, and null moves.
uint64_t check_accum_tree(Position& pos, NNUEv2::ActiveStack& accum, int depth) {
    const Value inc  = accum.evaluate(pos);
    const Value full = NNUEv2::evaluate_full_global(pos);
    if (inc != full)
        throw std::runtime_error("Accumulator mismatch on " + pos.fen() + ": inc="
                                 + std::to_string(inc) + " full=" + std::to_string(full));

    uint64_t checked = 1;
    if (depth == 0)
        return checked;

    StateInfo st;
    if (!pos.checkers()) {
        pos.do_null_move(st);
        accum.push_null();
        const Value ni = accum.evaluate(pos);
        const Value nf = NNUEv2::evaluate_full_global(pos);
        if (ni != nf)
            throw std::runtime_error("Null-move accumulator mismatch on " + pos.fen());
        accum.pop();
        pos.undo_null_move();
        ++checked;
    }

    for (const ExtMove& m : MoveList<LEGAL>(pos)) {
        pos.do_move(Move(m), st);
        accum.push(pos);
        checked += check_accum_tree(pos, accum, depth - 1);
        accum.pop();
        pos.undo_move(Move(m));
    }
    return checked;
}

bool run_selftest() {
    struct PerftCase {
        const char* fen;
        int         depth;
        uint64_t    expected;
    };
    const PerftCase perftCases[] = {
        {StartFEN.c_str(), 4, 197281},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
    };

    for (const auto& tc : perftCases) {
        Position  pos;
        StateInfo st;
        pos.set(tc.fen, &st);
        const uint64_t got = perft(pos, tc.depth);
        if (got != tc.expected) {
            std::cerr << "FAIL perft(" << tc.depth << ") on " << tc.fen << ": got " << got
                      << " expected " << tc.expected << std::endl;
            return false;
        }
    }
    std::cout << "PASS perft suite (5 positions)\n";

    // Incremental Wide192 accumulator exactness across rich positions (castling, EP, promos, checks).
    const char* accumFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    };

    uint64_t totalChecked = 0;
    for (const char* fen : accumFens) {
        Position            pos;
        StateInfo           st;
        NNUEv2::ActiveStack accum(&NNUEv2::weights());
        pos.set(fen, &st);
        accum.reset(pos);
        totalChecked += check_accum_tree(pos, accum, 2);
    }
    std::cout << "PASS incremental NNUEv2 exactness (" << totalChecked << " positions checked)\n";

    // Mate-in-1 and stalemate sanity checks.
    {
        Position  pos;
        StateInfo st;
        pos.set("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (UCI::move(res.bestMove) != "d1d8" || !is_win(res.score)) {
            std::cerr << "FAIL mate-in-1: got " << UCI::move(res.bestMove) << " score " << res.score
                      << std::endl;
            return false;
        }
    }
    {
        Position  pos;
        StateInfo st;
        pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", &st);
        Search::clear();
        const auto res = Search::search_sync(pos, 4);
        if (res.bestMove != MOVE_NONE) {
            std::cerr << "FAIL stalemate root\n";
            return false;
        }
    }
    std::cout << "PASS tactical & terminal sanity checks\n";
    return true;
}

int run_bench(int depth) {
    const char* benchFens[] = {
        StartFEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1NP1/PPP2PBP/R1BQ1RK1 b - - 0 8",
        "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
        "6k1/5p1p/4p1p1/3pP3/2pP4/2P2K2/5PPP/8 w - - 0 35",
    };

    Search::clear();
    uint64_t totalNodes = 0;
    const auto t0       = std::chrono::steady_clock::now();

    for (const char* fen : benchFens) {
        Position  pos;
        StateInfo st;
        pos.set(fen, &st);
        const auto res = Search::search_sync(pos, depth);
        totalNodes += res.nodes;
        std::cout << "bench " << UCI::move(res.bestMove) << " score " << UCI::value(res.score)
                  << " nodes " << res.nodes << "\n";
    }

    const auto ms = std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
               .count());
    std::cout << "bench_total depth=" << depth << " nodes=" << totalNodes << " ms=" << ms
              << " nps=" << (totalNodes * 1000 / ms) << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        int         argIdx = 1;
        std::string model;

        if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "--version")) {
            std::cout << "Tensegrity 4.1 (Pure Classical HCE Lazy SMP chess engine)\n"
                      << "Author: Sserwanja Remmy Victor (Uganda)\n"
                      << "Usage: tensegrity [selftest|bench [DEPTH [THREADS]]|perft DEPTH [FEN]]\n";
            return 0;
        }

        if (argc > 1 && (std::string(argv[1]) == "--model" || std::string(argv[1]) == "--net")) {
            argIdx = (argc >= 3) ? 3 : 2;
        }

        Bitboards::init();
        Position::init();
        Search::init();
        TT.resize(UCI::DEFAULT_HASH_MB);

        if (argIdx < argc) {
            const std::string cmd = argv[argIdx];
            if (cmd == "selftest")
                return run_selftest() ? 0 : 1;
            if (cmd == "bench") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 12;
                if (argIdx + 2 < argc)
                    Search::set_threads(std::stoi(argv[argIdx + 2]));
                return run_bench(depth);
            }
            if (cmd == "perft") {
                const int depth = (argIdx + 1 < argc) ? std::stoi(argv[argIdx + 1]) : 4;
                Position  pos;
                StateInfo st;
                pos.set((argIdx + 2 < argc) ? argv[argIdx + 2] : StartFEN, &st);
                std::cout << "nodes: " << perft(pos, depth) << std::endl;
                return 0;
            }
            throw std::runtime_error("unknown command: " + cmd);
        }

        UCI::loop();
        return 0;
    } catch (const std::exception& e) {
        Search::stop();
        std::cerr << "FORGE v2 error: " << e.what() << std::endl;
        return 2;
    }
}
