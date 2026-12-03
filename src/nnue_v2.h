// Tensegrity 4.0 — Ultra-Fast Bitboard Structural-Stress, 2-Bucket King-Relative
// Mirrored PST, Kaufman Imbalance, KingPawnHash, Nonlinear Mobility, Soft X-Ray,
// Multi-Attacker King Danger & Fortress/Endgame-Suite Evaluator (GPL-3.0-or-later).

#ifndef FORGE_NNUE_V2_H
#define FORGE_NNUE_V2_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

#include "bitboard.h"
#include "position.h"
#include "tensegrity_weights.h"
#include "types.h"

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
