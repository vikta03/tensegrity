# Tensegrity 4.0

A pure hand-crafted evaluation (HCE) C++20 UCI chess engine with **zero external weight files** — built around original structural-tension mechanics (**CDF 1-duty & KTE 2+ overload**, directional **KingFlux**, quadratic multi-attacker **KingDangerQ**, **Soft X-Ray pin tension**, **2-bucket King-Relative Mirrored PSTs**, **Kaufman nonlinear material imbalance**, and a verified **Fortress Suite**) tuned end-to-end via Grand Texel on 4,000,000 quiet positions.

> **Author:** Remmy Victor  
> **License:** GPL-3.0-or-later  
> **Zero external dependencies:** Compiles directly from `standalone/tensegrity.cpp` or `Makefile`.

---

## Original Evaluation Mechanics

- **Structural Tension (`CDF` & `KTE`):** Cached bitboard pass detecting 1-duty defender stress (`CDF_STRESS_1D`), 2+ overloaded hub pieces (`KTE_OVERLOAD_2D`), king-ring undefended squares (`CDF_KR_UNDEF`), and O(1) ray-gated 1-blocker X-ray tension (`XRayTension`).
- **King-Relative Geometry & Imbalance (`4.0`):**
  - 2-bucket King-Relative Horizontally-Mirrored PSTs (Wing vs Center king buckets).
  - Kaufman nonlinear material imbalances (`Q vs 2R`, `Rook/Knight-Pawn affinity`, `Knight/Rook pairs`, `Bad-Bishop rammed pawns`) and phased `Tempo` (MG/EG).
  - Nonlinear mobility LUTs (`N/B/R/Q`), quadratic multi-attacker king danger (`KingDangerQ`), pawn storm/shelter, development lead, behind-pawn space, center control, rook battery, backward/connected/stop-controlled passers, and endgame king-to-all-pawns proximity.
- **Bit-Identical Speed Engineering (`~2.10M–2.15M NPS` single-core):** Per-thread 64 KB `KingPawnHash` (verified exact `0 cp` parity), packed 32-bit `PScore` (`S(mg, eg)`), lazy `safeMob` inside `loadedMask`, Pass-3 endgame fast-gate, and BMI2 `PEXT` magic lookups.
- **Search & Verification:** S1A bugfixes, 6-table `S1B_V2` correction history, `CADENZA_V2_TM` + `C4_TM_SAFE`, full `UCI_Chess960`, exact `0 cp` color-flip symmetry across 18 MG/EG FENs, and bit-identical `bench 12` (`439,339` nodes) across optimized, verification, and portable builds.

---

## Measured Progression (Controlled Paired-Opening Matches, `4+0.04`)

| Step | Unseen Val MSE (`496k`, `K=200`) | Match vs Prior (`4+0.04`) | Elo (95% CI) |
|---|---:|---|---:|
| **v2 Grand Texel** vs hand-tuned v2 | `0.023003` | `+55 =18 −27` (`100g`) | **`+100.0`** (`[+31, +168]`) |
| **v2 + S1A/S1B CorrHist + V2 TM** | `0.023003` | `+60 =30 −10` (`100g`) | **`+190.8`** (`[+131, +258]`) |
| **v3.0** (cached CDF/KTE, Mob LUTs, KingDangerQ, X-Ray, EG) | `0.022891` | `+33 =52 −15` (`100g`) | **`+63.2`** (`[+14, +115]`) |
| **v4.0** (King-Rel PSTs, Kaufman, KingPawnHash, PScore) | **`0.022789`** | `+61 =98 −41` (`200g`) | **`+34.9`** (`[+3.5, +68.6]`) |
| **v4.0 (Pure HCE)** vs **Cadenza 4.0 (NNUE)** | — | `+0 =10 −90` (`100g`) | `−511.5` (`[−636, −424]`) |

*Rejected experiments kept honestly in the record:* Applying Cadenza's NNUE SPSA search constants (`S1A_TUNE`) to Tensegrity 4.0 lost `−24.4 Elo` (`100g`), and GCC PGO measured `−4.3%` slower than `-O3 -flto=1` on pinned `bench 13`; both were rejected.

---

## Build & Run

```bash
# Standard build
make ARCH=native      # or avxvnni / avx2 / portable

# Single-file standalone build (zero external files)
g++ -std=c++20 -O3 -DNDEBUG -flto -march=native -pthread standalone/tensegrity.cpp -o tensegrity

# Verification & benchmarks
./tensegrity selftest
./tensegrity bench 12   # 439,339 nodes
```
