<p align="center">
  <img src="logo.png" alt="Tensegrity Logo" width="128" height="128">
</p>

# Tensegrity 4.1

A pure hand-crafted evaluation (HCE) C++20 UCI chess engine with **zero external weight files**, **Lazy SMP multi-threading (`Threads 1..256`, `10.2M NPS` at 8 threads)**, and **full Chess960 (`UCI_Chess960`)** support.

- **Author:** Sserwanja Remmy Victor (Uganda 🇺🇬)
- **License:** GPL-3.0-or-later
- **Zero external files:** Ready-to-run Windows `.exe` and Linux binaries in [GitHub Releases](https://github.com/vikta03/tensegrity/releases), or compile directly from `standalone/tensegrity.cpp`.

---

## Originality & Lineage

- Original C++20 pure-HCE engine evolving from the author's **FORGE / Boring** codebase (`GPL-3.0-or-later`).
- Built around original bitboard structural-tension mechanics (**CDF 1-duty & KTE 2+ overload**, directional **KingFlux**, quadratic multi-attacker **KingDangerQ**, **Soft X-Ray pin tension**, **2-bucket King-Relative Mirrored PSTs**, **Kaufman nonlinear material imbalance**, per-thread **`KingPawnHash`**, and a verified **Fortress Suite**) tuned via Grand Texel on 4,000,000 Lc0 quiet positions.

---

## Measured Progression & Lazy SMP Scaling (`4+0.04`, Paired Openings)

| Step | Unseen Val MSE (`496k`, `K=200`) | Match Result (`4+0.04`) | Elo (95% CI) |
|---|---:|---|---:|
| **v2 Grand Texel** vs hand-tuned v2 | `0.023003` | `+55 =18 −27` (`100g`) | **`+100.0`** (`[+31, +168]`) |
| **v2 + S1A/S1B CorrHist + V2 TM** | `0.023003` | `+60 =30 −10` (`100g`) | **`+190.8`** (`[+131, +258]`) |
| **v3.0** (cached CDF/KTE, Mob LUTs, KingDangerQ, X-Ray, EG) | `0.022891` | `+33 =52 −15` (`100g`) | **`+63.2`** (`[+14, +115]`) |
| **v4.0** (King-Rel PSTs, Kaufman, KingPawnHash, PScore) | **`0.022789`** | `+61 =98 −41` (`200g`) | **`+34.9`** (`[+3.5, +68.6]`) |
| **v4.1 Lazy SMP (`4T` vs `1T`)** | `0.022789` | `+15 =23 −2` (`40g`) | **`+117.2`** (`[+52.5, +190.8]`) |
| **v4.0 (Pure HCE, `1T`)** vs **Cadenza 4.0 (NNUE, `1T`)** | — | `+0 =10 −90` (`100g`) | `−511.5` (`[−636, −424]`) |

- **Multi-thread NPS scaling (1s UCI search, `Hash=128`):** `1T 1.79M` (`d21`) → `2T 3.31M` (`d23`) → `4T 6.16M` (`d25`) → **`8T 10.24M NPS` (`d26`, `5.73×`)**.
- **Bit-identical `1T` determinism:** `bench 12` = `439,339` nodes across `opt`, `verify`, and portable builds, with exact `0 cp` color-flip symmetry across 18 MG/EG FENs.

---

## Build & Run

```bash
# Standard build
make ARCH=native      # or avxvnni / avx2 / avx2-nopext / portable

# Single-file standalone build
g++ -std=c++20 -O3 -DNDEBUG -flto -march=native -pthread standalone/tensegrity.cpp -o tensegrity

# Verification & benchmarks
./tensegrity selftest
./tensegrity bench 12       # 439,339 nodes (1T deterministic)
./tensegrity bench 12 4     # 4-thread Lazy SMP benchmark
```
