"""How many paired runs the practice ground needs to tell a difference of DELTA between two versions (kaggle-notes #14).

Noise model (stated, to be replaced by the A/A measurement on the practice ground):
  * One leaderboard read has SD 0.0164 (tools/stats/out_20261201_gga.txt: reruns of the same code on the same 16 games).
  * The 4 sample games are played by scripted solvers (about 1.0 each, nearly fixed), so the whole SD comes from the
    12 hidden games: SD(mean of 12) = 0.0164 * 16 / 12, and per game SD = that * sqrt(12) (independent games).
  * A practice run of K games, each one a different game with a fixed seed: SD(run mean) = per_game_sd / sqrt(K).
  * A pair = both versions on the same K games and seeds; SD(pair difference) = sqrt(2 * (1 - rho)) * SD(run mean),
    rho = the correlation of the two versions' scores on the same game+seed beyond the game's mean (0 = conservative).
Two scales for DELTA: the practice mean itself, or a leaderboard difference (a hidden-game difference d moves the
board by d * 12 / 16, so a board difference of 0.02 is 0.0267 on the practice mean).

    python power.py [--delta 0.02] [--k 12] [--rho 0] [--sd 0.0164]
"""
from __future__ import annotations

import argparse
import math
from statistics import NormalDist

Z = NormalDist().inv_cdf


def pairs_needed(delta: float, sd_pair: float, alpha: float = 0.05, power: float = 0.8, sides: int = 2) -> int:
    z = Z(1 - alpha / sides) + Z(power)
    return math.ceil((z * sd_pair / delta) ** 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--sd", type=float, default=0.0164)
    a = ap.parse_args()
    hidden_mean_sd = a.sd * 16 / 12
    per_game = hidden_mean_sd * math.sqrt(12)
    print(f"board SD {a.sd:.4f} -> SD of the 12 hidden games' mean {hidden_mean_sd:.4f} -> per game {per_game:.4f}")
    for k in sorted({a.k, 8, 12, 16, 24}):
        run_sd = per_game / math.sqrt(k)
        for rho in sorted({a.rho, 0.0, 0.3, 0.5}):
            pair_sd = math.sqrt(2 * (1 - rho)) * run_sd
            out = []
            for label, d in (("practice", a.delta), ("board", a.delta * 16 / 12)):
                out.append(f"{label} {a.delta:.3f}: {pairs_needed(d, pair_sd)} pairs "
                           f"(one-sided {pairs_needed(d, pair_sd, sides=1)})")
            print(f"K={k:2d} rho={rho:.1f}: run SD {run_sd:.4f}, pair-difference SD {pair_sd:.4f}; " + "; ".join(out))


if __name__ == "__main__":
    main()
