"""
Recalibrate each simulated player-stat distribution so real outcomes fall uniformly across it.

For every (position, stat) the probability integral transform u = P_sim(X < actual) should be uniform. The fitted map
sends each simulated draw's rank u to the real-world quantile G^-1(u), where G is the empirical CDF of u on 2025 weeks
10-18. The map is monotone per player-stat, so draw ordering (hence every correlation between legs) is unchanged;
only the single-leg probabilities move. Held-out 2026 weeks are scored by experiments/parlay.py --validate.

    python experiments/calibrate_marginals.py      # writes ../zoo_out/cache/pit.json
"""
import json, os, sys, warnings, sqlite3
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo, sim, parlay

STATS = ["receptions", "receiving_yards", "rushing_yards", "passing_yards", "fantasy_points_ppr"]
PIT_CACHE = os.path.join(zoo.CACHE, "pit.json")
KNOTS = np.linspace(0, 1, 101)


def main():
    df, sc = zoo.load()
    inj = pd.read_sql("select * from weekly_injury_reports", sqlite3.connect(os.path.join(zoo.ROOT, "data", "nfl_stats.db")))
    parlay.load_beta()
    sim.N = 2000
    rng = np.random.default_rng(7)
    pits = {}
    for season, week in [(2025, w) for w in range(10, 19)]:
        act = df[(df.season == season) & (df.week == week)].set_index(["team", "player_id"])
        sims = parlay.simulate_week(df, sc, inj, season, week, rng=rng, verbose=False, calibrate=False)
        for key, (res, pool) in sims.items():
            for team in key:
                for _, r in pool[team].iterrows():
                    pid = r.player_id
                    if pid not in res or (team, pid) not in act.index:
                        continue
                    for st in STATS:
                        if r.position_group != "QB" and st == "passing_yards":
                            continue
                        x = res[pid][st]
                        a = act.at[(team, pid), st]
                        lo, hi = (x < a).mean(), (x <= a).mean()
                        pits.setdefault(f"{r.position_group}|{st}", []).append(lo + (hi - lo) * rng.random())  # randomized for ties
    maps = {}
    for k, u in pits.items():
        if len(u) < 150:
            continue
        u = np.sort(np.array(u))
        maps[k] = [float(np.quantile(u, q)) for q in KNOTS]  # G^-1 on a 101-point grid
        print(f"{k:<28} n={len(u):<5} median PIT {np.median(u):.3f}  (0.5 = calibrated)")
    json.dump(maps, open(PIT_CACHE, "w"))
    print("wrote", PIT_CACHE)


if __name__ == "__main__":
    main()
