"""
Fit the simulator's shared game-level factors (pace, offensive efficiency) so simulated teammates are as correlated as
real teammates. Fit on 2025 weeks 10-18 only; 2026 weeks stay untouched for experiments/parlay.py --validate.

Targets (pooled over team-games, actual residual = actual - simulated mean, bias removed):
  sd of team plays / passing yards / rushing yards, correlation of the two teams' plays in a game, correlation of a
  team's passing and rushing yards, and player-level residual correlations QB-WR1, QB-RB1, WR1-WR2.
Method: coordinate descent over (pace_g, pace_t, pass_eff, rush_eff, rho), loss = squared log sd ratios + 4 x squared
correlation gaps.

    python experiments/calibrate_sim.py
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo, sim, parlay

CAL = [(2025, w) for w in range(10, 19)]
GRID = dict(poss=[0, .05, .1, .15, .2, .25], pace_g=[0, .03, .06, .09, .12, .16], pace_t=[0, .03, .06, .09, .12], pass_eff=[0, .08, .16, .24, .32],
            rush_eff=[0, .08, .16, .24, .32, .4], rho=[-.3, 0, .3, .6, .9])


def prepare(df, sc, inj):
    tasks, act_all = [], {}
    for season, week in CAL:
        cut = season * 100 + week
        before = df[df.season * 100 + df.week < cut]
        pl, tp, _ = sim.params(before)
        pool = parlay.pools(df, inj, season, week)
        games, s = parlay.games_for(sc, df, season, week)
        act = df[(df.season == season) & (df.week == week)].set_index(["team", "player_id"])
        tot = df[(df.season == season) & (df.week == week)].groupby("team").agg(
            pass_y=("passing_yards", "sum"), rush_y=("rushing_yards", "sum"), att=("attempts", "sum"), car=("carries", "sum"))
        for t, o in games:
            if t not in tp or o not in tp or t not in pool or o not in pool or t not in tot.index or o not in tot.index:
                continue
            try:
                imp = {x: (s.at[x, "total_line"] + s.at[x, "team_spread_line"]) / 2 for x in (t, o)}
            except KeyError:
                continue
            if any(np.isnan(v) for v in imp.values()):
                continue
            tasks.append(dict(teams=[t, o], pl=pl, tp=tp, pool=pool, imp=imp, act=act, tot=tot))
    return tasks


def stats(tasks, N=500, seed=0):
    rng = np.random.default_rng(seed)
    sim.N = N
    R = dict(plays=[], pass_y=[], rush_y=[], var=dict(plays=[], pass_y=[], rush_y=[]), cross_plays=[], pr_cov=[], pairs={k: ([], []) for k in ("qb_wr", "qb_rb", "wr_wr")})
    sim_c = {k: [] for k in R["pairs"]}
    emp = dict(plays=[], pass_y=[], rush_y=[], cross=[], pair={k: ([], []) for k in R["pairs"]})
    means = []
    for g in tasks:
        t, o = g["teams"]
        res = sim.sim_game(rng, g["teams"], {t: g["pool"][t], o: g["pool"][o]}, g["tp"], g["pl"], g["imp"])
        row = {}
        for x in (t, o):
            T = res[("team", x)]
            for k in ("plays", "pass_y", "rush_y"):
                R["var"][k].append(np.var(T[k]))
            R["pr_cov"].append(np.cov(T["pass_y"], T["rush_y"])[0, 1])
            A = g["tot"].loc[x]
            actual = dict(plays=A.att + A.car, pass_y=A.pass_y, rush_y=A.rush_y)
            row[x] = {k: (actual[k], float(np.mean(T[k]))) for k in actual}
        R["cross_plays"].append(np.corrcoef(res[("team", t)]["plays"], res[("team", o)]["plays"])[0, 1])
        means.append(row)
        for x in (t, o):
            p = g["pool"][x]
            have = [pid for pid in p.player_id if pid in res and (x, pid) in g["act"].index]
            def top(pos, st):
                return sorted([(np.mean(res[pid][st]), pid) for pid in have if p[p.player_id == pid].position_group.iloc[0] == pos])[::-1]
            qb, wr, rb = top("QB", "passing_yards"), top("WR", "receiving_yards"), top("RB", "rushing_yards")
            def add(name, a, b):
                (pa, sa), (pb, sb) = a, b
                sim_c[name].append(np.corrcoef(res[pa][sa], res[pb][sb])[0, 1])
                emp["pair"][name][0].append(g["act"].at[(x, pa), sa] - np.mean(res[pa][sa]))
                emp["pair"][name][1].append(g["act"].at[(x, pb), sb] - np.mean(res[pb][sb]))
            if qb and wr: add("qb_wr", (qb[0][1], "passing_yards"), (wr[0][1], "receiving_yards"))
            if qb and rb: add("qb_rb", (qb[0][1], "passing_yards"), (rb[0][1], "rushing_yards"))
            if len(wr) > 1: add("wr_wr", (wr[0][1], "receiving_yards"), (wr[1][1], "receiving_yards"))
    out = {}
    res_ = {k: np.array([r[x][k][0] - r[x][k][1] for r in means for x in r]) for k in ("plays", "pass_y", "rush_y")}
    res_ = {k: v - v.mean() for k, v in res_.items()}
    for k in res_:
        out[f"sd_{k}"] = (np.sqrt(np.mean(R["var"][k])), np.sqrt(np.mean(res_[k] ** 2)))
    pairs = [(r[a][("plays")][0] - r[a]["plays"][1], r[b]["plays"][0] - r[b]["plays"][1]) for r in means for a, b in [tuple(r)]]
    pa, pb = np.array(pairs).T
    out["cross_plays"] = (float(np.mean(R["cross_plays"])), float(np.corrcoef(pa, pb)[0, 1]))
    out["corr_pr"] = (float(np.mean(R["pr_cov"]) / np.sqrt(np.mean(R["var"]["pass_y"]) * np.mean(R["var"]["rush_y"]))),
                      float(np.mean(res_["pass_y"] * res_["rush_y"]) / np.sqrt(np.mean(res_["pass_y"] ** 2) * np.mean(res_["rush_y"] ** 2))))
    for k in sim_c:
        a, b = np.array(emp["pair"][k][0]), np.array(emp["pair"][k][1])
        out[f"corr_{k}"] = (float(np.nanmean(sim_c[k])), float(np.corrcoef(a, b)[0, 1]))
    return out


def loss(o):
    l = 0.0
    for k, (s, e) in o.items():
        l += (np.log(s / e) ** 2) if k.startswith("sd_") else 4 * (s - e) ** 2
    return l


def main():
    import sqlite3
    df, sc = zoo.load()
    inj = pd.read_sql("select * from weekly_injury_reports", sqlite3.connect(os.path.join(zoo.ROOT, "data", "nfl_stats.db")))
    parlay.load_beta()
    tasks = prepare(df, sc, inj)
    print(f"{len(tasks)} calibration games", flush=True)
    sim.SHARED.update(pace_g=0, pace_t=0, poss=0, pass_eff=0, rush_eff=0, rho=0)
    o = stats(tasks)
    best = loss(o)
    print("start (no shared factors): loss", round(best, 3), {k: tuple(round(x, 2) for x in v) for k, v in o.items()}, flush=True)
    for rnd in range(2):
        for k, vals in GRID.items():
            for v in vals:
                if v == sim.SHARED[k]:
                    continue
                old = sim.SHARED[k]
                sim.SHARED[k] = v
                l = loss(stats(tasks))
                if l < best - 1e-4:
                    best = l
                else:
                    sim.SHARED[k] = old
            print(f"round {rnd} {k}={sim.SHARED[k]}  loss {best:.3f}", flush=True)
    o = stats(tasks, N=1500, seed=1)
    print("\nfitted:", sim.SHARED, "loss", round(loss(o), 3))
    print(f"{'target':<14}{'simulated':>11}{'actual':>9}")
    for k, (s, e) in o.items():
        print(f"{k:<14}{s:>11.2f}{e:>9.2f}")
    json.dump(sim.SHARED, open(os.path.join(zoo.CACHE, "shared.json"), "w"))


if __name__ == "__main__":
    main()
