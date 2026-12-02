"""
Same-game parlay pricer built on the play-level simulator (experiments/sim.py).

Legs in the same game are scored on the SAME simulated games, so correlation (game script, shared volume) is
inside the joint probability. Legs in different games are independent, so their probabilities multiply.

    python experiments/parlay.py 2026 13 "Chase recyds o75.5" "Burrow passyds o250.5" --price +450
    python experiments/parlay.py --validate

Leg = "<name fragment> <stat> <o|u><line>"; stat is one of rec, recyds, rushyds, passyds, fpts.
The player pool for a not-yet-played week is everyone who appeared for the team in its last 3 games, minus players
the injury report lists Out or Doubtful. Lines (game total / spread) come from schedule_context; if they are
missing the game uses 44 / 0 and the tool says so.
"""
import argparse, json, os, re, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo, sim

STATS = {"rec": "receptions", "recyds": "receiving_yards", "rushyds": "rushing_yards",
         "passyds": "passing_yards", "fpts": "fantasy_points_ppr"}
BETA_CACHE = os.path.join(zoo.CACHE, "beta.json")


SHARED_CACHE = os.path.join(zoo.CACHE, "shared.json")


def load_shared():
    """Game-level pace / efficiency factors fitted by experiments/calibrate_sim.py (zeros if never fitted)."""
    if os.path.exists(SHARED_CACHE):
        sim.SHARED.update(json.load(open(SHARED_CACHE)))


def load_beta():
    load_shared()
    if os.path.exists(BETA_CACHE):
        sim.BETA = {int(k): v for k, v in json.load(open(BETA_CACHE)).items()}
    else:
        sim.BETA = sim.fit_script()
        json.dump(sim.BETA, open(BETA_CACHE, "w"))


def pools(df, inj, season, week, k=3):
    """team -> players expected to play: appeared in the team's last k games, not Out/Doubtful this week."""
    cut = season * 100 + week
    b = df[(df.season * 100 + df.week < cut) & df.position_group.isin(zoo.POS)]
    out_ids = set(inj[(inj.season == season) & (inj.week == week) & inj.report_status.isin(["Out", "Doubtful"])].player_id)
    res = {}
    for team, d in b.groupby("team"):
        last = d[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).tail(k)
        d = d.merge(last, on=["season", "week"])
        keep = d.groupby("player_id").size()
        keep = keep[(keep >= 2) | d.groupby("player_id").apply(lambda x: (x.season * 100 + x.week).max() == (last.season * 100 + last.week).max())]
        p = d[d.player_id.isin(keep.index) & ~d.player_id.isin(out_ids)].sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
        lastg = d[(d.season == last.season.iloc[-1]) & (d.week == last.week.iloc[-1]) & (d.position_group == "QB")]
        qbs = lastg.set_index("player_id").attempts  # one starting QB: most attempts in the team's latest game
        p = p[(p.position_group != "QB") | (p.player_id == (qbs.idxmax() if len(qbs) else None))]
        res[team] = p[["player_id", "position_group", "player_name", "player_display_name"]]
    return res


def games_for(sc, df, season, week):
    s = sc[(sc.season == season) & (sc.week == week)]
    seen, out = set(), []
    for _, r in s.iterrows():
        k = frozenset((r.team, r.opponent))
        if k in seen:
            continue
        seen.add(k)
        out.append((r.team, r.opponent))
    return out, s.set_index("team")


PIT_CACHE = os.path.join(zoo.CACHE, "pit.json")
_PIT = {}


def calibrate_draws(res, pool):
    """Remap each player-stat's draws through the fitted PIT map (see calibrate_marginals.py). Monotone per player-stat,
    so orderings (and correlations) are preserved; single-leg probabilities are corrected."""
    if "m" not in _PIT:
        _PIT["m"] = json.load(open(PIT_CACHE)) if os.path.exists(PIT_CACHE) else {}
    maps = _PIT["m"]
    if not maps:
        return
    knots = np.linspace(0, 1, 101)
    for team, p in pool.items():
        for _, r in p.iterrows():
            if r.player_id not in res:
                continue
            for st, x in list(res[r.player_id].items()):
                m = maps.get(f"{r.position_group}|{st}")
                if m is None or not isinstance(x, np.ndarray):
                    continue
                u = (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / len(x)  # rank -> (0,1)
                u2 = np.interp(u, knots, m)  # G^-1(u)
                res[r.player_id][st] = np.quantile(x, np.clip(u2, 0, 1))


def simulate_week(df, sc, inj, season, week, only=None, rng=None, verbose=True, calibrate=False):
    """-> {frozenset(teams): (res, pool)} with res[pid][stat] = N simulated values."""
    cut = season * 100 + week
    before = df[df.season * 100 + df.week < cut]
    pl, tp, _ = sim.params(before)
    pool = pools(df, inj, season, week)
    games, s = games_for(sc, df, season, week)
    out = {}
    for t, o in games:
        if only and not ({t, o} & only):
            continue
        if t not in tp or o not in tp or t not in pool or o not in pool:
            continue
        imp, warn = {}, False
        for x in (t, o):
            tot, spr = s.at[x, "total_line"], s.at[x, "team_spread_line"]
            if pd.isna(tot) or pd.isna(spr):
                tot, spr, warn = 44.0, 0.0, True
            imp[x] = (tot + spr) / 2
        if warn and verbose:
            print(f"  note: no game total/spread for {t}-{o}; using 44 / 0")
        res = sim.sim_game(rng, [t, o], {t: pool[t], o: pool[o]}, tp, pl, imp)
        if calibrate:
            calibrate_draws(res, {t: pool[t], o: pool[o]})
        out[frozenset((t, o))] = (res, pool)
    return out


def parse_leg(txt):
    m = re.match(r"^(.*?)\s+(rec|recyds|rushyds|passyds|fpts)\s+([ou])\s*([0-9.]+)$", txt.strip(), re.I)
    if not m:
        raise SystemExit(f"can't parse leg: {txt!r}  (want '<name> <stat> <o|u><line>', e.g. 'Chase recyds o75.5')")
    return m.group(1).strip(), STATS[m.group(2).lower()], m.group(3).lower(), float(m.group(4))


def find_player(sims, name):
    hits = []
    for key, (res, pool) in sims.items():
        for team, p in pool.items():
            for _, r in p.iterrows():
                if name.lower() in str(r.player_display_name).lower() and r.player_id in res:
                    hits.append((key, r.player_id, r.player_display_name, team))
    if len(hits) != 1:
        raise SystemExit(f"'{name}' matched {len(hits)} players: {[h[2] for h in hits][:6]}" if hits else f"no player matching '{name}' in this week's games")
    return hits[0]


def american(p):
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


def price_parlay(sims, legs):
    by_game, rows = {}, []
    for txt in legs:
        name, stat, side, line = parse_leg(txt)
        key, pid, disp, team = find_player(sims, name)
        x = sims[key][0][pid][stat]
        hit = x > line if side == "o" else x < line
        by_game.setdefault(key, []).append(hit)
        rows.append((disp, team, stat, side, line, hit.mean(), float(np.mean(x))))
    joint, group_p = 1.0, []
    for key, hs in by_game.items():
        g = np.logical_and.reduce(hs).mean()
        group_p.append(g)
        joint *= g
    indep = float(np.prod([r[5] for r in rows]))
    return rows, joint, indep


def show(rows, joint, indep, price, n):
    print(f"\n{'leg':<46}{'sim mean':>10}{'P(hit)':>9}")
    for disp, team, stat, side, line, p, mean in rows:
        print(f"{disp + ' (' + team + ') ' + stat + ' ' + ('over' if side == 'o' else 'under') + ' ' + str(line):<46}{mean:>10.1f}{p:>9.1%}")
    se = np.sqrt(max(joint * (1 - joint), 1e-9) / n)
    print(f"\nparlay probability   {joint:.2%}  (sim error +/-{se:.2%})   fair odds {american(min(max(joint, 1e-4), 0.9999)):+.0f}")
    print(f"if legs independent  {indep:.2%}   -> correlation lift x{joint / indep:.2f}" if indep > 0 else "")
    if price:
        dec = float(price) if "." in price and not price.startswith(("+", "-")) else (1 + float(price) / 100 if float(price) > 0 else 1 + 100 / -float(price))
        print(f"price {price}: pays {dec:.2f}x, expected value {joint * dec - 1:+.1%} per unit staked")


def validate(weeks=None, label="", shared=None, calibrate=False):
    """Pairs lined at the simulator's own medians (marginal ~50%), so any edge is correlation, not line shopping."""
    df, sc = zoo.load()
    inj = pd.read_sql("select * from weekly_injury_reports", __import__("sqlite3").connect(os.path.join(zoo.ROOT, "data", "nfl_stats.db")))
    load_beta()
    if shared is not None:
        sim.SHARED.update(shared)
    sim.N = 4000
    rng = np.random.default_rng(1)
    recs = []
    for season, week in (weeks or zoo.EVAL):
        act = df[(df.season == season) & (df.week == week)].set_index(["team", "player_id"])
        sims = simulate_week(df, sc, inj, season, week, rng=rng, verbose=False, calibrate=calibrate)
        for key, (res, pool) in sims.items():
            for team in key:
                p = pool[team]
                have = [pid for pid in p.player_id if pid in res and (team, pid) in act.index]
                def top(pos, stat):
                    c = [(np.mean(res[pid][stat]), pid) for pid in have if p[p.player_id == pid].position_group.iloc[0] == pos]
                    return sorted(c)[::-1]
                qb, wr, rb = top("QB", "passing_yards"), top("WR", "receiving_yards"), top("RB", "rushing_yards")
                pairs = []
                if qb and wr:
                    pairs.append(("QB pass o + WR1 rec o", (qb[0][1], "passing_yards", "o"), (wr[0][1], "receiving_yards", "o")))
                if len(wr) > 1:
                    pairs.append(("WR1 rec o + WR2 rec o", (wr[0][1], "receiving_yards", "o"), (wr[1][1], "receiving_yards", "o")))
                if qb and rb:
                    pairs.append(("QB pass o + RB1 rush o", (qb[0][1], "passing_yards", "o"), (rb[0][1], "rushing_yards", "o")))
                    pairs.append(("QB pass u + RB1 rush o", (qb[0][1], "passing_yards", "u"), (rb[0][1], "rushing_yards", "o")))
                for name, a, b in pairs:
                    h, ps, act_hit = [], [], []
                    pending = []
                    for pid, stat, side in (a, b):
                        x = res[pid][stat]
                        line = np.floor(np.median(x)) + 0.5
                        h.append(x > line if side == "o" else x < line)
                        actual = act.at[(team, pid), stat]
                        act_hit.append(bool(actual > line if side == "o" else actual < line))
                        ps.append(h[-1].mean())
                    recs.append(dict(pair=name, p_joint=np.logical_and(*h).mean(), p_indep=ps[0] * ps[1], hit=all(act_hit),
                                     p_a=ps[0], p_b=ps[1], hit_a=act_hit[0], hit_b=act_hit[1]))
    r = pd.DataFrame(recs)
    r.to_csv(os.path.join(zoo.OUT, f"_parlay_validation{label}.csv"), index=False)
    eps = 1e-3
    ll = lambda p, y: -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(1 - np.clip(p, eps, 1 - eps))).mean()
    br = lambda p, y: ((p - y) ** 2).mean()
    print(f"[{label or 'all weeks'}] shared factors: {sim.SHARED}")
    print(f"{'pair type':<26}{'n':>5}{'realized':>10}{'sim joint':>11}{'independent':>13}{'logloss sim':>13}{'logloss indep':>15}{'brier sim':>11}{'brier indep':>13}")
    for name, g in list(r.groupby("pair")) + [("ALL", r)]:
        y = g.hit.astype(float).values
        print(f"{name:<26}{len(g):>5}{y.mean():>10.1%}{g.p_joint.mean():>11.1%}{g.p_indep.mean():>13.1%}"
              f"{ll(g.p_joint.values, y):>13.4f}{ll(g.p_indep.values, y):>15.4f}{br(g.p_joint.values, y):>11.4f}{br(g.p_indep.values, y):>13.4f}")
    print("correlation lift = P(both) / (P(a) x P(b)), which removes any bias in the single-leg probabilities:")
    for name, g in r.groupby("pair"):
        lr = g.hit.mean() / (g.hit_a.mean() * g.hit_b.mean())
        ls = g.p_joint.mean() / (g.p_a.mean() * g.p_b.mean())
        print(f"  {name:<26} realized x{lr:.2f}   simulated x{ls:.2f}")
    print("marginal check (legs are lined at the simulator's median, so each should hit ~50%): "
          f"simulated {np.concatenate([r.p_a, r.p_b]).mean():.1%}, realized {np.concatenate([r.hit_a, r.hit_b]).astype(float).mean():.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("season", nargs="?", type=int)
    ap.add_argument("week", nargs="?", type=int)
    ap.add_argument("legs", nargs="*")
    ap.add_argument("--price")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    if a.validate:
        held = [(2026, w) for w in range(2, 13)]
        validate(held, "_2026_nopit", calibrate=False)
        return validate(held, "_2026_pit", calibrate=True)
    if not (a.season and a.week and a.legs):
        raise SystemExit(__doc__)
    import sqlite3
    df, sc = zoo.load()
    inj = pd.read_sql("select * from weekly_injury_reports", sqlite3.connect(os.path.join(zoo.ROOT, "data", "nfl_stats.db")))
    load_beta()
    sim.N = a.n
    names = [parse_leg(l)[0] for l in a.legs]
    # simulate every game this week once (cheap), then price the legs
    sims = simulate_week(df, sc, inj, a.season, a.week, rng=np.random.default_rng(0))
    if not sims:
        raise SystemExit(f"no games found for {a.season} week {a.week} in schedule_context (scrape the schedule first)")
    rows, joint, indep = price_parlay(sims, a.legs)
    show(rows, joint, indep, a.price, a.n)


if __name__ == "__main__":
    main()
