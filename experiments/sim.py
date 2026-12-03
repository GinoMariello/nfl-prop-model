"""
Play-level Monte Carlo game simulator, scored on the experiments/zoo.py frame.

Per game, N=1500 simulated games. Both teams play 11 drives each, alternating. Every drive:
  * the score changes (TD / FG / none) with probabilities set so a team's expected points = its implied total
    (game total and spread from the schedule), so the score state evolves like a real game;
  * the team runs Poisson(plays per drive) plays; each play is a pass with probability
    sigmoid(base_pass_rate_logit + beta_q * (opponent score - own score)/10), beta fitted on nflverse play-by-play.
    A team that falls behind throws more -- this is the shared "game script" that correlates teammates.
After the drives: pass plays are split over players by target share, completions by catch rate, yards per catch
(gamma); carries by carry share, yards per carry (gamma); TD scorers by share; PPR fantasy points from the pieces.
Every player parameter comes from games strictly before the simulated week.

    python experiments/sim.py            # writes ../zoo_out/sim.csv and prints correlation checks
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo

N = 1500
POOL_CARRY_SHARE = 0.94  # measured: carries by QB/RB/WR/TE in the pool / team carries, 2025 wk10-18
DRIVES = 11
HL = 6.0
SHARED = dict(pace_g=0.0, pace_t=0.0, poss=0.0, pass_eff=0.0, rush_eff=0.0, rho=0.0, pr_shift=0.0)  # game-level factors; fitted by experiments/calibrate_sim.py
BETA = {1: 0.10, 2: 0.15, 3: 0.20, 4: 0.40}  # logit of pass rate per 10 points trailing, refit from pbp in fit_script()


def fit_script():
    """beta per quarter: logit(pass) ~ (opponent - own score)/10 on neutral downs (1-3), nflverse pbp 2024-2025."""
    import nfl_data_py as nfl
    from sklearn.linear_model import LogisticRegression
    p = nfl.import_pbp_data([2024, 2025], columns=["game_id", "qtr", "down", "score_differential", "pass", "rush", "play_type"])
    p = p[(p.down.isin([1, 2, 3])) & (p["pass"] + p["rush"] == 1) & p.score_differential.notna()]
    out = {}
    for q in (1, 2, 3, 4):
        x = p[p.qtr == q]
        sd = (-x.score_differential.clip(-21, 21) / 10).values.reshape(-1, 1)
        out[q] = float(LogisticRegression(C=100).fit(sd, x["pass"]).coef_[0][0])
    return out


def ewm_w(n):
    return 0.5 ** (np.arange(n)[::-1] / HL)


def params(before):
    """Per-player and per-team simulation inputs from completed games."""
    b = before.copy()
    tm = b.groupby(["team", "season", "week"]).agg(t_tgt=("targets", "sum"), t_car=("carries", "sum"), t_att=("attempts", "sum")).reset_index()
    b = b.merge(tm, on=["team", "season", "week"])
    b = b.sort_values(["player_id", "season", "week"])
    pr = {}
    for pid, d in b.groupby("player_id"):
        w = ewm_w(len(d))
        s = lambda num, den: (num * w).sum() / max((den * w).sum(), 1e-9)
        tg, ca, at = d.targets.values, d.carries.values, d.attempts.values
        pr[pid] = dict(
            tshare=s(tg, d.t_tgt.values), cshare=s(ca, d.t_car.values), ashare=s(at, d.t_att.values),
            tg_w=(tg * w).sum(), rec_w=(d.receptions.values * w).sum(), ry_w=(d.receiving_yards.values * w).sum(),
            car_w=(ca * w).sum(), cy_w=(d.rushing_yards.values * w).sum(), pos=d.position_group.iloc[-1])
    pl = pd.DataFrame.from_dict(pr, orient="index")
    pos_rec = b.groupby("position_group").apply(lambda x: pd.Series({
        "catch": x.receptions.sum() / max(x.targets.sum(), 1), "ypr": x.receiving_yards.sum() / max(x.receptions.sum(), 1)}))
    pl["catch"] = (pl.rec_w + 15 * pl.pos.map(pos_rec.catch)) / (pl.tg_w + 15)
    pl["ypr"] = (pl.ry_w + 10 * pl.pos.map(pos_rec.ypr)) / (pl.rec_w + 10)
    ypc0 = b.rushing_yards.sum() / max(b.carries.sum(), 1)
    pl["ypc"] = (pl.cy_w + 30 * ypc0) / (pl.car_w + 30)
    teams = tm.sort_values(["team", "season", "week"]).copy()
    teams["plays"] = teams.t_att + teams.t_car
    teams["pr"] = teams.t_att / teams.plays.clip(lower=1)
    lg_plays, lg_pr = teams.plays.mean(), teams.pr.mean()
    tp = {}
    for t, d in teams.groupby("team"):
        d = d.tail(16)
        w = ewm_w(len(d))
        n = min(len(d), 12)
        tp[t] = dict(plays=((d.plays.values * w).sum() / w.sum() * n + 4 * lg_plays) / (n + 4),
                     pr=((d.pr.values * w).sum() / w.sum() * n + 4 * lg_pr) / (n + 4))
    return pl, tp, b


def sim_game(rng, teams, spec, tp, pl, implied):
    """teams: [A, B]; spec: {team: DataFrame(player_id, position_group)}. Returns {player_id: dict(stat -> N-vector)}."""
    score = {teams[0]: np.zeros(N), teams[1]: np.zeros(N)}
    npass = {t: np.zeros(N) for t in teams}
    nrun = {t: np.zeros(N) for t in teams}
    tds = {t: np.zeros(N) for t in teams}
    S = SHARED
    zg = rng.standard_normal(N)  # shared by both teams: the game's pace
    zs = rng.standard_normal(N)  # possession split: one team gets the clock, the other loses it
    pace, eff_p, eff_r = {}, {}, {}
    for i, t in enumerate(teams):
        sg = 1.0 if i == 0 else -1.0
        pace[t] = np.exp(S["pace_g"] * zg + S["pace_t"] * rng.standard_normal(N) + S["poss"] * sg * zs
                         - 0.5 * (S["pace_g"] ** 2 + S["pace_t"] ** 2 + S["poss"] ** 2))
        z1 = rng.standard_normal(N)
        z2 = S["rho"] * z1 + np.sqrt(1 - S["rho"] ** 2) * rng.standard_normal(N)
        eff_p[t] = np.exp(S["pass_eff"] * z1 - 0.5 * S["pass_eff"] ** 2)  # team-game offensive efficiency, passing
        eff_r[t] = np.exp(S["rush_eff"] * z2 - 0.5 * S["rush_eff"] ** 2)  # ... and rushing, correlated with passing
    for d in range(DRIVES):
        q = 1 + (d * 4) // DRIVES
        for i, t in enumerate(teams):
            o = teams[1 - i]
            lam = tp[t]["plays"] / DRIVES * pace[t]
            n = rng.poisson(lam, N).clip(1)
            base = np.log(tp[t]["pr"] / (1 - tp[t]["pr"])) + S["pr_shift"]  # pr_shift centres the mean pass rate (game-script logit is nonlinear)
            lead = (score[o] - score[t]) / 10.0
            pp = 1 / (1 + np.exp(-(base + BETA[q] * lead.clip(-2.1, 2.1))))
            k = rng.binomial(n, pp)
            npass[t] += k
            nrun[t] += n - k
            e = implied[t] / DRIVES
            pf = 0.10
            pt = np.clip((e - 3 * pf) / 7, 0.02, 0.6)
            u = rng.random(N)
            td = u < pt
            fg = (u >= pt) & (u < pt + pf)
            tds[t] += td
            score[t] += 7 * td + 3 * fg
    out = {}
    for t in teams:
        pls = spec[t]
        ids = pls.player_id.values
        P = pl.reindex(ids)
        ts = P.tshare.fillna(0).values
        cs = P.cshare.fillna(0).values
        as_ = P.ashare.fillna(0).values
        ts = ts / max(ts.sum() / 0.97, 1) if ts.sum() > 0.97 else ts
        cs = cs / cs.sum() * POOL_CARRY_SHARE if cs.sum() > 0 else cs  # pool players take ~94% of team carries; shares summed to ~92% and leaked carries
        tg = _multi(rng, npass[t], ts)
        ca = _multi(rng, nrun[t], cs)
        comp = rng.binomial(tg.astype(int), np.clip(P.catch.fillna(0.6).values, 0.2, 0.9)[:, None])
        ry = rng.gamma(np.maximum(comp, 1e-9) * 1.5, (P.ypr.fillna(10).values / 1.5)[:, None] * eff_p[t][None, :]) * (comp > 0)
        cy = rng.gamma(np.maximum(ca, 1e-9) * 1.1, (P.ypc.fillna(4.2).values / 1.1)[:, None] * eff_r[t][None, :]) * (ca > 0)
        pass_td = rng.binomial(tds[t].astype(int), 0.58)
        rush_td = tds[t] - pass_td
        rec_td = _multi(rng, pass_td, ts / max(ts.sum(), 1e-9)) if ts.sum() > 0 else np.zeros_like(tg)
        run_td = _multi(rng, rush_td, cs / max(cs.sum(), 1e-9)) if cs.sum() > 0 else np.zeros_like(tg)
        qb_share = as_ / max(as_.sum(), 1e-9) if as_.sum() > 0 else as_
        team_pass_y = ry.sum(0)
        out[("team", t)] = dict(pass_y=team_pass_y, rush_y=cy.sum(0), plays=npass[t] + nrun[t], runs=nrun[t], pool_car=ca.sum(0))
        for j, pid in enumerate(ids):
            pys = team_pass_y * qb_share[j]
            fp = comp[j] + 0.1 * (ry[j] + cy[j]) + 6 * (rec_td[j] + run_td[j]) + 0.04 * pys + 4 * pass_td * qb_share[j]
            out[pid] = dict(carries=ca[j], receptions=comp[j], receiving_yards=ry[j], rushing_yards=cy[j], passing_yards=pys,
                            fantasy_points_ppr=fp, team=t)
    return out


def _multi(rng, n, p):
    """Sequential-binomial multinomial over players (+ an 'other' remainder) for vector n of shape (N,)."""
    n = n.astype(int)
    out = np.zeros((len(p), len(n)))
    rem = n.copy()
    left = 1.0
    for j, pj in enumerate(p):
        pr = 0.0 if left <= 1e-12 else min(1.0, pj / left)
        out[j] = rng.binomial(rem, pr)
        rem = rem - out[j].astype(int)
        left -= pj
    return out


def main():
    global BETA
    BETA = fit_script()
    print("pass-rate beta per quarter (per 10 pts trailing):", {k: round(v, 3) for k, v in BETA.items()}, flush=True)
    df, sc = zoo.load()
    rng = np.random.default_rng(0)
    rows, joint = [], []
    t0 = time.time()
    for season, week in zoo.EVAL:
        cut = season * 100 + week
        before = df[df.season * 100 + df.week < cut]
        act = df[(df.season == season) & (df.week == week) & df.position_group.isin(zoo.POS)].drop_duplicates("player_id")
        pl, tp, _ = params(before)
        s = sc[(sc.season == season) & (sc.week == week)].set_index("team")
        done = set()
        for _, g in act.groupby("team"):
            t = g.team.iloc[0]
            o = g.opponent_team.iloc[0]
            if (t, o) in done or (o, t) in done or t not in tp or o not in tp or o not in set(act.team):
                continue
            done.add((t, o))
            try:
                imp = {x: (s.at[x, "total_line"] + s.at[x, "team_spread_line"]) / 2 for x in (t, o)}
            except KeyError:
                continue
            if any(np.isnan(v) for v in imp.values()):
                continue
            spec = {t: g[["player_id", "position_group"]], o: act[act.team == o][["player_id", "position_group"]]}
            res = sim_game(rng, [t, o], spec, tp, pl, imp)
            for pid, st in res.items():
                if isinstance(pid, tuple):  # ("team", t) aggregates
                    continue
                a = act[act.player_id == pid].iloc[0]
                r = dict(player_id=pid, pos=a.position_group, season=season, week=week, team=st["team"])
                for k in ("receptions", "receiving_yards", "rushing_yards", "passing_yards", "fantasy_points_ppr"):
                    r[f"pred_{k}"] = float(np.mean(st[k]))
                    r[f"actual_{k}"] = a[k]
                rows.append(r)
                joint.append((season, week, st["team"], pid, a.position_group, st["passing_yards"], st["receiving_yards"], a.receiving_yards, a.passing_yards, np.mean(st["receiving_yards"]), np.mean(st["passing_yards"])))
        print(f"{season} w{week} done {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(zoo.OUT, "sim.csv"), index=False)
    print("wrote sim.csv", len(out))
    # joint realism: QB passing yards vs top-WR receiving yards, residual correlation (pre-game expectation removed)
    sim_c, act_qb, act_wr = [], [], []
    for (s, w, t), grp in pd.DataFrame(joint, columns=["s", "w", "t", "pid", "pos", "py", "ry", "a_ry", "a_py", "m_ry", "m_py"]).groupby(["s", "w", "t"]):
        qb = grp[grp.pos == "QB"].sort_values("m_py").tail(1)
        wr = grp[grp.pos == "WR"].sort_values("m_ry").tail(1)
        if qb.empty or wr.empty:
            continue
        sim_c.append(np.corrcoef(qb.py.iloc[0], wr.ry.iloc[0])[0, 1])
        act_qb.append(qb.a_py.iloc[0] - qb.m_py.iloc[0])
        act_wr.append(wr.a_ry.iloc[0] - wr.m_ry.iloc[0])
    print(f"QB passing yds vs WR1 receiving yds, residual correlation: simulated {np.nanmean(sim_c):.2f}  actual {np.corrcoef(act_qb, act_wr)[0, 1]:.2f}  (n={len(act_qb)} team-games)")


if __name__ == "__main__":
    main()
