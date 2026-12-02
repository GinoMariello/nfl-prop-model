"""Models for experiments/zoo.py. Each takes a Ctx and returns player_id + pred_<stat> (optionally q10..q90 columns)."""
import numpy as np, pandas as pd, torch
import GbmProjections as G

FEATS = G.FEATURES
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _out(ctx, preds):
    o = pd.DataFrame({"player_id": ctx.test.player_id.values})
    for k, v in preds.items():
        o[k] = v
    return o


def _xy(ctx, st):
    return ctx.train[FEATS], ctx.train[st].fillna(0.0).values, ctx.test[FEATS]


def _filled(ctx):
    """Train/test matrices with NaN -> train median, standardized (for linear / GLM models)."""
    med = ctx.train[FEATS].median()
    a = ctx.train[FEATS].fillna(med).fillna(0.0)
    b = ctx.test[FEATS].fillna(med).fillna(0.0)
    mu, sd = a.mean(), a.std().replace(0, 1)
    return ((a - mu) / sd).values, ((b - mu) / sd).values


# ----------------------------------------------------------------------------- reference / baselines
def last5(ctx):
    h = ctx.hist.sort_values(["season", "week"]).groupby("player_id").tail(5).groupby("player_id")[ctx.stats].mean()
    t = ctx.test[["player_id"]].merge(h, left_on="player_id", right_index=True, how="left")
    return _out(ctx, {f"pred_{s}": t[s].values for s in ctx.stats})


def gbm_ref(ctx):
    """Production GbmProjections.gbm_project_week, unchanged."""
    t = list(zip(ctx.act.player_id, ctx.act.opponent_team))
    o = G.gbm_project_week(ctx.before, ctx.sc, ctx.pos, ctx.season, ctx.week, t, ctx.stats)
    return o.drop(columns="player_name")


# ----------------------------------------------------------------------------- 1. boosters
def _boost(make):
    def fn(ctx):
        p = {}
        for st in ctx.stats:
            X, y, T = _xy(ctx, st)
            m = make()
            m.fit(X, y)
            p[f"pred_{st}"] = np.clip(m.predict(T), 0, None)
        return _out(ctx, p)
    return fn


def lgbm_l1():
    import lightgbm as lgb
    return _boost(lambda: lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                                            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                            random_state=0, verbose=-1, n_jobs=4))


def xgb_l1():
    import xgboost as xgb
    return _boost(lambda: xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=300, learning_rate=0.05, max_depth=4,
                                           min_child_weight=20, subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=4))


def cat_l1():
    import catboost as cb
    return _boost(lambda: cb.CatBoostRegressor(loss_function="MAE", iterations=400, learning_rate=0.05, depth=5,
                                               random_seed=0, verbose=0, thread_count=4))


# ----------------------------------------------------------------------------- 3. Poisson GLM
def glm_poisson(ctx):
    from sklearn.linear_model import PoissonRegressor
    A, B = _filled(ctx)
    p = {}
    for st in ctx.stats:
        y = np.clip(ctx.train[st].fillna(0.0).values, 0, None)
        m = PoissonRegressor(alpha=1.0, max_iter=500).fit(A, y)
        p[f"pred_{st}"] = m.predict(B)
    return _out(ctx, p)


# ----------------------------------------------------------------------------- 4. quantile GBM (distribution)
def qgbm(ctx):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    p = {}
    for st in ctx.stats:
        X, y, T = _xy(ctx, st)
        for q in QS:
            m = H(loss="quantile", quantile=q, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=0).fit(X, y)
            p[f"q{int(q * 100)}_{st}"] = np.clip(m.predict(T), 0, None)
        p[f"pred_{st}"] = p[f"q50_{st}"]
    return _out(ctx, p)


# ----------------------------------------------------------------------------- 2. Bayesian
def bayes_ridge(ctx):
    """Bayesian linear regression (sklearn BayesianRidge: evidence-maximised prior on the weights)."""
    from sklearn.linear_model import BayesianRidge
    A, B = _filled(ctx)
    p = {}
    for st in ctx.stats:
        m = BayesianRidge().fit(A, ctx.train[st].fillna(0.0).values)
        p[f"pred_{st}"] = np.clip(m.predict(B), 0, None)
    return _out(ctx, p)


def hier_eb(ctx):
    """Normal-normal hierarchical model, empirical Bayes: player true mean ~ N(position mean, tau^2); each game ~
    N(player mean, sigma^2). Posterior mean = (n*xbar/sigma^2 + mu/tau^2)/(n/sigma^2 + 1/tau^2). Game weights decay
    (half-life 8 games) so form can drift; sigma^2/tau^2 by method of moments on the history."""
    h = ctx.hist.sort_values(["season", "week"])
    p = {}
    for st in ctx.stats:
        g = h.groupby("player_id")[st]
        sig2 = g.var().mean()
        mu = h[st].mean()
        w_all = {}
        post = {}
        for pid, y in g:
            y = y.values.astype(float)
            n = len(y)
            w = 0.5 ** (np.arange(n)[::-1] / 8.0)
            neff = w.sum() ** 2 / (w ** 2).sum()
            w_all[pid] = (np.average(y, weights=w), neff)
        means = np.array([v[0] for v in w_all.values()]); neffs = np.array([v[1] for v in w_all.values()])
        tau2 = max(means.var() - sig2 * np.mean(1 / neffs), 1e-6)
        for pid, (xb, ne) in w_all.items():
            post[pid] = (ne * xb / sig2 + mu / tau2) / (ne / sig2 + 1 / tau2)
        p[f"pred_{st}"] = ctx.test.player_id.map(post).fillna(mu).values
    return _out(ctx, p)


# ----------------------------------------------------------------------------- 9. state space (local-level Kalman)
_Q = {}


def _kalman(y, q, r, mu0, p0):
    lvl, P = mu0, p0
    for v in y:
        P = P + q * r
        k = P / (P + r)
        lvl = lvl + k * (v - lvl)
        P = (1 - k) * P
    return lvl


def kalman(ctx):
    h = ctx.hist.sort_values(["season", "week"])
    p = {}
    for st in ctx.stats:
        r = h.groupby("player_id")[st].var().mean()
        mu0 = h[st].mean()
        p0 = max(h.groupby("player_id")[st].mean().var(), 1e-6)
        key = (ctx.pos, st)
        if key not in _Q:  # tune the drift ratio once, on data before the evaluation window
            tune = h[h.season * 100 + h.week < 202510]
            best = None
            for q in (0.01, 0.03, 0.1, 0.3):
                err = []
                for _, y in tune.groupby("player_id")[st]:
                    y = y.values
                    for i in range(3, len(y)):
                        err.append(abs(_kalman(y[:i], q, r, mu0, p0) - y[i]))
                if best is None or np.mean(err) < best[0]:
                    best = (np.mean(err), q)
            _Q[key] = best[1]
        q = _Q[key]
        lv = {pid: _kalman(y.values, q, r, mu0, p0) for pid, y in h.groupby("player_id")[st]}
        p[f"pred_{st}"] = ctx.test.player_id.map(lv).fillna(mu0).values
    return _out(ctx, p)


# ----------------------------------------------------------------------------- 6. structural usage model
def structural(ctx):
    """Usage x efficiency: team volume (regressed on game total/spread and recent team volume) x player share x
    shrunk efficiency. Point forecast = the expectation a Monte Carlo of the same components would converge to."""
    from sklearn.linear_model import LinearRegression
    b = ctx.before
    sc = ctx.sc
    pos, stats = ctx.pos, ctx.stats
    vol_col = {"WR": "attempts", "TE": "attempts", "QB": "attempts", "RB": "carries"}[pos]
    team_vol = b.groupby(["team", "season", "week"])[["attempts", "carries"]].sum().reset_index()
    team_vol["t"] = team_vol.season * 100 + team_vol.week
    team_vol = team_vol.sort_values(["team", "t"])
    team_vol["prev"] = team_vol.groupby("team")[vol_col].transform(lambda s: s.shift(1).ewm(halflife=4).mean())
    m = team_vol.merge(sc[["season", "week", "team", "total_line", "team_spread_line"]], on=["season", "week", "team"], how="left")
    m = m.dropna(subset=["prev", "total_line", "team_spread_line"])
    reg = LinearRegression().fit(m[["prev", "total_line", "team_spread_line"]], m[vol_col])
    last_prev = team_vol.groupby("team").apply(lambda d: d[vol_col].ewm(halflife=4).mean().iloc[-1])
    tgt = ctx.test[["player_id", "team", "total_line", "team_spread_line"]].copy()
    tgt["prev"] = tgt.team.map(last_prev)
    ok = tgt[["prev", "total_line", "team_spread_line"]].notna().all(axis=1)
    tgt["vol"] = np.where(ok, reg.predict(tgt[["prev", "total_line", "team_spread_line"]].fillna(0)), m[vol_col].mean())

    h = ctx.hist.sort_values(["season", "week"]).copy()
    tv = team_vol.set_index(["team", "season", "week"])
    h["team_vol"] = [tv[vol_col].get((t, s, w), np.nan) for t, s, w in zip(h.team, h.season, h.week)]

    def shrunk(num, den, k):
        """per-player ewm(num)/ewm(den), shrunk to the position ratio by k units of den."""
        prior = h[num].sum() / max(h[den].sum(), 1e-9)
        out = {}
        for pid, d in h.groupby("player_id"):
            wgt = 0.5 ** (np.arange(len(d))[::-1] / 8.0)
            nn, dd = (d[num].values * wgt).sum(), (d[den].values * wgt).sum()
            out[pid] = (nn + k * prior) / (dd + k)
        return out

    tid = ctx.test.player_id
    vol = tgt.set_index("player_id").vol
    pr = {}
    if pos in ("WR", "TE"):
        h["tv_pass"] = h.team_vol
        share = shrunk("targets", "tv_pass", 30)
        tg = tid.map(share).values * vol.reindex(tid).values
        rec = tg * tid.map(shrunk("receptions", "targets", 20)).values
        yds = rec * tid.map(shrunk("receiving_yards", "receptions", 15)).values
        pr = {"receptions": rec, "receiving_yards": yds}
        base_pts = rec + 0.1 * yds
    elif pos == "RB":
        h["tv_rush"] = h.team_vol
        share = shrunk("carries", "tv_rush", 30)
        car = tid.map(share).values * vol.reindex(tid).values
        ry = car * tid.map(shrunk("rushing_yards", "carries", 25)).values
        # receiving usage: targets per team game scale with team pass volume ~ per-game ewm
        pg = ctx.hist.sort_values(["season", "week"]).groupby("player_id")["receiving_yards"].apply(
            lambda s: s.ewm(halflife=6).mean().iloc[-1])
        recy = tid.map(pg).fillna(0).values
        pr = {"rushing_yards": ry, "receiving_yards": recy}
        pgr = ctx.hist.sort_values(["season", "week"]).groupby("player_id")["receptions"].apply(
            lambda s: s.ewm(halflife=6).mean().iloc[-1])
        base_pts = tid.map(pgr).fillna(0).values + 0.1 * (ry + recy)
    else:  # QB
        h["tv_pass"] = h.team_vol
        share = shrunk("attempts", "tv_pass", 20)
        att = tid.map(share).values * vol.reindex(tid).values
        py = att * tid.map(shrunk("passing_yards", "attempts", 60)).values
        pg = ctx.hist.sort_values(["season", "week"]).groupby("player_id")["rushing_yards"].apply(
            lambda s: s.ewm(halflife=6).mean().iloc[-1])
        ry = tid.map(pg).fillna(0).values
        pr = {"passing_yards": py}
        base_pts = 0.04 * py + 0.1 * ry
    # fantasy = yardage points + smoothed remainder (TDs, turnovers, 2pt)
    hh = ctx.hist.sort_values(["season", "week"]).copy()
    ppr = {"WR": hh.receptions + 0.1 * (hh.receiving_yards + hh.rushing_yards),
           "TE": hh.receptions + 0.1 * (hh.receiving_yards + hh.rushing_yards),
           "RB": hh.receptions + 0.1 * (hh.receiving_yards + hh.rushing_yards),
           "QB": 0.04 * hh.passing_yards + 0.1 * hh.rushing_yards}[pos]
    hh["resid"] = hh.fantasy_points_ppr - ppr
    rem = hh.groupby("player_id")["resid"].apply(lambda s: s.ewm(halflife=8).mean().iloc[-1])
    n = hh.groupby("player_id").size()
    k = 6.0
    mu = hh.resid.mean()
    rem_s = (rem * n + k * mu) / (n + k)
    pr["fantasy_points_ppr"] = np.asarray(base_pts) + tid.map(rem_s).fillna(mu).values
    out = {}
    for st in ctx.stats:
        v = np.asarray(pr[st], dtype=float)
        out[f"pred_{st}"] = np.clip(np.where(np.isnan(v), np.nanmean(v), v), 0, None)
    return _out(ctx, out)


# ----------------------------------------------------------------------------- 8. transformer over last 8 games
FORM = G.FORM
CTXC = ["is_home", "total_line", "team_spread_line", "implied_team_total", "opp_allowed_l8", "games_before", "same_team_as_last"]
L = 8


def _seq_tensors(rows):
    rows = rows.sort_values(["player_id", "t"]).reset_index(drop=True)
    F = rows[FORM].astype(float).values
    Fz = np.nan_to_num(F)
    pid = rows.player_id.values
    N = len(rows)
    X = np.zeros((N, L, len(FORM)), np.float32)
    M = np.zeros((N, L), bool)
    start = 0
    for i in range(N):
        if i > 0 and pid[i] != pid[i - 1]:
            start = i
        lo = max(start, i - L)
        k = i - lo
        if k:
            X[i, L - k:] = Fz[lo:i]
            M[i, L - k:] = True
    return rows, X, M


class _Net(torch.nn.Module):
    def __init__(self, nf, nc, ns, d=32):
        super().__init__()
        self.emb = torch.nn.Linear(nf, d)
        self.pos = torch.nn.Parameter(torch.zeros(L, d))
        layer = torch.nn.TransformerEncoderLayer(d, 4, 64, 0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, 2)
        self.ctx = torch.nn.Sequential(torch.nn.Linear(nc, d), torch.nn.ReLU())
        self.head = torch.nn.Sequential(torch.nn.Linear(2 * d, 64), torch.nn.ReLU(), torch.nn.Linear(64, ns))

    def forward(self, x, m, c):
        h = self.emb(x) + self.pos
        h = self.enc(h, src_key_padding_mask=~m & ~(~m.any(1, keepdim=True)))  # all-masked rows left unmasked
        w = m.float().unsqueeze(-1)
        pooled = (h * w).sum(1) / w.sum(1).clamp(min=1)
        return self.head(torch.cat([pooled, self.ctx(c)], 1))


def transformer(ctx, epochs=20, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rows, X, M = _seq_tensors(ctx.rows)
    istarget = rows.is_target.values
    ok = ~istarget & (rows.games_before.values >= 1)
    C = rows[CTXC].astype(float)
    C = C.fillna(C[ok].median()).fillna(0).values.astype(np.float32)
    mu_x, sd_x = X[ok].reshape(-1, X.shape[-1]).mean(0), X[ok].reshape(-1, X.shape[-1]).std(0) + 1e-6
    mu_c, sd_c = C[ok].mean(0), C[ok].std(0) + 1e-6
    Xn = ((X - mu_x) / sd_x) * M[..., None]
    Cn = (C - mu_c) / sd_c
    Y = rows[ctx.stats].astype(float).fillna(0).values.astype(np.float32)
    mu_y, sd_y = Y[ok].mean(0), Y[ok].std(0) + 1e-6
    Yn = (Y - mu_y) / sd_y
    tr = np.where(ok)[0]
    net = _Net(len(FORM), len(CTXC), len(ctx.stats))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    Xt, Mt, Ct, Yt = (torch.from_numpy(a) for a in (Xn.astype(np.float32), M, Cn.astype(np.float32), Yn))
    for _ in range(epochs):
        net.train()
        perm = np.random.default_rng(seed).permutation(tr)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = torch.nn.functional.l1_loss(net(Xt[b], Mt[b], Ct[b]), Yt[b])
            loss.backward()
            opt.step()
    net.eval()
    te = np.where(istarget)[0]
    with torch.no_grad():
        pr = net(Xt[te], Mt[te], Ct[te]).numpy() * sd_y + mu_y
    o = pd.DataFrame({"player_id": rows.player_id.values[te]})
    for j, st in enumerate(ctx.stats):
        o[f"pred_{st}"] = np.clip(pr[:, j], 0, None)
    return o


# ----------------------------------------------------------------------------- 7. TabPFN
def tabpfn(ctx):
    from tabpfn import TabPFNRegressor
    p = {}
    A, B = _filled(ctx)
    if len(A) > 3000:  # TabPFN's comfortable context size: keep the most recent games
        A, idx = A[-3000:], slice(-3000, None)
    else:
        idx = slice(None)
    for st in ctx.stats:
        y = ctx.train[st].fillna(0.0).values[idx]
        m = TabPFNRegressor(device="cpu").fit(A, y)
        p[f"pred_{st}"] = np.clip(m.predict(B), 0, None)
    return _out(ctx, p)


_STATIC = {}


def _with_college(ctx):
    """ctx.train / ctx.test plus draft capital, draft age, years since draft and combine measurables."""
    import college_exp as C
    if "t" not in _STATIC:
        _STATIC["t"] = C.static_table()
    tr, te = C.add_static(ctx.train, _STATIC["t"]), C.add_static(ctx.test, _STATIC["t"])
    return tr, te, G.FEATURES + C.STATIC


def cat_college(ctx):
    import catboost as cb
    tr, te, cols = _with_college(ctx)
    p = {}
    for st in ctx.stats:
        m = cb.CatBoostRegressor(loss_function="MAE", iterations=400, learning_rate=0.05, depth=5, random_seed=0,
                                 verbose=0, thread_count=4).fit(tr[cols], tr[st].fillna(0.0))
        p[f"pred_{st}"] = np.clip(m.predict(te[cols]), 0, None)
    return pd.DataFrame({"player_id": te.player_id.values, **p})


MODELS = {
    "cat_college": cat_college,
    "last5": last5, "gbm_ref": gbm_ref,
    "lgbm_l1": lgbm_l1(), "xgb_l1": xgb_l1(), "cat_l1": cat_l1(),
    "glm_poisson": glm_poisson, "qgbm": qgbm,
    "bayes_ridge": bayes_ridge, "hier_eb": hier_eb, "kalman": kalman,
    "structural": structural, "transformer": transformer, "tabpfn": tabpfn,
}
