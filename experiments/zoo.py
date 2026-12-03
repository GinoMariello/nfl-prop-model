"""
Model-zoo harness: one walk-forward frame, many models, one comparison.

Every model is refit for each (position, season, week) on games strictly before that week and scored on
the players who actually played it (and had >= 1 earlier game, as GbmProjections requires). Features are
GbmProjections.build_features, so tabular models see exactly what the production GBM sees.

    python experiments/zoo.py <model> [<model> ...]      # writes ../zoo_out/<model>.csv
    python experiments/zoo.py --compare                  # MAE / bias table across every csv in zoo_out
"""
import os, pickle, sqlite3, sys, time, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import GbmProjections as G

OUT = os.environ.get("ZOO_OUT", os.path.abspath(os.path.join(ROOT, "..", "zoo_out")))
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

EVAL = [(2025, w) for w in range(10, 19)] + [(2026, w) for w in range(2, 13)]
STATS = {"WR": ["receptions", "receiving_yards", "fantasy_points_ppr"],
         "TE": ["receptions", "receiving_yards", "fantasy_points_ppr"],
         "RB": ["rushing_yards", "receiving_yards", "fantasy_points_ppr"],
         "QB": ["passing_yards", "fantasy_points_ppr"]}
POS = ["WR", "RB", "TE", "QB"]


class Ctx:
    """Everything a model may use for one (pos, season, week). Nothing here is from the week or later."""
    pass


def load():
    c = sqlite3.connect(os.path.join(ROOT, "data", "nfl_stats.db"))
    df = pd.read_sql("select * from player_weekly_stats where season_type='REG'", c)
    sc = pd.read_sql("select * from schedule_context", c).drop_duplicates(["season", "week", "team"])
    return df.sort_values(["player_id", "season", "week"]).reset_index(drop=True), sc


def get_ctx(df, sc, pos, season, week):
    path = os.path.join(CACHE, f"ctx_{pos}_{season}_{week}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    cut = season * 100 + week
    before = df[df.season * 100 + df.week < cut]
    hist = before[before.position_group == pos]
    act = df[(df.season == season) & (df.week == week) & (df.position_group == pos)]
    act = act[act.player_id.isin(hist.player_id)].drop_duplicates("player_id")
    if act.empty:
        return None
    targets = act[["season", "week", "player_id", "team", "opponent_team", "position_group", "player_name"]]
    rows = G.build_features(hist, sc, targets)
    c = Ctx()
    c.pos, c.season, c.week, c.stats = pos, season, week, STATS[pos]
    c.before, c.hist, c.act, c.sc = before, hist, act, sc
    c.rows = rows
    c.train = rows[~rows.is_target & (rows.games_before >= 1)].reset_index(drop=True)
    c.test = rows[rows.is_target].reset_index(drop=True)
    pickle.dump(c, open(path, "wb"))
    return c


def run(name, fn, positions=POS, weeks=EVAL):
    df, sc = load()
    parts = []
    t0 = time.time()
    for pos in positions:
        for s, w in weeks:
            ctx = get_ctx(df, sc, pos, s, w)
            if ctx is None:
                continue
            pred = fn(ctx)
            m = ctx.act[["player_id"] + ctx.stats].rename(columns={k: f"actual_{k}" for k in ctx.stats})
            m = m.merge(pred, on="player_id")
            m["pos"], m["season"], m["week"] = pos, s, w
            parts.append(m)
        print(f"[{name}] {pos} done  {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    print(f"[{name}] wrote {len(out)} rows", flush=True)
    return out


def compare():
    frames = {}
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".csv") and not f.startswith("_"):
            frames[f[:-4]] = pd.read_csv(os.path.join(OUT, f))
    key = ["player_id", "pos", "season", "week"]
    common = None
    for d in frames.values():
        k = d[key].drop_duplicates().apply(tuple, axis=1)
        common = set(k) if common is None else common & set(k)
    print(f"models: {', '.join(frames)}   common player-weeks: {len(common)}")
    rows = []
    for name, d in frames.items():
        d = d[d[key].apply(tuple, axis=1).isin(common)]
        for pos in POS:
            for st in STATS[pos]:
                x = d[d.pos == pos]
                if f"pred_{st}" not in x:
                    continue
                e = x[f"pred_{st}"] - x[f"actual_{st}"]
                rows.append(dict(model=name, pos=pos, stat=st, n=len(x), mae=e.abs().mean(), bias=e.mean()))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    piv = r.pivot_table(index=["pos", "stat"], columns="model", values="mae").round(3)
    print("\nMAE (lower is better)\n", piv.to_string())
    ref = "gbm_ref" if "gbm_ref" in piv.columns else piv.columns[0]
    print(f"\nMAE relative to {ref} (%, negative = better)\n", ((piv.div(piv[ref], axis=0) - 1) * 100).round(1).to_string())
    print("\nBias (pred - actual)\n", r.pivot_table(index=["pos", "stat"], columns="model", values="bias").round(2).to_string())
    r.to_csv(os.path.join(OUT, "_summary.csv"), index=False)


def paired(ref="gbm_ref", reps=2000):
    """MAE(model) - MAE(ref) per pos/stat with a week-cluster bootstrap 90% interval. Negative = model better."""
    rng = np.random.default_rng(0)
    r = pd.read_csv(os.path.join(OUT, f"{ref}.csv"))
    key = ["player_id", "pos", "season", "week"]
    rows = []
    for f in sorted(os.listdir(OUT)):
        name = f[:-4]
        if not f.endswith(".csv") or f.startswith("_") or name == ref:
            continue
        m = pd.read_csv(os.path.join(OUT, f)).merge(r, on=key, suffixes=("", "_ref"))
        for pos in POS:
            for st in STATS[pos]:
                if f"pred_{st}" not in m:
                    continue
                x = m[m.pos == pos]
                d = (x[f"pred_{st}"] - x[f"actual_{st}"]).abs() - (x[f"pred_{st}_ref"] - x[f"actual_{st}"]).abs()
                g = d.groupby([x.season, x.week]).agg(["sum", "count"])
                idx = rng.integers(0, len(g), (reps, len(g)))
                boot = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
                rows.append(dict(model=name, pos=pos, stat=st, diff=d.mean(), lo=np.percentile(boot, 5), hi=np.percentile(boot, 95)))
    t = pd.DataFrame(rows)
    t["verdict"] = np.where(t.hi < 0, "better", np.where(t.lo > 0, "worse", "tie"))
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))
    print("\nverdict counts per model\n", t.groupby(["model", "verdict"]).size().unstack(fill_value=0).to_string())
    t.to_csv(os.path.join(OUT, "_paired.csv"), index=False)


def blend(name, comps):
    """Equal-weight average of component predictions (no fitted weights, so nothing to leak)."""
    key = ["player_id", "pos", "season", "week"]
    ds = [pd.read_csv(os.path.join(OUT, f"{c}.csv")) for c in comps]
    preds = [c for c in ds[0] if c.startswith("pred_")]
    m = ds[0][key + [c for c in ds[0] if c.startswith("actual_")]].copy()
    for i, d in enumerate(ds):
        m = m.merge(d[key + preds].rename(columns={c: f"{c}__{i}" for c in preds}), on=key)
    out = m[key + [c for c in m if c.startswith("actual_")]].copy()
    for pc in preds:
        out[pc] = m[[f"{pc}__{i}" for i in range(len(ds))]].mean(axis=1)
    out.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    print(f"[{name}] = mean({', '.join(comps)}), {len(out)} rows")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--blend":
        for a in args[1:]:
            n, c = a.split("=")
            blend(n, c.split(","))
    elif args == ["--paired"]:
        paired()
    elif args == ["--compare"]:
        compare()
    else:
        import zoo_models as M
        for a in args:
            run(a, M.MODELS[a])
