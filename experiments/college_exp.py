"""
Does pre-NFL (college-derived) information improve player projections?

Adds draft capital (round, pick), draft age, years since draft and combine measurables (nflverse draft picks +
combine; all published before a player's first NFL game) to the production-style GBM and compares the two on the
same walk-forward frame as experiments/zoo.py. Rookies' debut games are INCLUDED here (zoo.py drops players with
no earlier game), since that is where pre-NFL information should matter most.

    python experiments/college_exp.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo
import college_stats as CS
import GbmProjections as G
import nfl_data_py as nfl
from sklearn.ensemble import HistGradientBoostingRegressor as H

STATIC = ["draft_round", "draft_pick", "draft_age", "yrs_since_draft", "undrafted", "wt", "forty", "ht_in"]


def static_table():
    d = nfl.import_draft_picks(list(range(2005, 2027)))
    c = nfl.import_combine_data(list(range(2005, 2027)))
    c = c.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id")

    def inches(h):
        try:
            f, i = str(h).split("-")
            return int(f) * 12 + int(i)
        except Exception:
            return np.nan
    c["ht_in"] = c.ht.map(inches)
    s = d.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").merge(
        c[["pfr_id", "wt", "forty", "ht_in"]], left_on="pfr_player_id", right_on="pfr_id", how="left")
    s = s.rename(columns={"round": "draft_round", "pick": "draft_pick", "age": "draft_age", "season": "draft_year"})
    return s[["gsis_id", "draft_year", "draft_round", "draft_pick", "draft_age", "wt", "forty", "ht_in"]]


def add_static(rows, st):
    r = rows.merge(st, left_on="player_id", right_on="gsis_id", how="left").drop(columns="gsis_id")
    r["undrafted"] = r.draft_round.isna().astype(float)
    r["yrs_since_draft"] = r.season - r.draft_year
    return r


def main():
    df, sc = zoo.load()
    st = static_table()
    ct = CS.table().rename(columns={"gsis_id": "player_id"})
    res = []
    for pos in zoo.POS:
        for season, week in zoo.EVAL:
            cut = season * 100 + week
            before = df[df.season * 100 + df.week < cut]
            hist = before[before.position_group == pos]
            act = df[(df.season == season) & (df.week == week) & (df.position_group == pos)].drop_duplicates("player_id")
            if act.empty:
                continue
            targets = act[["season", "week", "player_id", "team", "opponent_team", "position_group", "player_name"]]
            rows = add_static(G.build_features(hist, sc, targets), st).merge(ct, on="player_id", how="left")
            train = rows[~rows.is_target]
            test = rows[rows.is_target].reset_index(drop=True)
            for stat in zoo.STATS[pos]:
                y = train[stat].fillna(0.0)
                out = {}
                for name, cols in (("base", G.FEATURES), ("draft", G.FEATURES + STATIC), ("prod", G.FEATURES + STATIC + CS.FEATURES)):
                    cols = [c for c in cols if train[c].notna().any()]  # e.g. no WR has college passing stats
                    m = H(loss="absolute_error", max_iter=300, learning_rate=0.05, min_samples_leaf=40, random_state=0)
                    m.fit(train[cols], y)
                    out[name] = np.clip(m.predict(test[cols]), 0, None)
                a = act.set_index("player_id")[stat].reindex(test.player_id).values
                res.append(pd.DataFrame({
                    "pos": pos, "stat": stat, "season": season, "week": week, "player_id": test.player_id,
                    "games_before": test.games_before.values, "yrs_since_draft": test.yrs_since_draft.values,
                    "undrafted": test.undrafted.values, "actual": a, "base": out["base"], "draft": out["draft"], "prod": out["prod"], "has_prod": test.coll_games.notna().values}))
        print(pos, "done", flush=True)
    r = pd.concat(res, ignore_index=True)
    r.to_csv(os.path.join(zoo.OUT, "_college3.csv"), index=False)
    r["group"] = np.select([r.games_before == 0, r.yrs_since_draft == 0, r.games_before <= 8], ["debut (0 prior games)", "rookie, has games", "<=8 prior games"], "established")
    pd.set_option("display.width", 220)
    for name, d in (("ALL", r), ("by group", None)):
        g = d if d is not None else r
        keys = ["pos", "stat"] if d is not None else ["group", "stat"]
        t = g.groupby(keys).apply(lambda x: pd.Series({
            "n": len(x), "mae_base": (x.base - x.actual).abs().mean(), "mae_draft": (x.draft - x.actual).abs().mean(),
            "mae_prod": (x["prod"] - x.actual).abs().mean()}))
        t["draft_%"] = (t.mae_draft / t.mae_base - 1) * 100
        t["prod_%"] = (t.mae_prod / t.mae_base - 1) * 100
        print(f"\n--- {name}\n", t.round(3).to_string())


if __name__ == "__main__":
    main()
