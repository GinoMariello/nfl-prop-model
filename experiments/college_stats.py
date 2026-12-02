"""
College production features, keyed by NFL gsis_id.

Source: sportsdataverse/cfbfastR-data player_stats (one row per college play, with ESPN athlete ids).
ESPN uses the same athlete id in college and NFL data, so the link to nflverse (players.espn_id -> gsis_id) is an
exact id join, no name matching. For each NFL player the features come from their last college season with data
before their NFL rookie season (the season that fed the draft decision).

    python experiments/college_stats.py        # prints coverage
"""
import os
import numpy as np, pandas as pd
import nfl_data_py as nfl

URL = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/player_stats/parquet/player_stats_{}.parquet"
YEARS = list(range(2018, 2026))
COLS = ["season", "game_id", "team", "conference", "reception_player_id", "reception_yds", "target_player_id",
        "rush_player_id", "rush_yds", "completion_player_id", "completion_yds", "incompletion_player_id",
        "interception_thrown_player_id", "touchdown_player_id"]
POWER = {"SEC", "Big Ten", "Big 12", "ACC", "Pac-12", "FBS Independents"}
FEATURES = ["coll_games", "coll_rec_pg", "coll_rec_share", "coll_rec_yds_pg", "coll_ypr", "coll_rush_pg", "coll_rush_share",
            "coll_ypc", "coll_pass_att_pg", "coll_ypa", "coll_comp_pct", "coll_td_pg", "coll_int_rate", "coll_power", "coll_seasons"]
CACHE = os.path.join(os.environ.get("ZOO_OUT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "zoo_out"))), "cache", "college_features.parquet")


def _long(d, idcol, **agg):
    """One row per (player id, season, team) from a role column."""
    x = d[d[idcol].notna()]
    return x.groupby([idcol, "season", "team"]).agg(**agg).reset_index().rename(columns={idcol: "espn_id"})


def build():
    d = pd.concat([pd.read_parquet(URL.format(y), columns=COLS) for y in YEARS], ignore_index=True)
    for c in ["reception_player_id", "target_player_id", "rush_player_id", "completion_player_id", "incompletion_player_id",
              "interception_thrown_player_id", "touchdown_player_id"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    parts = [
        _long(d, "reception_player_id", receptions=("game_id", "size"), rec_yds=("reception_yds", "sum")),
        _long(d, "rush_player_id", rush_att=("game_id", "size"), rush_yds=("rush_yds", "sum")),
        _long(d, "completion_player_id", completions=("game_id", "size"), comp_yds=("completion_yds", "sum")),
        _long(d, "incompletion_player_id", incompletions=("game_id", "size")),
        _long(d, "interception_thrown_player_id", ints=("game_id", "size")),
        _long(d, "touchdown_player_id", tds=("game_id", "size")),
    ]
    key = ["espn_id", "season", "team"]
    t = parts[0]  # (target_player_id is empty in this feed, so receptions stand in for usage)
    for p in parts[1:]:
        t = t.merge(p, on=key, how="outer")
    # games appeared in, any role
    g = pd.concat([d[[c, "season", "team", "game_id"]].rename(columns={c: "espn_id"}).dropna(subset=["espn_id"])
                   for c in ["target_player_id", "rush_player_id", "completion_player_id", "incompletion_player_id"]])
    games = g.drop_duplicates().groupby(key).size().rename("games").reset_index()
    t = t.merge(games, on=key, how="left").fillna({c: 0 for c in t.columns if c not in key})
    conf = d.drop_duplicates(["team", "season"])[["team", "season", "conference"]]
    t = t.merge(conf, on=["team", "season"], how="left")
    tot = t.groupby(["team", "season"])[["receptions", "rush_att"]].sum().rename(columns=lambda c: f"team_{c}").reset_index()
    t = t.merge(tot, on=["team", "season"])
    pa = (t.completions + t.incompletions).clip(lower=0)
    gm = t.games.clip(lower=1)
    f = pd.DataFrame({
        "espn_id": t.espn_id, "season": t.season, "usage": t.receptions + t.rush_att + pa,
        "coll_games": t.games, "coll_rec_pg": t.receptions / gm, "coll_rec_share": t.receptions / t.team_receptions.clip(lower=1),
        "coll_rec_yds_pg": t.rec_yds / gm, "coll_ypr": t.rec_yds / t.receptions.where(t.receptions >= 5),
        "coll_rush_pg": t.rush_att / gm, "coll_rush_share": t.rush_att / t.team_rush_att.clip(lower=1),
        "coll_ypc": t.rush_yds / t.rush_att.where(t.rush_att >= 10), "coll_pass_att_pg": pa / gm,
        "coll_ypa": t.comp_yds / pa.where(pa >= 30), "coll_comp_pct": t.completions / pa.where(pa >= 30),
        "coll_td_pg": t.tds / gm, "coll_int_rate": t.ints / pa.where(pa >= 30),
        "coll_power": t.conference.isin(POWER).astype(float)})
    f = f[f.usage >= 10].sort_values(["espn_id", "season", "usage"])
    f["coll_seasons"] = f.groupby("espn_id").season.transform("nunique")
    return f


def table():
    """gsis_id -> college features from the last college season before the NFL rookie season."""
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    f = build()
    p = nfl.import_players()
    p = p[p.gsis_id.notna()].copy()
    p["espn_id"] = pd.to_numeric(p.espn_id, errors="coerce")
    p["first_nfl"] = pd.to_numeric(p.rookie_season, errors="coerce").fillna(pd.to_numeric(p.draft_year, errors="coerce"))
    m = f.merge(p[["gsis_id", "espn_id", "first_nfl"]].dropna(subset=["espn_id"]), on="espn_id")
    m = m[m.season < m.first_nfl]
    m = m.sort_values(["gsis_id", "season", "usage"]).groupby("gsis_id").tail(1)  # last season, top-usage team stint
    out = m[["gsis_id"] + FEATURES].reset_index(drop=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    out.to_parquet(CACHE)
    return out


if __name__ == "__main__":
    t = table()
    print(len(t), "NFL players with college production rows")
    print(t.describe().T[["count", "mean", "50%"]].round(2).to_string())
