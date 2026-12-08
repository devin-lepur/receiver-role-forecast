"""Rebuild the compact, pregame-eligible receiver-game panel from nflverse."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/nflverse/nflverse-data/releases/download/"
WEEKLY = ["season_type", "week", "team", "game_id", "player_id", "player_display_name",
          "position", "targets", "target_share", "fantasy_points_ppr"]
PLAYS = ["game_id", "posteam", "play_type", "receiver_player_id", "air_yards",
         "yardline_100", "two_point_attempt"]


def source(path, asset):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".part")
        urlretrieve(URL + asset, temp)
        temp.replace(path)
    return path


def season_panel(year, weekly_dir, pbp_dir):
    weekly = pd.read_csv(source(weekly_dir / f"{year}.csv.gz",
        f"stats_player/stats_player_week_{year}.csv.gz"), usecols=WEEKLY)
    weekly = weekly.loc[weekly.season_type == "REG"].copy()
    plays = pd.read_csv(source(pbp_dir / f"{year}.gz",
        f"pbp/play_by_play_{year}.csv.gz"), usecols=PLAYS, low_memory=False)
    targets = plays.loc[plays.play_type.eq("pass") & plays.receiver_player_id.notna()
                        & ~plays.two_point_attempt.eq(1)].copy()
    targets["deep"] = targets.air_yards.ge(20)
    targets["red"] = targets.yardline_100.between(1, 20)
    counts = targets.groupby(["game_id", "posteam", "receiver_player_id"])[["deep","red"]].sum()
    counts.index.names = ["game_id", "team", "player_id"]
    weekly = weekly.join(counts, on=counts.index.names)
    team_games = weekly[["week","team","game_id"]].drop_duplicates().sort_values("week")
    assert not team_games.duplicated(["week","team"]).any()
    # At each NFL week, remember only teams/positions observed in earlier weeks.
    last_team, recent_games, rows = {}, {}, []
    by_week = {w:g for w,g in weekly.groupby("week")}
    for week, scheduled in team_games.groupby("week", sort=True):
        this_week = by_week[week]
        for game in scheduled.itertuples():
            history = recent_games.setdefault(game.team, [])
            current = this_week.loc[this_week.team.eq(game.team)].set_index("player_id")
            assert current.index.is_unique
            if len(history) >= 3:
                past = pd.concat(history[-3:])
                for pid, g in past.groupby("player_id"):
                    if last_team.get(pid) != (game.team, "WR") or g.targets.sum() < 3:
                        continue
                    stats = current.loc[pid] if pid in current.index else None
                    def observed(field):
                        if stats is None or pd.isna(stats[field]):
                            return 0.
                        return float(stats[field])
                    row = dict(season=year, week=week, team=game.team, game_id=game.game_id,
                               player_id=pid, player=g.player_display_name.iloc[-1],
                               ppr=observed("fantasy_points_ppr"),
                               high=int(observed("targets") >= 8),
                               deep=int(observed("deep") >= 1), red=int(observed("red") >= 1))
                    for field in ["targets", "target_share", "deep", "red"]:
                        row["prior_"+field] = g[field].sum()/3
                    rows.append(row)
            history.append(current.reset_index())
        last_team.update({r.player_id:(r.team, r.position) for r in this_week.itertuples()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weekly-dir", type=Path, default=ROOT/"raw/weekly")
    parser.add_argument("--pbp-dir", type=Path, default=ROOT/"raw/pbp")
    args = parser.parse_args()
    frame = pd.concat([season_panel(y, args.weekly_dir, args.pbp_dir)
                       for y in range(2017,2026)], ignore_index=True)
    assert not frame.duplicated(["season","week","player_id"]).any()
    (ROOT/"data").mkdir(exist_ok=True)
    frame.to_csv(ROOT/"data/receiver_games.csv.gz", index=False)
    print(frame.groupby("season").size())
