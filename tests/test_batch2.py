import polars as pl

from satlab.domains.cfb.batch2_features import (
    HISTORY_COLUMNS,
    PRIOR_COLUMNS,
    add_history,
)
from satlab.domains.cfb.batch2_tabular import observed_exposure, survival_labels


def test_batch2_preplay_history_excludes_current_and_other_games():
    source = pl.DataFrame(
        {
            "season": [2016] * 4,
            "game_id": [10, 10, 10, 11],
            "game_play_number": [1, 2, 3, 1],
            "period": [1] * 4,
            "clock_minutes": [15, 14, 13, 15],
            "clock_seconds": [0] * 4,
            "drive_id": ["first", "first", "second", "first"],
            "pos_team_id": [1, 1, 2, 1],
            "home_id": [1] * 4,
            "possession": [1.0, 1.0, -1.0, 1.0],
            "play_type": [0, 1, 0, 1],
            "yards_target": [7, 71, 4, 20],
            "turnover_target": [0, 1, 0, 0],
        }
    )
    rows = add_history(source)
    assert rows["observed_yards_home"].to_list() == [0, 7, 78, 0]
    assert rows["previous_turnover"].to_list() == [-1, 0, 1, -1]
    assert rows["drives_left"].to_list() == [1, 1, 0, 0]
    changed = source.with_columns(
        pl.when(pl.col("game_play_number") == 2)
        .then(99)
        .otherwise(pl.col("yards_target"))
        .alias("yards_target")
    )
    assert (
        rows.select(*HISTORY_COLUMNS, *PRIOR_COLUMNS)
        .head(2)
        .equals(add_history(changed).select(*HISTORY_COLUMNS, *PRIOR_COLUMNS).head(2))
    )


def test_batch2_possession_survival_censors_at_halftime():
    frame = pl.DataFrame(
        {
            "season": [2016] * 4,
            "game_id": [10] * 4,
            "game_play_number": [1, 2, 3, 4],
            "drive_id": ["a", "a", "b", "c"],
            "period": [2, 2, 2, 3],
            "remaining_seconds": [1920, 1880, 1830, 1800],
            "possession": [1.0, 1.0, -1.0, 1.0],
        }
    )
    exposed = observed_exposure(frame)
    target = survival_labels(exposed)
    assert exposed["_completed_home"].to_list() == [0, 0, 1, 1]
    assert target["_event"].to_list() == [1, 1, 0, 0]
    assert target["_duration"].to_list() == [90, 50, 30, 1800]
