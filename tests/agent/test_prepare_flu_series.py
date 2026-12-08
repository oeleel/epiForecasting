"""Tests for scripts/comparison/prepare_flu_series.py (the TSci input files)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparison.prepare_flu_series import build_series  # noqa: E402

TRAIN_START = "2025-01-04"
CUTOFF = "2025-03-01"  # the 9th Saturday from TRAIN_START
N_WEEKS = 20


def _cache(locations=("51", "06"), drop_date: str | None = None) -> pd.DataFrame:
    dates = pd.date_range(TRAIN_START, periods=N_WEEKS, freq="7D")
    rows = [
        {"date": d.strftime("%Y-%m-%d"), "location": loc, "value": float(100 * (i + 1) + week)}
        for i, loc in enumerate(locations)
        for week, d in enumerate(dates)
    ]
    frame = pd.DataFrame(rows)
    if drop_date is not None:
        frame = frame[frame["date"] != drop_date]
    return frame


def test_build_series_ends_four_weeks_after_the_cutoff():
    series = build_series(_cache(), "51", CUTOFF, train_start_date=TRAIN_START)

    assert list(series.columns) == ["date", "OT"]
    assert series["date"].iloc[0] == TRAIN_START
    assert series["date"].tolist()[-4:] == ["2025-03-08", "2025-03-15", "2025-03-22", "2025-03-29"]
    assert len(series) == 9 + 4


def test_build_series_keeps_only_the_requested_location():
    series = build_series(_cache(), "06", CUTOFF, train_start_date=TRAIN_START)

    assert series["OT"].iloc[0] == 200.0
    assert series["OT"].iloc[-1] == 212.0


def test_build_series_rejects_an_unknown_location():
    with pytest.raises(ValueError, match="'99'"):
        build_series(_cache(), "99", CUTOFF, train_start_date=TRAIN_START)


def test_build_series_rejects_a_missing_week():
    with pytest.raises(ValueError, match="expected 13 consecutive weeks"):
        build_series(_cache(drop_date="2025-02-01"), "51", CUTOFF, train_start_date=TRAIN_START)


def test_build_series_rejects_a_cutoff_too_close_to_the_end_of_the_cache():
    with pytest.raises(ValueError, match="consecutive weeks"):
        build_series(_cache(), "51", "2025-05-10", train_start_date=TRAIN_START)


# ---- main --skip-missing (the scaled comparison has gapped windows) -------------

REAL_TRAIN_START = "2022-02-05"  # src.config.TRAIN_START_DATE, which main() uses
REAL_CUTOFF = "2022-04-02"


def _real_start_cache(path: Path, missing_location: str) -> None:
    dates = pd.date_range(REAL_TRAIN_START, periods=N_WEEKS, freq="7D")
    rows = [
        {"date": d.strftime("%Y-%m-%d"), "location": loc, "value": float(100 + week)}
        for loc in ("51", missing_location)
        for week, d in enumerate(dates)
    ]
    frame = pd.DataFrame(rows)
    frame.loc[(frame["location"] == missing_location) & (frame["date"] == "2022-03-05"), "value"] = None
    frame.to_csv(path, index=False)


def _run_main(monkeypatch, tmp_path: Path, extra_args: list[str]) -> Path:
    import scripts.comparison.prepare_flu_series as module

    cache = tmp_path / "cache.csv"
    _real_start_cache(cache, missing_location="25")
    out = tmp_path / "series"
    monkeypatch.setattr(module, "DATA_CACHE", cache)
    monkeypatch.setattr(
        sys, "argv",
        ["prepare_flu_series.py", "--locations", "51", "25", "--cutoffs", REAL_CUTOFF, "--out", str(out),
         *extra_args],
    )
    module.main()
    return out


def test_main_skip_missing_lists_the_gapped_window_and_writes_the_rest(monkeypatch, tmp_path):
    out = _run_main(monkeypatch, tmp_path, ["--skip-missing"])

    manifest = json.loads((out / "manifest.json").read_text())
    assert [f["file"] for f in manifest["files"]] == [f"51_{REAL_CUTOFF}.csv"]
    assert [(s["location"], s["cutoff_date"]) for s in manifest["skipped"]] == [("25", REAL_CUTOFF)]
    assert "missing values" in manifest["skipped"][0]["reason"]


def test_main_without_skip_missing_stops_on_the_gapped_window(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="'25'"):
        _run_main(monkeypatch, tmp_path, [])
