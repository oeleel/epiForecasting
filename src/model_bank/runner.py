"""Run one bank family end to end: CDC data -> fit -> predict -> forecast CSV.

This is the family-agnostic twin of the legacy XGBoost path in
`src.pipeline.run_pipeline`. The pipeline dispatches here for every family
except "xgboost_direct", so the orchestrator, the CLI, and the selection
stage all drive any model through the same three calls:

    history = load_history(cutoff_date, train_start_date, locations)
    csv_frame, meta = fit_predict(family, params, history, ...)
    csv_frame.to_csv(output_path)

`fit_predict` is pure with respect to disk (no I/O) so the selection stage
can call it in a rolling-origin loop and keep everything in memory.

Invariant: `history` passed to a model contains only rows with ds <= cutoff.
Leakage is prevented here, once, not in every model.

Training window
---------------
`config["data"]["train_window_weeks"] = N` (the agent's `set_training_window`,
the same key as the xgboost_direct path) fits the model on the last N weeks
before the cutoff, rows with ds > cutoff - N weeks, through
`ForecastModel.fit_window`. `predict` still receives the full history. N must
be at least the family's `min_train_weeks(params, horizon)`, or
ModelBankError names both; `min_train_window_weeks` gives the adapter the
same number for its guardrail. The window is recorded in `FitPredictMeta`.

A window acts only if `predict` does not reach back past it. Checked per
family on 2026-12-08 (statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast
3.2.1) by fitting on a window and predicting with the full and the windowed
history:
- sf_* (statsforecast): predict() ignores its argument and forecasts from the
  state fitted on the window. Same forecast either way; the window acts.
- mlf_* (mlforecast): predict() ignores its argument; the recursive lags come
  from the series stored at fit time, which is the window. The window acts.
  Lag 52 is always a feature, so the minimum is 72 weeks at horizon 4.
- nf_* (neuralforecast): predict() ignores its argument and reads the last
  input_size weeks of the series stored at fit time; the minimum keeps them
  inside the window. The window acts.
- persistence: predict() uses the last value, inside any window. fit() only
  reads the trailing residual_window_weeks + horizon weeks, so a window at
  least that long (30 at defaults) changes nothing.
- seasonal_naive: predict() reads the value 52 - h weeks back in the full
  history. Its minimum (81 weeks at defaults) is the length at which fit()
  equals the full-history fit, so a window changes nothing for this family.
- xgboost_direct, nn_quantile (legacy.py): fit_window() builds features from
  the full history and trains on the rows inside the window, as src.pipeline
  does for xgboost_direct; predict() builds features from the full history.
"""

from __future__ import annotations

import contextlib
import io
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src import config as repo_config
from src.model_bank.contract import (
    DEFAULT_QUANTILE_LEVELS,
    ID_COL,
    TIME_COL,
    ForecastModel,
    ModelBankError,
    validate_params,
)
from src.model_bank.data_bridge import to_forecast_csv, to_long
from src.model_bank.registry import resolve_family

__all__ = [
    "FitPredictMeta",
    "fit_predict",
    "load_history",
    "min_train_window_weeks",
    "run_bank_model",
]

DEFAULT_OUTPUT_DIR = Path("outputs/agent_runs/_adhoc")
WEEK = pd.Timedelta(7, unit="D")


@dataclass(frozen=True, slots=True)
class FitPredictMeta:
    family: str
    cutoff_date: str
    n_series: int
    n_history_rows: int
    fit_seconds: float
    predict_seconds: float
    n_quantile_crossings_repaired: int
    #: data.train_window_weeks the model was fitted with; None = the full history.
    train_window_weeks: int | None = None


def min_train_window_weeks(
    family: str,
    params: Mapping[str, Any] | None = None,
    horizon: int = repo_config.FORECAST_HORIZON,
) -> int:
    """Smallest admissible data.train_window_weeks for `family` with `params`.

    `params` are config overrides; they are validated and merged with the
    family defaults, as the model constructor does. `fit_predict` enforces
    the same number, and the adapter shows it as the set_training_window
    guardrail, so the two cannot disagree.
    """
    model_cls = resolve_family(family)
    merged = {
        **model_cls.default_params(),
        **validate_params(dict(params or {}), model_cls.param_space(), model_cls.family),
    }
    return model_cls.min_train_weeks(merged, horizon=horizon)


def load_history(
    cutoff_date: str,
    train_start_date: str = repo_config.TRAIN_START_DATE,
    locations: Sequence[str] | None = None,
    cdc: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Long-format history with train_start <= ds <= cutoff, optionally filtered by series.

    Pass `cdc` to reuse an already-loaded CDC frame (the selection stage
    loads once and slices per cutoff); otherwise FluDataLoader is used.
    """
    if cdc is None:
        from src.data_loader import FluDataLoader

        with contextlib.redirect_stdout(io.StringIO()):
            cdc = FluDataLoader().fetch_data()
    start = pd.to_datetime(train_start_date)
    end = pd.to_datetime(cutoff_date)
    if start > end:
        raise ModelBankError(f"train_start_date {train_start_date} is after cutoff {cutoff_date}")
    dates = pd.to_datetime(cdc["date"])
    window = cdc[(dates >= start) & (dates <= end)]
    if locations is not None:
        wanted = {str(x).zfill(2) for x in locations}
        window = window[window["location"].astype(str).str.zfill(2).isin(wanted)]
    if window.empty:
        raise ModelBankError(
            f"no history rows in [{train_start_date}, {cutoff_date}]"
            + (f" for locations {list(locations)}" if locations else "")
        )
    return to_long(window)


def fit_predict(
    family: str,
    params: dict[str, Any] | None,
    history: pd.DataFrame,
    cutoff_date: str,
    quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    horizon: int = repo_config.FORECAST_HORIZON,
    train_window_weeks: int | None = None,
) -> tuple[pd.DataFrame, FitPredictMeta]:
    """Instantiate `family`, fit on `history`, predict, and return the repo forecast CSV frame.

    With `train_window_weeks` the model is fitted on the last N weeks before
    the cutoff only (see the module docstring); `predict` gets all of `history`.
    """
    if history[TIME_COL].max() > pd.to_datetime(cutoff_date):
        raise ModelBankError(
            f"history extends past cutoff {cutoff_date} "
            f"(max ds {history[TIME_COL].max().date()}); refusing to fit on leaked rows"
        )
    model_cls = resolve_family(family)
    model: ForecastModel = model_cls(
        params=params, quantile_levels=quantile_levels, horizon=horizon
    )
    window_start = (
        None if train_window_weeks is None
        else _train_window_start(model, train_window_weeks, cutoff_date)
    )

    t0 = time.perf_counter()
    if window_start is None:
        model.fit(history)
    else:
        model.fit_window(history, window_start)
    t1 = time.perf_counter()
    prediction = model.predict(history)
    t2 = time.perf_counter()

    expected_ids = history[ID_COL].unique()
    csv_frame, n_crossing = to_forecast_csv(
        prediction, cutoff_date, model.family, model.quantile_levels, model.horizon,
        expected_ids=expected_ids,
    )
    meta = FitPredictMeta(
        family=model.family,
        cutoff_date=cutoff_date,
        n_series=int(len(expected_ids)),
        n_history_rows=int(len(history)),
        fit_seconds=t1 - t0,
        predict_seconds=t2 - t1,
        n_quantile_crossings_repaired=n_crossing,
        train_window_weeks=train_window_weeks,
    )
    return csv_frame, meta


def run_bank_model(
    config: dict[str, Any],
    output_path: str | Path | None = None,
    verbose: bool = False,
) -> Path:
    """Config dict -> forecast CSV on disk, for any family. Mirrors src.pipeline.run_pipeline."""
    model_cfg = config.get("model") or {}
    family = model_cfg.get("family")
    if not family:
        raise ModelBankError("config['model']['family'] is required for the model bank path")
    params = dict(model_cfg.get("params") or {})

    data_cfg = config.get("data") or {}
    cutoff_date = data_cfg.get("cutoff_date")
    if not cutoff_date:
        raise ModelBankError("config['data']['cutoff_date'] is required")
    horizon = int(data_cfg.get("forecast_horizon", repo_config.FORECAST_HORIZON))
    train_start = data_cfg.get("train_start_date", repo_config.TRAIN_START_DATE)
    locations = data_cfg.get("locations")
    train_window_weeks = data_cfg.get("train_window_weeks")

    quantiles_cfg = config.get("quantiles") or {}
    levels = list(quantiles_cfg.get("levels", DEFAULT_QUANTILE_LEVELS))

    if output_path is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = DEFAULT_OUTPUT_DIR / f"forecast_{family}_{cutoff_date}_{stamp}.csv"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    history = load_history(cutoff_date, train_start_date=train_start, locations=locations)
    csv_frame, meta = fit_predict(
        family, params, history, cutoff_date, levels, horizon,
        train_window_weeks=train_window_weeks,
    )
    if verbose:
        window = (
            "all weeks" if meta.train_window_weeks is None
            else f"last {meta.train_window_weeks} weeks"
        )
        print(
            f"[model_bank] {meta.family} @ {meta.cutoff_date}: {meta.n_series} series, "
            f"fit on {window}, fit {meta.fit_seconds:.1f}s, predict {meta.predict_seconds:.1f}s, "
            f"{meta.n_quantile_crossings_repaired} quantile crossings repaired"
        )
    csv_frame.to_csv(output_path, index=False)
    return output_path


def _train_window_start(model: ForecastModel, weeks: Any, cutoff_date: str) -> pd.Timestamp:
    """Exclusive start of the fit window, after checking `weeks` against the family minimum.

    The type check and the pipeline floor are src.pipeline's own validator, so
    a bad value fails the same way on both paths. Imported lazily because
    src.pipeline loads xgboost.
    """
    from src.pipeline import validate_train_window_weeks

    weeks = validate_train_window_weeks(weeks)
    minimum = model.min_train_weeks(model.params, horizon=model.horizon)
    if weeks < minimum:
        raise ModelBankError(
            f"data.train_window_weeks={weeks} is below the {model.family} minimum of "
            f"{minimum} weeks for params {model.params} at horizon {model.horizon}"
        )
    return pd.to_datetime(cutoff_date) - weeks * WEEK
