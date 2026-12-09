"""Score each framework's chosen configuration on a cutoff it was not chosen on.

The first-level comparison has an asymmetry: our loop keeps the iteration that scores
best on the same four weeks the comparison then scores, while TimeSeriesScientist (TSci)
selects on a split inside the history. This script removes it. For a run at cutoff ``c``
it takes the configuration the framework chose there and forecasts from the NEXT pinned
cutoff, ``c + 4 weeks``, next to the framework's untuned baseline from that same cutoff.
Nothing is selected on the weeks that are scored.

Output mimics the layouts ``score_comparison.py`` already reads, so scoring is unchanged:

    ours  ->  <out>/ours/<run_id>/{iter_0.csv, best_forecast.csv}
    tsci  ->  <out>/tsci_runs/<location>_<next_cutoff>/{baseline.json, results.json}

    # our env
    .venv/bin/python scripts/comparison/heldout_rescore.py ours --runs-dir outputs/agent_runs \\
        --run-ids <id> ... --out <out>
    # TSci's env (it calls TSci's own model function)
    <tsci>/.venv/bin/python scripts/comparison/heldout_rescore.py tsci --tsci-root <tsci> \\
        --tsci-runs <runs> --series <series at the next cutoffs> --out <out>

Two kinds of TSci run are handled. A one-model run (2026-11, ``--models XGBoost``) has a
``baseline.json``; its tuned hyperparameters are refitted at the next cutoff. A default-mode
run (2026-12) has none: TSci selected several models, tuned each, and combined them with a
weighted average whose weights an LLM chose. Its configuration is the selected models, their
hyperparameters and those weights; all three are carried to the next cutoff. TSci stores the
weights' model names but not their values, so ``recover_ensemble_weights`` solves for them from
the stored individual and ensemble forecasts (exact: H horizons, M <= H models). The default-
mode baseline is TSci's XGBoost at library defaults (``TSCI_BASELINE_MODEL``), the same no-LLM
reference as the one-model study.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CUTOFF_STRIDE_WEEKS = 4
DATE_FORMAT = "%Y-%m-%d"
# TSci's no-LLM reference for a default-mode run: this model at its library defaults.
TSCI_BASELINE_MODEL = "XGBoost"
# Recovered ensemble weights must reproduce TSci's stored ensemble to this relative error.
ENSEMBLE_RESIDUAL_TOLERANCE = 1e-6


def next_cutoff(cutoff_date: str, stride_weeks: int = CUTOFF_STRIDE_WEEKS) -> str:
    """The pinned cutoff that follows ``cutoff_date``."""
    cutoff = dt.datetime.strptime(cutoff_date, DATE_FORMAT)
    return (cutoff + dt.timedelta(weeks=stride_weeks)).strftime(DATE_FORMAT)


def best_iteration_config(runs_dir: Path, run_id: str) -> tuple[dict, str, int]:
    """Return (config of the best iteration, the run's cutoff, the best iteration number)."""
    report = json.loads((runs_dir / run_id / "report.json").read_text())
    best = int(report["best_iteration"])
    with sqlite3.connect(runs_dir / "runs.db") as connection:
        row = connection.execute(
            "SELECT config_json FROM iterations WHERE run_id = ? AND iteration = ?", (run_id, best)
        ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"run {run_id}: no stored config for best iteration {best}")
    return json.loads(row[0]), report["cutoff_date"], best


def rescore_ours(runs_dir: Path, run_ids: list[str], out: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from src.config import get_default_config
    from src.pipeline import run_pipeline

    for run_id in run_ids:
        chosen, cutoff_date, best = best_iteration_config(runs_dir, run_id)
        held_out = next_cutoff(cutoff_date)
        run_out = out / "ours" / run_id
        run_out.mkdir(parents=True, exist_ok=True)

        baseline = get_default_config()
        baseline["data"]["cutoff_date"] = held_out
        tuned = copy.deepcopy(chosen)
        tuned["data"]["cutoff_date"] = held_out

        run_pipeline(config=baseline, output_path=run_out / "iter_0.csv")
        run_pipeline(config=tuned, output_path=run_out / "best_forecast.csv")
        record = {"run_id": run_id, "chosen_at": cutoff_date, "scored_at": held_out, "best_iteration": best}
        (run_out / "heldout.json").write_text(json.dumps(record, indent=2))
        print(f"ours {run_id}: config of iteration {best} chosen at {cutoff_date}, forecast from {held_out}", flush=True)


def recover_ensemble_weights(
    individual: dict[str, list[float]], ensemble: list[float]
) -> tuple[dict[str, float], bool]:
    """Weights, summing to 1, with ``ensemble = sum_m w_m * individual[m]``; and whether they are unique.

    Least squares on the H horizons plus the sum-to-one row. Raises when no weights reproduce
    the stored ensemble, which would mean TSci combined the models some other way. When the
    models' forecasts are collinear the weights are not unique (``False``): the minimum-norm
    solution still reproduces the stored ensemble but may weight a refit differently.
    """
    import numpy as np

    names = list(individual)
    if not names:
        raise ValueError("recover_ensemble_weights: no individual forecasts")
    forecasts = np.array([[float(v) for v in individual[name]] for name in names])
    target = np.array([float(v) for v in ensemble])
    if forecasts.shape[1] != target.shape[0]:
        raise ValueError(
            f"recover_ensemble_weights: {forecasts.shape[1]} horizons per model but "
            f"{target.shape[0]} in the ensemble"
        )
    design = np.vstack([forecasts.T, np.ones(len(names))])
    weights, *_ = np.linalg.lstsq(design, np.append(target, 1.0), rcond=None)
    residual = float(np.max(np.abs(forecasts.T @ weights - target)))
    scale = max(1.0, float(np.max(np.abs(target))))
    if residual > ENSEMBLE_RESIDUAL_TOLERANCE * scale:
        raise ValueError(
            f"recover_ensemble_weights: no weights reproduce the ensemble of {names} "
            f"(max residual {residual:.3g})"
        )
    unique = int(np.linalg.matrix_rank(design)) == len(names)
    return dict(zip(names, weights.tolist(), strict=True)), unique


def ensemble_forecast(forecasts: dict[str, list[float]], weights: dict[str, float]) -> list[float]:
    """TSci's weighted average of per-model forecasts, normalized as ``numpy.average`` does."""
    total = sum(weights.values())
    horizons = len(next(iter(forecasts.values())))
    return [sum(weights[name] * float(forecasts[name][h]) for name in weights) / total for h in range(horizons)]


def rescore_tsci(
    tsci_root: Path, tsci_runs: Path, series_dir: Path, out: Path, skip_missing_next: bool = False,
) -> None:
    import pandas as pd

    sys.path.insert(0, str(tsci_root.resolve() / "time_series_agent"))
    from utils.model_library import get_model_function

    manifest = json.loads((series_dir / "manifest.json").read_text())
    by_key = {(entry["location"], entry["cutoff_date"]): entry for entry in manifest["files"]}
    for run_dir in sorted(path for path in tsci_runs.iterdir() if (path / "results.json").exists()):
        location, cutoff_date = run_dir.name.split("_")
        held_out = next_cutoff(cutoff_date)
        entry = by_key.get((location, held_out))
        if entry is None:
            message = f"{run_dir.name}: no series for {location} at the next cutoff {held_out} in {series_dir}"
            if not skip_missing_next:
                raise ValueError(message)
            print(f"skip {message}", flush=True)
            continue
        results = json.loads((run_dir / "results.json").read_text())
        values = pd.read_csv(series_dir / entry["file"])["OT"].to_numpy(dtype=float)
        window, truth = values[: entry["input_length"]], values[entry["input_length"] :]
        target = out / "tsci_runs" / f"{location}_{held_out}"
        target.mkdir(parents=True, exist_ok=True)
        if not (run_dir / "baseline.json").exists():
            _rescore_tsci_default_mode(
                results["all_results"][0], get_model_function, window, truth, entry["horizon"],
                cutoff_date, held_out, target,
            )
            print(f"tsci {run_dir.name}: default-mode ensemble forecast from {held_out}", flush=True)
            continue

        model = json.loads((run_dir / "baseline.json").read_text())["model"]
        chosen = results["all_results"][0]["best_hyperparameters"][model]
        predict = get_model_function(model)
        default_forecast = predict({"value": window}, {}, entry["horizon"])
        tuned_forecast = predict({"value": window}, dict(chosen), entry["horizon"])

        baseline = {"model": model, "hyperparameters": {}, "predictions": [float(v) for v in default_forecast],
                    "actuals": [float(v) for v in truth]}
        (target / "baseline.json").write_text(json.dumps(baseline, indent=2))
        tuned = {"chosen_at": cutoff_date, "scored_at": held_out, "hyperparameters": chosen,
                 "aggregated_results": {"individual_predictions": {model: [float(v) for v in tuned_forecast]}}}
        (target / "results.json").write_text(json.dumps(tuned, indent=2))
        print(f"tsci {run_dir.name}: hyperparameters {chosen} forecast from {held_out}", flush=True)


def _rescore_tsci_default_mode(
    result: dict, get_model_function, window, truth, horizon: int,
    cutoff_date: str, held_out: str, target: Path,
) -> None:
    """Refit a default-mode run's selected models and weights at the next cutoff (see module docstring)."""
    selected = list(result["selected_models"])
    chosen = {name: dict(result["best_hyperparameters"].get(name) or {}) for name in selected}
    stored = result["forecast_result"]
    weights, unique = recover_ensemble_weights(
        {name: stored["individual_predictions"][name] for name in selected},
        stored["ensemble_predictions"]["predictions"],
    )
    refits = {
        name: [float(v) for v in get_model_function(name)({"value": window}, chosen[name], horizon)]
        for name in selected
    }
    default_forecast = get_model_function(TSCI_BASELINE_MODEL)({"value": window}, {}, horizon)
    baseline = {"model": TSCI_BASELINE_MODEL, "hyperparameters": {},
                "predictions": [float(v) for v in default_forecast], "actuals": [float(v) for v in truth]}
    (target / "baseline.json").write_text(json.dumps(baseline, indent=2))
    tuned = {
        "chosen_at": cutoff_date, "scored_at": held_out, "selected_models": selected,
        "hyperparameters": chosen, "weights": weights, "weights_unique": unique,
        "aggregated_results": {
            "individual_predictions": refits,
            "ensemble_predictions": {"predictions": ensemble_forecast(refits, weights),
                                     "method_used": "weighted_average"},
        },
    }
    (target / "results.json").write_text(json.dumps(tuned, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    ours = commands.add_parser("ours")
    ours.add_argument("--runs-dir", type=Path, required=True, help="directory with runs.db and the run folders")
    ours.add_argument("--run-ids", nargs="+", required=True)
    ours.add_argument("--out", type=Path, required=True)
    tsci = commands.add_parser("tsci")
    tsci.add_argument("--tsci-root", type=Path, required=True)
    tsci.add_argument("--tsci-runs", type=Path, required=True)
    tsci.add_argument("--series", type=Path, required=True, help="series cut at the NEXT cutoffs")
    tsci.add_argument("--out", type=Path, required=True)
    tsci.add_argument(
        "--skip-missing-next", action="store_true",
        help="skip a run whose next cutoff has no series (the last pinned cutoff), instead of stopping",
    )
    args = parser.parse_args()

    if args.command == "ours":
        rescore_ours(args.runs_dir, args.run_ids, args.out)
    else:
        rescore_tsci(args.tsci_root, args.tsci_runs, args.series, args.out, args.skip_missing_next)


if __name__ == "__main__":
    main()
