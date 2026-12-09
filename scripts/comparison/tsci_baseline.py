"""Write the no-LLM baseline next to each default-mode TimeSeriesScientist (TSci) run.

A one-model run (``run_tsci_batch.py --models XGBoost``) writes its own ``baseline.json``: that
model at library defaults on the same window. A default-mode run has no single model, so it
writes none. ``score_comparison.py`` needs one per run, so this script adds it: TSci's XGBoost at
library defaults (``heldout_rescore.TSCI_BASELINE_MODEL``), forecast from the run's own window
with no LLM. That is the same reference the one-model study used, so Question A ("does TSci
improve on a model nobody tuned?") reads the same in both studies. A run that already has a
baseline is left alone.

    <tsci>/.venv/bin/python scripts/comparison/tsci_baseline.py --tsci-root <tsci> \\
        --tsci-runs <runs> --series <the series those runs used>

Runs in TSci's environment, because it calls TSci's own model function.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heldout_rescore import TSCI_BASELINE_MODEL  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tsci-root", type=Path, required=True)
    parser.add_argument("--tsci-runs", type=Path, required=True)
    parser.add_argument("--series", type=Path, required=True, help="the series the runs were made on")
    args = parser.parse_args()

    sys.path.insert(0, str(args.tsci_root.resolve() / "time_series_agent"))
    from utils.model_library import get_model_function

    predict = get_model_function(TSCI_BASELINE_MODEL)
    manifest = json.loads((args.series / "manifest.json").read_text())
    written = 0
    for entry in manifest["files"]:
        run_dir = args.tsci_runs / Path(entry["file"]).stem
        if not (run_dir / "results.json").exists() or (run_dir / "baseline.json").exists():
            continue
        values = pd.read_csv(args.series / entry["file"])["OT"].to_numpy(dtype=float)
        window, truth = values[: entry["input_length"]], values[entry["input_length"] :]
        forecast = predict({"value": window}, {}, entry["horizon"])
        baseline = {
            "model": TSCI_BASELINE_MODEL,
            "hyperparameters": {},
            "predictions": [float(v) for v in forecast],
            "actuals": [float(v) for v in truth],
            "written_by": "tsci_baseline.py (default-mode run: no-LLM reference)",
        }
        (run_dir / "baseline.json").write_text(json.dumps(baseline, indent=2))
        written += 1
    print(f"wrote {written} baselines under {args.tsci_runs}")


if __name__ == "__main__":
    main()
