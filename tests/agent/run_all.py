"""Run every test module in tests/agent/ in a single process.

This is the no-pytest fallback test runner. Each test_*.py file
exposes a `main()` that exits 0 on success / 1 on any failure. We
import each, dispatch their ALL list, and tally totals.

Usage:
    PYTHONPATH=. python tests/agent/run_all.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODULES = [
    "tests.agent.test_run_tracker",
    "tests.agent.test_config",
    "tests.agent.test_sample_weights",
    "tests.agent.test_adapter_actions",
    "tests.agent.test_prompts",
    "tests.agent.test_wis",
    "tests.agent.test_orchestrator",
    "tests.agent.test_model_bank",
    "tests.agent.test_model_selection",
    "tests.agent.test_run_report",
    "tests.agent.test_phase_segmentation",
    "tests.agent.test_knowledge_bank",
    "tests.agent.test_experiment_import",
    "tests.agent.test_peak_rectification",
    "tests.agent.test_forecast_panels",
    "tests.agent.test_gated_emphasis",
    "tests.agent.test_prepare_flu_series",
    "tests.agent.test_score_comparison",
    "tests.agent.test_run_tsci_batch",
    "tests.agent.test_heldout_rescore",
    "tests.agent.test_export_hindcast_tables",
    "tests.agent.test_oversampling",
    "tests.agent.test_phase_scheme",
    "tests.agent.test_demo_knowledge_bank",
    "tests.agent.test_report_builder",
    "tests.agent.test_significance",
    "tests.agent.test_significance_test",
]


def main():
    total = 0
    failed = 0
    for mod_name in MODULES:
        print(f"\n=== {mod_name} ===")
        mod = importlib.import_module(mod_name)
        for fn in getattr(mod, "ALL_TESTS", getattr(mod, "ALL", [])):
            total += 1
            try:
                fn()
                print(f"  PASS  {fn.__name__}")
            except Exception as e:
                print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
                failed += 1
    print()
    print("=" * 50)
    print(f"  {total - failed}/{total} passed")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
