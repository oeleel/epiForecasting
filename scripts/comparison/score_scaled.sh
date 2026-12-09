#!/bin/bash
# Score the scaled comparison (December 2026) end to end, on CPU, after its jobs finish:
#   sbatch -J score-scaled --dependency=afterany:<tsci and ours job ids> \
#       scripts/slurm/cpu.sbatch bash scripts/comparison/score_scaled.sh
# Steps: (1) the no-LLM XGBoost baseline beside each default-mode TSci run; (2) in-sample scores;
# (3) both frameworks' chosen configurations refitted at the next pinned cutoff; (4) held-out
# scores with the paired test. Setup and job ids: documentation/experiments/2026-12-scaled-comparison.md.
# Our runs are found from their job logs (logs/ours-<cutoff>-<job id>.out, one `agent improve` each).
set -euo pipefail

SCRATCH="${SCRATCH_ROOT:-/scratch/$USER/epiForecasting}"
TSCI_ROOT="${TSCI_ROOT:-$HOME/TimeSeriesScientist}"
TSCI_PYTHON="$TSCI_ROOT/.venv/bin/python"
SERIES="$SCRATCH/tsci_comparison/series_scaled"
TSCI_RUNS="$SCRATCH/tsci_comparison/runs_scaled_default"
OUT="$SCRATCH/tsci_comparison/scaled"
mkdir -p "$OUT"

mapfile -t run_ids < <(grep -h -o "=== run_id: [0-9a-f-]*" "$SCRATCH"/logs/ours-20??-??-??-*.out | awk '{print $3}' | sort -u)
if [ "${#run_ids[@]}" -eq 0 ]; then
    echo "no runs of ours found in $SCRATCH/logs/ours-<cutoff>-*.out" >&2
    exit 1
fi
our_dirs=()
for id in "${run_ids[@]}"; do our_dirs+=("$SCRATCH/agent_runs/$id"); done
echo "our runs: ${run_ids[*]}"
echo "tsci runs: $(ls "$TSCI_RUNS"/*/results.json | wc -l) with results"

echo "== 1. TSci no-LLM baselines"
"$TSCI_PYTHON" scripts/comparison/tsci_baseline.py --tsci-root "$TSCI_ROOT" --tsci-runs "$TSCI_RUNS" --series "$SERIES"

echo "== 2. in-sample scores"
.venv/bin/python scripts/comparison/score_comparison.py --tsci-runs "$TSCI_RUNS" --series "$SERIES" \
    --our-runs "${our_dirs[@]}" --out "$OUT/insample.md" > /dev/null

echo "== 3. held-out refits at the next cutoff"
.venv/bin/python scripts/comparison/heldout_rescore.py ours --runs-dir "$SCRATCH/agent_runs" \
    --run-ids "${run_ids[@]}" --out "$OUT/heldout"
# The scaled series hold all nine pinned cutoffs, so each run's next cutoff is in the same set;
# runs at the last cutoff have none and are skipped.
"$TSCI_PYTHON" scripts/comparison/heldout_rescore.py tsci --tsci-root "$TSCI_ROOT" --tsci-runs "$TSCI_RUNS" \
    --series "$SERIES" --out "$OUT/heldout" --skip-missing-next

echo "== 4. held-out scores"
heldout_dirs=()
for id in "${run_ids[@]}"; do heldout_dirs+=("$OUT/heldout/ours/$id"); done
.venv/bin/python scripts/comparison/score_comparison.py --tsci-runs "$OUT/heldout/tsci_runs" --series "$SERIES" \
    --our-runs "${heldout_dirs[@]}" --out "$OUT/heldout.md" > /dev/null

echo "wrote $OUT/insample.md and $OUT/heldout.md"
