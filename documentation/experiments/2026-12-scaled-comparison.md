# Scaled comparison with TimeSeriesScientist (December 2026): setup and audit log

Started 2026-12-08. This file records how every number in the scaled comparison was produced: code
commit, data snapshot, job ids. Results are added below as the jobs finish.

## Why this run

The first comparison (`2026-11-tsci-comparison-results.md`) had two limits: TSci ran with one model
(XGBoost) instead of its default selection, and 15 series were too few for a held-out conclusion. This run
fixes both: TSci in its default mode (the LLM proposes candidates from its 21 models, the best 3 are
ensembled), on 49 locations x 9 cutoffs.

## Setup

| Item | Value |
|---|---|
| Data snapshot | `data/raw/flusight_hospital_admissions.csv` on Rivanna, refreshed 2026-12-08 (job `data-refresh`), last week 2026-11-28, sha256 `3d7377cec1d7cc40fa7a5dcd621f3d9efa599dc655dd1f1371cbaa4866684cc6` |
| Training start | 2022-02-05 (`TRAIN_START_DATE`) |
| Cutoffs | the 9 pinned stride-4 cutoffs: 2025-10-04, 2025-11-01, 2025-11-29, 2025-12-27, 2026-01-24, 2026-02-21, 2026-03-21, 2026-04-18, 2026-05-16 |
| Horizon | 4 weeks |
| Locations | every location in the cache except US: 52, of which 49 are usable |
| Skipped | Massachusetts (25), Minnesota (27), West Virginia (54) at every cutoff: each has a missing value after 2022-02-05, and TSci reads a series by row position, so a gap would shift every later week. Listed in the manifest's `skipped` |
| Series | 441, in `/scratch/pfw5ty/epiForecasting/tsci_comparison/series_scaled/` (`prepare_flu_series.py --skip-missing`, commit `1aeb390`) |
| TSci | default mode, `qwen3:8b` on Ollama 0.19.0, one V100 per job (`scripts/slurm/llm.sbatch`), commit `da2807c` of `run_tsci_batch.py` |

## Jobs

| Job ids | Name | What | Output |
|---|---|---|---|
| 24160235-24160237 | `tsci-default-0..2` | TSci default mode on the 15 series of the first comparison (5 states x 3 cutoffs, data sha256 `b56afa4a...`), for a direct before/after with the one-model run | `tsci_comparison/runs_default/` |
| 24160385-24160396 | `tsci-scaled-0..11` | TSci default mode on the 441 series, `--shard i/12` | `tsci_comparison/runs_scaled_default/` |
| 24160238 | `llm-8b` | first LLM comparison run, `qwen3:8b`. **Invalid**: died at iteration 5 with "model not found" (see the note below) | `agent_runs/20261208-225423-47b0` |
| 24160239 | `llm-27b` | first LLM comparison run, `qwen3.8:27b` (Q4); completed (2 iterations, both regressions, no invalid JSON) but superseded by the paired rerun | `agent_runs/20261208-225552-9a65` |
| 24160577 | `llmcmp-8b` | LLM comparison: `agent improve`, `xgboost_direct`, cutoffs 2025-11-29, 2025-12-27, 2026-01-24, 52 locations, `qwen3:8b` on Ollama 0.40.21, commit `ef4351f` (with the repeat guard) | `agent_runs/` |
| 24160578 | `llmcmp-27b` | the same three runs with `qwen3.8:27b` (Q4) | `agent_runs/` |

Note on 24160238: Ollama 0.40.21 was first given the 0.19.0 install's model folder through a symlink.
Both 0.40 servers started at once on it, and when the 27b job's pull wrote the new `manifests-v2` layout,
the 8b server stopped finding `qwen3:8b` (HTTP 404 at 17:58:30). The 0.19.0 servers of the TSci jobs read
the old layout and were not affected (no failed series). Ollama 0.40.21 now has its own folder,
`~/opt/ollama-0.40.21/models`, with both models pulled into it (job 24160512). After the TSci jobs end,
remove `qwen3.8` and the `manifests-v2`/`metadata` folders from `~/opt/ollama/models`.

All paths are under `/scratch/pfw5ty/epiForecasting/`. Each job log is `logs/<name>-<job id>.out` and
starts with the node, GPU, LLM and commit.

First observation: one default-mode series takes about 2.5 minutes on a V100 (the Virginia runs selected
XGBoost, ARIMA and Prophet and averaged them), so the 441 series need about 18 GPU-hours.

## Still to run

- Our loop on the same 49 locations and 9 cutoffs, after the loop fixes of 2026-12-08 merge (repeated-
  action guard; training window for every family). It must use the same data snapshot: the cache's
  7-day lifetime ends 2026-12-15, after which a run would refresh it.
- Scoring: MAE on the rows both frameworks forecast (`score_comparison.py`), held-out first
  (`heldout_rescore.py`: each framework's chosen configuration scored on the next cutoff), with the paired
  significance test.

## Results

### TSci default mode (status 2026-12-09)

- 15 original series: 15 of 15 done, none failed.
- 441 scaled series: 369 done, none failed. Ten of the twelve 5-hour shards timed out: later cutoffs
  have longer series, and runs took up to about 8 minutes, not the 2.5 minutes the first series
  suggested. The ten shards were resubmitted as jobs 24212075-84 (`tsci-scaled-r*`); the batch skips
  finished series. Compute so far: about 58 GPU-hours on V100s, against the 18 estimated.

### Our loop on the same split

Jobs 24212085-93 (`ours-<cutoff>`), one `agent improve` per cutoff, `xgboost_direct`, 52 locations,
`qwen3:8b` on Ollama 0.19.0, commit `f448e60` (both loop lanes merged: repeat guard, family windows; the
XGBoost path's prompts are as in `ef4351f`). Queued on fair-share priority on 2026-12-09. The Rivanna
checkout is not moved while any of them can still start, so all nine run the same code.

### Scoring

Job 24212835 (`score-scaled`, CPU, `--dependency=afterany` on all TSci and loop jobs) pulls the scoring
code and runs `scripts/comparison/score_scaled.sh`: TSci's no-LLM XGBoost baselines
(`tsci_baseline.py`), in-sample scores, both frameworks' chosen configurations refitted at the next
pinned cutoff (`heldout_rescore.py`; TSci's ensemble weights are recovered exactly from its stored
forecasts, checked on 391 runs), and held-out scores with the Diebold-Mariano test (forecast date as
the unit, max lag 0 because the cutoffs are a horizon apart). Output:
`/scratch/pfw5ty/epiForecasting/tsci_comparison/scaled/{insample,heldout}.md`. Held-out covers the
first eight cutoffs (the ninth has no next pinned cutoff), so the test has eight dates.

### Finding: the knowledge bank's 12-week window rule hurts XGBoost every time

The curated rule `train-short-window-on-takeoff` recommends `set_training_window(weeks=12)` in a growth
phase. In the six LLM-comparison runs (jobs 24160577, 24160578) the agent tried it five times; every time
WIS roughly doubled (123.6 -> 268.7, 131.1 -> 238.4, 102.7 -> 143.6, and similar) and the change was
reverted. The October peak-rectification sweep had already measured the same thing: `window_12` was the
worst configuration tested (WIS 238.3 against a baseline near 121;
`2026-10-peak-rectification-results.md`). Those sweep results were never imported into the knowledge bank
the Rivanna runs use (`python -m agent knowledge import-experiment`), so the agent sees the rule but not
the evidence against it. Whether to keep, scope or retire the rule is the advisor's call; importing the
experiment entries is mechanical.
