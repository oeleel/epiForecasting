# Family-aware actions: design note (2026-12-08)

Todo item 3 of the week of 2026-11-23 asks whether the loop's recommendations fit each model family, for
example whether it proposes XGBoost-only actions to an LSTM, and, if not, for a family-aware component.
This note records what the code does today, one fix that has landed, and the larger decision (option 2
of it is implemented; option 3 is open).

## What the loop can change, per family

| Family | Actions offered to Agent 2 | Tunable values |
|---|---|---|
| `xgboost_direct` | all 7: `adjust_hyperparameter`, `reweight_training_samples`, `toggle_feature`, `adjust_floor_constraint`, `change_target_transform`, `set_training_window`, `stop` | XGBoost params, weights, feature groups, floor, transform, window (8 to 104 weeks) |
| `nf_lstm`, `nf_transformer` | `adjust_hyperparameter`, `set_training_window`, `stop` | 5 params each (`input_size`, `max_steps`, `learning_rate`, size, layers or heads); window from `input_size` + 4 weeks |
| `mlf_random_forest`, `mlf_linear` | `adjust_hyperparameter`, `set_training_window`, `stop` | 4 and 2 params; window from 72 weeks |
| `sf_autoarima`, `sf_autoets` | `adjust_hyperparameter`, `set_training_window`, `stop` | `season_length`; window from 2 x `season_length` (104 at the default 52) |

`set_training_window` on the bank families: option 2 below, implemented 2026-12-08 (commit
`feat(model-bank): set_training_window for every family, with per-family minimums`).

The catalog is already family-aware: `FluForecastAdapter.get_available_actions` builds it from each
family's `param_space()`, and `apply_action` rejects anything else. An LSTM run cannot apply an
XGBoost-only action.

## The mismatch that was found and fixed

The prompt text was not family-aware. Each bank-family run received curated knowledge-bank hints such
as `-> try set_training_window(weeks=12)` and `-> try reweight_training_samples(...)`: four high-confidence
entries in total, in both the Analyst's domain context and the Engineer's KNOWN FACTS block. Those
actions are not in a bank family's catalog, so following the hint gives a proposal that fails
validation; the loop then spends its single repair attempt, or ends the iteration with an error.

Fix (commit `8f65f9f`): a fact whose recommended action is missing from the active catalog now renders
as `-> needs set_training_window, not available for this model`. The fact stays visible, because the
statement itself is still true, but it no longer points at an action the model cannot take. XGBoost
prompts are byte-identical to before (checked by diffing the rendered domain context).

What the 2026-11-19 runs did (job logs 23164609 and 23165526, read 2026-12-08): no proposal failed
validation, so the 8B model kept to the catalog. The hints still steered it, through the nearest
parameter: on AutoETS and AutoARIMA it set `season_length=12` ("the growth phase requires a short training
window") and then `season_length=1`, which changes the seasonal period, not the training window; on the
LSTM and the transformer it shortened `input_size` to 12. Every one of these regressed. The fix above stops
the explicit hint, but the fact statements still say "12 weeks", so the same mapping can recur until the
families get a real window action (next section). They now have it, so bank-family prompts show
`-> try set_training_window(weeks=12)` again. For families whose minimum is above 12 weeks, the validator
rejects that exact value and the guardrail in the catalog names the minimum.

## Data-level actions for every family (option 2 implemented 2026-12-08)

The loop has real choices only on `xgboost_direct`. On the bank families it can change model parameters
only; on ARIMA and ETS that is one number. This is the main reason the 2026-11-19 runs show -19.2% on
XGBoost and between none and -3.8% elsewhere. It weakens the paper's claim that the framework works on
more than XGBoost.

Three of the actions are data operations, not XGBoost operations, so in principle they apply to any
model:

| Action | Bank families it could reach | Constraint |
|---|---|---|
| `set_training_window` | all: the runner slices each series' history before `fit`, and `predict` still gets the full history | Per-family minimum: an LSTM needs about `input_size` + 4 weeks to form one training window; ETS or ARIMA with `season_length = 52` needs two seasons, or it loses seasonality |
| `reweight_training_samples` | `mlf_*` and `nf_*`: mlforecast 1.1.0 passes `weight_col` to the model as `sample_weight`; neuralforecast 3.2.1 reads a `sample_weight` column | statsforecast 2.1.1 takes no per-row weights, so not ARIMA or ETS |
| oversampling a phase | `mlf_*` (duplicate rows); `nf_*` would need window sampling | no adapter action exists yet for any family |

Options:

1. **Keep bank families on hyperparameters only.** No work. The comparison then states that the loop's
   action space is family-dependent, and the non-XGBoost results stay near zero.
2. **Extend `set_training_window` to every bank family**, with a minimum that each family declares
   (`ForecastModel.min_train_weeks()`, defaulting to the current pipeline minimum). About one runner
   change, one contract method and tests. Every family, ARIMA and ETS included, then gets a knob that the
   lab's own rules (12 weeks on takeoff, 52 or 104 in a lull) already describe.
3. **Option 2 plus reweighting for the `mlf_*` and `nf_*` families** through each library's weight column.
   More work, four families; the runner would have to build the weight column from the phase labels the
   XGBoost path already computes.

Recommendation: option 2. It gives every family the action the curated knowledge talks about most,
it stays model-agnostic (one slicing rule in the runner), and the per-family minimum keeps it from
producing models that cannot train. Option 3 can follow if option 2 helps.

**Option 2 is implemented** (2026-12-08, commit `feat(model-bank): set_training_window for every
family, with per-family minimums`); option 3 is still open. What the code does:

- `ForecastModel.min_train_weeks(params, horizon)` declares each family's minimum; the adapter shows it
  as the lower guardrail and rejects a smaller window, and rejects an `adjust_hyperparameter` that would
  lift the minimum above a window already set. The runner (`src/model_bank/runner.py`) fits on the last
  N weeks through `ForecastModel.fit_window` and refuses a window below the minimum.
- `predict` does not undo the window: the statsforecast, mlforecast and neuralforecast wrappers forecast
  from the state or series stored at fit time, so a window fitted on is the window forecast from
  (checked per family; the runner docstring has the details).
- The minimums are larger than this note assumed for two families. The `mlf_*` lag set always includes
  lag 52, and the conformal intervals hold out 16 weeks, so their minimum is 72 weeks whatever `max_lag`
  is: the 12-week takeoff rule cannot reach them. ARIMA and ETS at `season_length` 52 admit only the
  104-week window. At default parameters the LSTM's minimum is 30 weeks (`input_size` 26 + 4).
- The two in-repo ensembles (`xgboost_direct` as a bank wrapper, `nn_quantile`) keep their features
  intact: they build features from the full history and fit only the rows in the window.

## Other parts of the prompt

- **Metrics**: every family is scored by the same evaluator (WIS, coverage, bias by phase, horizon and
  location), so the metric tables need no per-family formatting.
- **Domain context**: bank families get their own paragraph (family description plus the parameter table
  with current values and bounds); the XGBoost paragraph is used only for `xgboost_direct`.
