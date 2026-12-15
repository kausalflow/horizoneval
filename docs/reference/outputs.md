# Outputs of a run

`horizoneval run`, `horizoneval score` and `Evaluation.write` all write the same folder.

| File | Contents |
|---|---|
| `forecasts.parquet` | the forecast frame: every forecast of every model, re-scorable with `horizoneval score` |
| `train.parquet` | the history the scaled scores used |
| `series.csv` | dataset and period of each series |
| `scores.csv` | every score per model, dataset, window (cutoff) and series |
| `by_horizon.csv` | scaled error by forecast step |
| `summary.csv` | means per model and dataset, with rank |
| `leaderboard.csv` | means over datasets, sorted by mean rank |
| `tests.csv` | bootstrap intervals and paired tests per model, dataset and metric |
| `ranks.json` | Friedman test and Nemenyi critical difference |
| `ladder.json`, `ladder_rungs.csv`, `ladder_models.csv` | with `--ladder`: each model's skill split into a simple rule (F), a linear model (L) and beyond linear, with the verdict of the decision rule |
| `explanation.horizoneval.json` | the answer in plain sentences, how to read each table, caveats, why to trust it, and every quotable number with its percentage and 95% interval (`horizoneval explain`) |
| `decision.json` | which model to choose: the verdict, the selection per dataset (models the data cannot rule out, the pick and its rule, every pair tested with Holm's correction, ranks, per-horizon winners), probability of best, winner's curse, segments, cost disagreements |
| `result.horizoneval.json` | the versioned result document every entry point returns, starting with `status` (whether to act on the choice); see [Use from an AI assistant](../guides/ai-assistants.md) and [Result versions](versions.md). Runs written before version 1.2 hold `result.json`, which is still read |
| `attempts.horizoneval.json` | every run on the same series written into the same results folder, with its settings and its choice; `runs.horizoneval.jsonl` in the parent folder is the log behind it |
| `checks.json` | pre-flight findings on the raw forecasts |
| `confidence.csv` | probability of best and expected loss per model and dataset |
| `config.json` | settings, failures, fingerprints, and `settings`: everything that can change a score (compare runs with `horizoneval diff`) |
| `report.html` | everything above as one static page, light and dark |

Commit a run folder to keep it; `uv run horizoneval index` builds `results/index.html` linking them all.
