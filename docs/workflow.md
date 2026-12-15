# From question to chosen forecast

Most forecasting work follows the same four steps, whatever the tools. You **scope** the problem, you **make
forecasters** (your own, or ones from a package), you **evaluate** them on the past, and you **choose** the one to
use from now on. This page walks through each step, says which part of horizoneval does it, and marks where
horizoneval does not help yet.

The marks are honest on purpose. This page is also the map we use to decide what to build next.

| Mark | Meaning |
|---|---|
| **Built** | horizoneval does this step, and it is tested. |
| **Partly** | horizoneval helps, but you still do part of it by hand or with another tool. |
| **Gap** | horizoneval does not do this yet. The page says what you can do meanwhile. |

The diagram shows the four steps, the horizoneval modules in each one, and the gaps (red, dashed). The dotted arrow
at the end is the loop you go round when new data arrives.

```mermaid
flowchart TB
  subgraph S1["1. Scope: Partly"]
    direction LR
    s_cost["<b>cost=</b> · metrics.cost<br/>what a miss costs you"]
    s_ser["<b>period= · segment=</b><br/>series table: seasons, groups"]
    s_ref["<b>reference=</b><br/>the yardstick model"]
    s_gap["GAP<br/>no data profile, no season detection,<br/>no advice on how many windows"]:::gap
    s_cost ~~~ s_ser ~~~ s_ref ~~~ s_gap
  end
  subgraph S2["2. Make forecasters: Partly"]
    direction LR
    c_base["<b>baselines</b><br/>naive, seasonal naive, drift, mean"]
    c_own["<b>registry · models/</b><br/>your own f(Y, h, period)"]
    c_tsfm["<b>tsfm</b><br/>foundation models via TimeCopilot"]
    c_pkg["<b>adapters.from_*</b><br/>statsforecast … Prophet backtests"]
    c_gap["GAP<br/>backtest your forecaster on your data,<br/>outside inputs, counting tuning"]:::gap
    c_base ~~~ c_own ~~~ c_tsfm ~~~ c_pkg ~~~ c_gap
  end
  subgraph S3["3. Evaluate: Built"]
    direction LR
    e_frame["<b>frame · checks</b><br/>one table, pre-flight checks"]
    e_eval["<b>evaluate · metrics</b><br/>one scoring path"]
    e_stats["<b>stats · ladder · settings</b><br/>is it real? where is the skill?"]
    e_out["<b>report · result · tools · explain</b><br/>report.html, result.json, MCP"]
    e_frame --> e_eval --> e_stats --> e_out
  end
  subgraph S4["4. Choose: Built, then Gap"]
    direction LR
    p_choose["<b>choose · verify</b><br/>probability of best,<br/>winner's curse, groups"]
    p_sel["<b>model selection</b> (in review)<br/>confidence set, per horizon,<br/>combination"]:::review
    p_gap["GAP<br/>from choice to forecast,<br/>watching after deploy"]:::gap
    p_choose ~~~ p_sel ~~~ p_gap
  end
  S1 --> S2 --> S3 --> S4
  S4 -. "new data arrives" .-> S3
  classDef gap fill:#fde8e7,stroke:#b42318,stroke-width:1.5px,stroke-dasharray:5 3,color:#7a271a
  classDef review fill:#fff6db,stroke:#b54708,color:#7a2e0e
```

## The map at a glance

| Step | What you decide | Where it lives in horizoneval | Support |
|---|---|---|---|
| 1. Scope | What to forecast, how far ahead, the season, what a miss costs, which groups matter | `cost=` and `segment=` of `evaluate`, the series table, `metrics.cost` | **Partly** |
| 2. Make forecasters | Which models to try | `baselines`, `registry`, `models/`, `tsfm`, `adapters` | **Partly** |
| 3. Evaluate | How each model did on the past, and whether differences are real | `evaluate`, `frame`, `checks`, `metrics`, `stats`, `ladder`, `settings`, `report`, `result` | **Built** |
| 4. Choose | Which model to use, how sure that is, and how to use it | `choose`, `verify`, model selection (in review) | **Built** for the choice, **Gap** after it |

## 1. Scope the problem

Before any model, you decide what a good forecast means for you.

- **What to forecast.** Which series, at what frequency (hourly, daily, monthly).
- **How far ahead.** The *horizon*: the number of steps you need, for example 14 days.
- **The season.** How many steps make one cycle (7 for daily data with a weekly pattern, 24 for hourly data with a
  daily one). Some scores compare against "same time last cycle", so this number matters.
- **What a miss costs.** Running out of stock may cost far more than holding too much. That changes which model is
  best for you.
- **Which groups may need different models.** Products, regions, stores.
- **How much of the past to replay.** The number of *windows* (past dates to forecast from) and the gap between them.

**What horizoneval gives you**

| You decide | How you tell horizoneval |
|---|---|
| What a miss costs | `evaluate(..., cost="linlin:0.9")` or `--cost`: shortfalls cost 9 times overshoots; `pinball:0.95` for a high quantile; or your own function. The cost then decides the choice. See [Your cost, not ours](explain/choosing.md#your-cost-not-ours). |
| The season | `period=` for every series, or a series table (`unique_id`, `dataset`, `period`) when they differ. |
| Groups | `segment=`, a column of the series table. horizoneval checks whether a model per group really beats one model overall. |
| The yardstick | `reference=`: the simple model every other model is measured against, usually the seasonal naive. |
| Horizon and windows | For `horizoneval run`: `--h`, `--windows`, `--step`. For forecasts from other packages: whatever their backtest used, read from the frame. |

**Support: Partly.** You can state every choice above, but horizoneval does not help you make them.

!!! warning "Gaps in scoping"
    - **No look at the data first.** Nothing profiles your history before you start: how long each series is, how
      much is missing, how many zeros, whether there is a season and how long it is. The season is never guessed:
      `horizoneval score` uses 1 (no season) unless you pass `--period`, and no check warns when the data clearly has
      one.
    - **No advice on windows.** How many past windows you need for a confident choice depends on how noisy your
      series are. horizoneval measures that confidence after the fact (probability of best), but does not tell you
      beforehand that, say, 3 windows will not be enough.
    - **The scope is not one object.** Horizon, season, cost, reference and groups are arguments spread over
      different calls. They are recorded after a run (`config.json`, `horizoneval diff`), not written down before it.

    **Meanwhile:** look at your series in a notebook, set `period` yourself, and start with at least 5 windows.

## 2. Make forecasters

There are four ways to get forecasters into a comparison, and you can mix them.

| Route | When | Where |
|---|---|---|
| **Simple baselines** | Always. Every other model has to beat them. | `horizoneval.baselines`: naive, seasonal naive, drift, mean. Naive and seasonal naive also give ranges (quantiles) from their own past errors. |
| **Invent your own** | You have an idea for a new method. | One function `f(Y, h, period) -> F` in `src/horizoneval/models/`, registered with `@forecaster("name")` (`horizoneval.registry`). Copy `damped_drift.py`. See [Add a forecaster](guides/add-forecaster.md). |
| **Foundation models** | You want large pretrained models (Chronos, TimesFM, ...). | `horizoneval.tsfm`, through TimeCopilot (`tsfm` extra). |
| **Any other package** | You already use statsforecast, mlforecast, neuralforecast, TimeCopilot, sktime, darts, GluonTS or Prophet. | Run that package's own backtest, then convert its output with `horizoneval.adapters` (`from_nixtla`, `from_sktime`, `from_darts`, `from_gluonts`, `from_prophet`; `combine` puts them side by side). See [Score forecasts from any package](guides/score-forecasts.md). |

Going the other way, `adapters.timecopilot_model` turns your own forecaster into a TimeCopilot model, and
`adapters.forecast_long` runs it on a long table (`unique_id`, `ds`, `y`) to forecast the future.

**Support: Partly.** Making and wrapping forecasters is built. Running *your own* forecaster over *your own* data
is not.

!!! warning "Gaps in making forecasters"
    - **Your forecaster on your data needs a detour.** `horizoneval run` replays the past only on the built-in data
      (`synthetic:...`, `gift:...`). To backtest a forecaster from `models/` on your own table, you go through
      TimeCopilot (`adapters.timecopilot_model`) or write the loop yourself. This is the largest gap between step 2
      and step 3.
    - **One input only.** The contract `f(Y, h, period)` sees the past values of the series and nothing else: no
      prices, weather, holidays or other known-in-advance inputs, and no product/store hierarchy. Models that need
      them have to live in another package and come in through the adapters.
    - **Tuning is invisible.** If you try 50 settings of one model and keep the best, horizoneval sees one model and
      cannot correct for the other 49. The winner's curse check (step 4) only covers the models you hand it.
    - **Run time is not recorded for outside forecasts.** `horizoneval run` times each model, but forecasts from
      other packages arrive without their run time, so "fast enough" cannot be part of the choice automatically.

## 3. Evaluate

Evaluation replays the past: each model forecasts from several past dates, and every forecast is compared with what
really happened. [How the evaluation works](explain/evaluation.md) explains this step by step.

| What happens | Module |
|---|---|
| All forecasts, from any tool, become one table (the *forecast frame*) | `horizoneval.frame` ([reference](reference/frame.md)) |
| Mistakes that would make the scores lie are caught before scoring: a forecast that copied the truth, wrong units, crossing ranges, two identical models | `horizoneval.checks` ([Can you trust a comparison?](explain/trust.md)) |
| One scoring path for everything | `horizoneval.evaluate` |
| Scores: MAE, MSE, MASE, sMAPE, pinball, CRPS, interval coverage, your own cost | `horizoneval.metrics` (also as Nixtla losses: `horizoneval.nixtla`) |
| Is a difference real? Bootstrap intervals, paired tests, Friedman/Nemenyi, a significance check simulated on your own data | `horizoneval.stats` |
| How far ahead can you trust it? Error by forecast step | `Evaluation.by_horizon` |
| Where a model's skill comes from: a simple rule, a linear model, or something beyond linear | `horizoneval.ladder` ([Where does a model's skill come from?](explain/skill-ladder.md)) |
| Why two runs disagree | `horizoneval.settings` (`horizoneval diff`) |
| A report you can open in a browser, and one JSON result for scripts and AI assistants | `horizoneval.report`, `horizoneval.result`, `horizoneval.tools`, `horizoneval.explain` |
| Proof the scoring is right: published M4 and GIFT-Eval numbers reproduced | `horizoneval.replicate` ([Do our numbers match?](explain/replication.md)) |

**Support: Built.** This is the core of horizoneval and the most tested part.

!!! note "Smaller gaps in evaluation"
    - **Scores are for single values and ranges.** There are no scores for forecasts of several series jointly (for
      example whether store forecasts add up to the region forecast).
    - **Some checks from the naive-forecaster paper are not built yet:** the surrogate test, the equivariance probes
      and the horizon law.

## 4. Choose a model

A leaderboard says which model did best on the past. You need to know which one to use from now on, and how sure
that is. [Choosing a forecast](explain/choosing.md) explains each answer.

| Question | Module |
|---|---|
| Which model, and how sure? Probability of best and the expected cost of picking each one | `horizoneval.choose` (`evaluate(..., decide=True)`, the default) |
| Will it hold up? How much the backtest flatters its winner (the winner's curse) | `horizoneval.choose` |
| One model, or one per group? | `horizoneval.choose`, with `segment=` |
| Does your cost pick a different model than the usual scores? | `horizoneval.choose` |
| Can these numbers be trusted? Simulations where the right answer is known | `horizoneval.verify` |
| Which models can the data not rule out, which one to pick among them, a model per horizon, and an average of the good ones | model selection: model confidence set, Holm-corrected pairwise tests, per-horizon winners, combination ([in review](https://github.com/kausalflow/horizoneval/pull/3)) |

**Support: Built** for making the choice. **Gap** for what comes after it.

!!! warning "Gaps after the choice"
    - **From choice to forecast.** The result names the winning model, but not how to rerun it. For a horizoneval
      forecaster, `adapters.forecast_long` makes the future forecast; for a model from another package you go back
      to that package and set it up again by hand.
    - **A model per group is advice, not a forecast.** When a model per group wins, nothing assembles the forecasts
      of the chosen model for each group into one table.
    - **No check after you deploy.** Once new data arrives, nothing compares the chosen model's new errors with what
      the evaluation promised, or says when it is time to choose again. You can rerun `evaluate` on the new windows
      and `horizoneval diff` the two runs, but that is a manual loop.

## Where to improve next

Ranked by how much of the workflow each one unblocks.

1. **Backtest any registered forecaster on your own data.** A `horizoneval.backtest(models, train, h, windows,
   step)` that returns a forecast frame, and `horizoneval run --data my_history.parquet`. It closes the gap between
   step 2 and step 3 without TimeCopilot, and reuses the rolling-window code that `horizoneval run` already has.
2. **A scoping step.** `horizoneval profile history.parquet`: series lengths, missing values, zeros, the frequency,
   a suggested season, and the most windows the history allows for a given horizon. It writes a small scope file
   (horizon, season, windows, cost, reference, groups) that `run`, `score` and the adapters read, so step 1 is
   written down before step 3. A pre-flight warning when `period` is 1 but the data has a clear season.
3. **From choice to forecast.** Record in `result.json` how to reproduce the chosen model (its package, its
   settings), and add `horizoneval forecast --from results/my-run` for horizoneval forecasters, including a model per
   group and the combination.
4. **Watch after deploying.** `horizoneval monitor`: score the chosen model on windows newer than the evaluation,
   compare with the expected loss the decision promised, and say when to choose again. It reuses `evaluate`, so there
   is still one scoring path.
5. **Known-in-advance inputs.** An optional second contract `f(Y, h, period, X)` for prices, holidays and
   weather, leaving the current one unchanged.
6. **Count the cost of running a model.** Accept run time per model with outside forecasts, so the choice can prefer
   the cheapest model among those the data cannot rule out.
7. **Count tuning.** Let a frame mark several columns as one model family, so the winner's curse check corrects for
   settings that were tried and dropped.
