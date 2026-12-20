# Changelog

All notable changes to the horizoneval package. Versions follow [semantic versioning](https://semver.org/); before
1.0, a minor version (0.x) may change the Python API. The result file has its own version, `horizoneval_result`,
listed in [Result versions](https://kausalflow.com/horizoneval/reference/versions/).

## Unreleased

- **Evaluation as a service.** A GitHub Action (`uses: kausalflow/horizoneval@<ref>`, runs `horizoneval ci`) scores
  committed forecasts on every push, writes the status, verdict and leaderboard to the job summary and optionally
  the pull request, uploads the run folder and fails the check when the scores mislead. `horizoneval serve` answers
  `POST /v1/score` and `/v1/check` with the same result (no authentication; localhost by default).
- **Real-data case study** (docs, `results/case-restaurants`): twelve models from statsforecast, mlforecast,
  neuralforecast and TimeCopilot on 576 restaurants. Fixes it found:
  - The `tirex` forecaster asked TiRex for quantiles it refuses; it now uses TiRex's nine deciles.
  - CRPS is now computed on the quantile levels every compared model shares (`crps_levels` in `config.json`):
    packages report different levels, and each model's own grid made CRPS incomparable. Scores change only for
    frames whose models have different quantile levels.
  - Skill ladder: a series forecast without any error at some step (a closed day forecast as 0) is left out of that
    step's rungs and flagged (`exact_zero_errors`) instead of producing hundreds of nats; on a history shorter than
    the ladder's context where no fitted linear model beats the simple rule, no model is credited beyond linear
    (`linear_is_rule`).

## 0.1.0 (2026-12-20)

First release on PyPI: `pip install horizoneval`. Result file version 1.2.

- **Score forecasts made anywhere.** One long table in the layout of Nixtla's `cross_validation` output (the
  forecast frame), scored by one path (`horizoneval.evaluate`): MASE, sMAPE, scaled CRPS, coverage, skill in nats
  over a reference, by horizon and by series, with missing values and pre-flight checks (look-ahead, truth that
  disagrees with the history, an unstated seasonal period).
- **Converters for other packages** (`horizoneval.adapters`, pandas only): statsforecast, mlforecast,
  neuralforecast, TimeCopilot, sktime, darts, GluonTS and Prophet; horizoneval forecasters run inside TimeCopilot.
- **Choose a forecast.** Model confidence set, all-pairs tests with Holm's correction, Friedman/Nemenyi ranks,
  StepM and SPA against a reference, practical equivalence, per-horizon winners, an honest combination forecast,
  probability of best, winner's curse, segments and your own cost; the statistics are checked by simulation
  (`horizoneval.verify`).
- **Where the skill comes from.** The skill ladder of the *Naive forecasters* paper (`--ladder`), with the paper's
  calibration reproduced by `horizoneval replicate ladder`.
- **Published numbers reproduced.** All 98 M4 values and all 400 GIFT-Eval naive and seasonal naive values
  (`horizoneval replicate m4 | gift-eval`, `replicate` extra).
- **Benchmark your own forecasters.** A registry (`@forecaster`), baselines, synthetic datasets, GIFT-Eval suites,
  foundation models through TimeCopilot (`tsfm` extra), the Entropic Force neural forecasters (`physics` extra),
  CSV/JSON outputs and a static HTML report per run.
- **For AI assistants.** One tool registry behind the CLI (`--json`), the MCP server (`horizoneval-mcp`, `mcp`
  extra), the Agent Skill and function-calling definitions, all returning the same versioned
  `result.horizoneval.json` with a `status` that says whether the choice may be acted on.
- Works with pandas 2 and pandas 3, on Python 3.11 to 3.14.
