# Result versions

Programs, scripts and AI assistants read the result file (`result.horizoneval.json`) field by field, so a field that
changes meaning or disappears breaks them quietly. Every such change gets a new version, written inside the file as
`horizoneval_result`, and a schema at `https://kausalflow.com/horizoneval/schema/result-<version>.json` (the file's
`$schema` field points to it). Adding a field also gets a version, so readers can tell what to expect.

If you read results in your own code, check `horizoneval_result` first and refuse versions you do not know.

## 1.3

- New `ladder.horizon` (present when the ladder was asked for): the horizon law of the naive-forecaster paper. One
  row per dataset, model and forecast step with `skill` over repeating the last value (nats, mean over series),
  `skill_se`, `h_times_skill` and `expected_best_linear`, the best skill a linear forecaster can reach at that step
  according to the law fitted on the history. The rungs `ladder_classic` and `ladder_linear` are included.
- New `ladder.datasets.<name>.horizon_law`: the law's fit (`regime` stationary or integrated, `limit` and what it
  is the limit of, `drift`, `drift_share`, `expected`).
- New ladder flags: `horizon_wrong_symmetry` (a model worse than repeating the last value at the far steps),
  `horizon_drift` (the law does not apply) and `check_horizon` (an independent check of the linear rung against the
  law; `values.agrees`).

## 1.2

- The file is now called `result.horizoneval.json` (and `explanation.horizoneval.json`), so it cannot be mistaken
  for another tool's `result.json`, and `*.horizoneval.json` finds every horizoneval document. Run folders written
  before 1.2 hold `result.json`; horizoneval still reads them (`horizoneval.result.read`, the `read_result`,
  `explain` and `diff` tools).
- New `status`: whether the choice may be acted on, as fields rather than sentences. `level` is `ok`, `caution`
  (a best guess: each reason says why) or `do_not_use` (the scores mislead: look-ahead, a truth that disagrees with
  the history, an unstated seasonal period). `act_on_choice` is true only when `level` is `ok`. `reasons` lists
  every caveat with a code; `datasets` says per dataset whether the lead was verified and which models the data
  cannot rule out (`tied_with`).
- New `$schema`, and `run.series_sha256_16`: a fingerprint of the set of series, so repeated tries on the same
  question can be counted (see `attempts.horizoneval.json` in the run folder).
- New pre-flight checks: `seasonality_unstated` (an error when the history clearly repeats and no period was given)
  and `untrusted_text` (names with line breaks or control characters).

## 1.1

- `choice.<dataset>.model` is the pick of the systematic selection; new `choice.<dataset>.selection` (model
  confidence set, all-pairs tests, ranks, per-horizon winners, practical equivalence, models shown to beat the
  reference) and top-level `combination`.

## 1.0

- First version: `verdict`, `choice`, `confidence`, `segments`, `cost_disagreement`, `leaderboard`, `summary`,
  `checks`, `failures`, `run`, and `ladder` when asked for.
