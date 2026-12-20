# Evaluation as a service

You do not need to run Python yourself to have forecasts scored. horizoneval can score them in two places:

- **In your GitHub repository**, every time forecasts change: a GitHub Action reads the forecast table you committed,
  writes a short summary on the run page (and, if you want, on the pull request), keeps the full report as a
  download, and fails the check when the scores would mislead.
- **Over HTTP**, from any program or language: start `horizoneval serve` and send the tables as CSV text; the answer
  is the same `result.horizoneval.json` that every other way in returns.

Both are thin layers over the same scoring code, so a number never depends on how you asked for it (a test checks
that the Action's command and the HTTP server return byte-identical results to the Python API).

## GitHub Action

Commit your forecasts in the [forecast frame](../reference/frame.md) layout (the table Nixtla's `cross_validation`
returns: `unique_id`, `ds`, `cutoff`, `y`, one column per model) and the history, then add a workflow:

```yaml
# .github/workflows/forecasts.yml
name: forecasts
on: [push, pull_request]
permissions:
  contents: read
  pull-requests: write          # only for comment: "true"
jobs:
  score:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - id: he
        uses: kausalflow/horizoneval@main      # pin a release tag or commit for reproducible numbers
        with:
          forecasts: forecasts/cv.csv
          train: forecasts/train.csv
          period: 7
          reference: SeasonalNaive
          comment: "true"
      - run: echo "chose ${{ steps.he.outputs.model }} (status ${{ steps.he.outputs.status }})"
```

What you get:

- **A summary on the run page** (and on the pull request with `comment: "true"`, updated in place on every push): the
  status first, then the reasons for caution, the verdict in plain sentences and the leaderboard.
- **The run folder as an artifact** named `horizoneval-run`: `report.html`, `result.horizoneval.json`, every CSV and
  `summary.md`. Turn it off with `upload: "false"`.
- **A check that fails when the scores mislead.** By default the job fails when the status is `do_not_use` or when
  horizoneval refuses to score (look-ahead, a history that disagrees with the truth, an unstated seasonal period).
  `fail-on: caution` also fails it when the choice is only a best guess (tied models, an unverified lead, few
  series); `fail-on: never` only reports.

| Input | Default | Meaning |
|---|---|---|
| `forecasts` | required | forecast table, CSV or parquet |
| `train` | | history (`unique_id`, `ds`, `y`), needed for MASE and scaled CRPS |
| `series` | | optional table (`unique_id`, `dataset`, `period`, segment columns) |
| `period` | | seasonal period; leave empty only for series that are not seasonal |
| `reference` | | model column for skill and paired tests |
| `cost` | | your own cost, e.g. `linlin:0.9`; it decides the choice |
| `segment` | | column of `series` whose groups may each deserve a model |
| `prefer` | | `simplest`, or your own order of model names separated by commas |
| `out` | `horizoneval-run` | folder for the run |
| `fail-on` | `do_not_use` | `do_not_use`, `caution` or `never` |
| `comment` | `false` | post the summary on the pull request |
| `upload` | `true` | upload the run folder as an artifact |

| Output | Meaning |
|---|---|
| `status` | `ok`, `caution`, `do_not_use` or `refused` |
| `act-on-choice` | `true` only when the status is `ok` |
| `model` | the chosen model per dataset, as `dataset=model` pairs |
| `result` | path of `result.horizoneval.json` (empty when refused) |
| `summary` | path of the Markdown summary |

The Action runs `horizoneval ci` from its own checkout, so the version you pin in `uses:` is the version that scores.
Run the same thing locally with:

```bash
pip install horizoneval
horizoneval ci forecasts/cv.csv --train forecasts/train.csv --period 7 --summary summary.md
```

The repository runs its own Action on [examples/action](https://github.com/kausalflow/horizoneval/tree/main/examples/action)
in the `action` workflow.

## HTTP server

```bash
pip install horizoneval
horizoneval serve --port 8008          # http://127.0.0.1:8008
```

| Endpoint | Body | Answer |
|---|---|---|
| `POST /v1/score` | JSON: `forecasts` (CSV text), optional `train`, `series` (CSV text) and any option of the `score` tool (`period`, `reference`, `cost`, ...) | `result.horizoneval.json`; with `?format=markdown`, the summary |
| `POST /v1/check` | JSON: `forecasts`, optional `train` and `period` | the pre-flight checks |
| `GET /v1/tools` | | the JSON Schemas of both |
| `GET /health` | | the result version |

```bash
jq -n --rawfile f cv.csv --rawfile t train.csv '{forecasts: $f, train: $t, period: 7}' \
  | curl -s -X POST localhost:8008/v1/score -H 'Content-Type: application/json' -d @- | jq .status
```

```python
import requests

doc = requests.post("http://localhost:8008/v1/score", json={
    "forecasts": open("cv.csv").read(), "train": open("train.csv").read(), "period": 7}).json()
```

A request that would mislead is refused with status 422 and the reason, like the `score` tool; a malformed one gets
400. The tables are written to a private temporary folder for the request and deleted afterwards; the server never
reads or writes any other file, never runs a forecaster, and takes no file paths. Requests over 200 MB are refused
(`HORIZONEVAL_MAX_BODY`), and so are tables over the row limit unless `max_rows` is raised.

The server has **no authentication** and listens on localhost by default. It is a prototype: to offer it to other
people, put it behind your own gateway (authentication, TLS, rate limits) rather than exposing it directly.
