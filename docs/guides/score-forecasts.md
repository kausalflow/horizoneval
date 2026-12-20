# Score forecasts from any forecasting package

You do not need horizoneval's forecasters to use its evaluation. Make your forecasts with the package you already
use, let that package run its own backtest, and hand the result to horizoneval. It turns what the package returned
into one table and scores it, so you can compare models from different packages on exactly the same days, series and
truth.

A *backtest* replays the past: the model is given the history up to some date (the *cutoff*), forecasts the next few
steps, and is then compared with what really happened. Every package below has its own way to do this. horizoneval
only reads the result.

| You use | Its backtest | Give horizoneval |
|---|---|---|
| statsforecast, mlforecast, neuralforecast | `cross_validation(...)` | `adapters.from_nixtla(cv)` (or the frame as it is) |
| TimeCopilot | `TimeCopilotForecaster(...).cross_validation(...)` | `adapters.from_nixtla(cv)` (or the frame as it is) |
| sktime | `evaluate(forecaster, cv, y, return_data=True)` | `adapters.from_sktime(results, "MyModel")` |
| darts | `model.historical_forecasts(series, ..., last_points_only=False)` | `adapters.from_darts(series, forecasts, "MyModel")` |
| GluonTS | `predictor.predict(test_data.input)` | `adapters.from_gluonts(test_data, forecasts, "MyModel")` |
| Prophet | `prophet.diagnostics.cross_validation(m, ...)` | `adapters.from_prophet(cv, "Prophet")` |
| anything else | your own loop | a table with the [forecast frame](../reference/frame.md) columns |

Each converter reads the objects it is handed, so horizoneval itself does not need the package installed. They are
tested on each package's real output: the same seasonal naive forecast run in statsforecast, sktime, darts,
GluonTS, TimeCopilot and horizoneval gives the same table, number for number.

Every example ends the same way:

```python
from horizoneval import evaluate

ev = evaluate(frame, train=train_df, period=7, reference="SeasonalNaive")
ev.leaderboard          # which model did best, on average
ev.decision             # which model to choose, and how sure that is
ev.write("results/my-run")   # CSVs, the forecasts and a report.html to open in a browser
```

`train_df` is the history in long format (`unique_id`, `ds`, `y`). See [what the arguments do](#what-the-arguments-do).

## statsforecast, mlforecast and neuralforecast

Nixtla's packages already return the forecast frame, so their output can be scored directly:

```python
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive
from horizoneval import adapters, evaluate

sf = StatsForecast(models=[AutoETS(season_length=7), SeasonalNaive(season_length=7)], freq="D")
cv = sf.cross_validation(df=train_df, h=7, n_windows=5, step_size=7, level=[80, 90])
ev = evaluate(cv, train=train_df, period=7, reference="SeasonalNaive")
```

`level=[80, 90]` adds the intervals `AutoETS-lo-80`, `AutoETS-hi-80` and so on; horizoneval reads them as quantiles
and scores CRPS and coverage. Without `level` only the point scores are computed.

!!! tip "Set `step_size`"
    statsforecast moves the cutoff by one step between windows unless you pass `step_size`. With `step_size=h`
    the windows do not overlap, which is what most comparisons want and what the other packages do by default.

neuralforecast models trained with a quantile loss (`MQLoss`) write only a median and intervals, no plain forecast
column. horizoneval then scores the median as the point forecast and records this under `point_from_median` in
`config.json`. `adapters.from_nixtla(cv)` does the same tidying explicitly and also moves `unique_id` out of the
index and turns categorical ids into text.

## TimeCopilot

```python
from timecopilot import TimeCopilotForecaster

tcf = TimeCopilotForecaster(models=[...])
cv = tcf.cross_validation(df=train_df, h=7, freq="D", n_windows=5, quantiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
ev = evaluate(cv, train=train_df, period=7, reference="SeasonalNaive")
```

TimeCopilot's `-q-<p>` quantile columns are read directly.

### Put your own forecaster into TimeCopilot

Any forecaster registered in horizoneval (the baselines, or one you [added](add-forecaster.md)) can run inside a
TimeCopilot backtest, next to the foundation models:

```python
from timecopilot.models.stats import AutoETS
from horizoneval import adapters

tcf = TimeCopilotForecaster(models=[adapters.timecopilot_model("damped_drift", period=7), AutoETS(season_length=7)])
cv = tcf.cross_validation(df=train_df, h=7, freq="D", n_windows=5)
```

Outside TimeCopilot, `adapters.forecast_long("damped_drift", train_df, h=7, period=7)` returns forecasts in Nixtla's
long layout for any pipeline.

## sktime

```python
from sktime.forecasting.model_evaluation import evaluate as sk_evaluate
from sktime.forecasting.theta import ThetaForecaster
from sktime.split import ExpandingWindowSplitter

splitter = ExpandingWindowSplitter(fh=list(range(1, 8)), initial_window=200, step_length=7)
y = train_df.set_index(["unique_id", "ds"])[["y"]]           # a panel; a single pd.Series works too
results = sk_evaluate(ThetaForecaster(sp=7), splitter, y, return_data=True)
frame = adapters.from_sktime(results, "Theta")
```

`return_data=True` is what keeps the forecasts. With a quantile score such as `scoring=PinballLoss(alpha=[0.1, 0.5,
0.9])`, sktime returns quantiles instead, and they become `Theta-q-10` and so on, with the median as the point
forecast.

## darts

```python
from darts import TimeSeries
from darts.models import ExponentialSmoothing

series = TimeSeries.from_group_dataframe(train_df, group_cols="unique_id", time_col="ds", value_cols="y")
forecasts = ExponentialSmoothing(seasonal_periods=7).historical_forecasts(
    series, start=200, forecast_horizon=7, stride=7, last_points_only=False, num_samples=200)
frame = adapters.from_darts(series, forecasts, "ETS")
train = adapters.history_from_darts(series)
```

`last_points_only=False` keeps every step of every forecast, not only the last one. With `num_samples` above 1 the
samples become quantiles and their median the point forecast.

## GluonTS

```python
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.split import split

data = PandasDataset.from_long_dataframe(train_df, item_id="unique_id", timestamp="ds", target="y", freq="D")
_, template = split(data, offset=-35)
test_data = template.generate_instances(prediction_length=7, windows=5, distance=7)
forecasts = predictor.predict(test_data.input)                 # any trained GluonTS predictor
frame = adapters.from_gluonts(test_data, forecasts, "DeepAR")
train = adapters.history_from_gluonts(data)
```

Sample, quantile and distribution forecasts are all read through their quantiles, with the median as the point
forecast.

## Prophet

Prophet fits one series at a time, so pass one result or a dictionary of them:

```python
from prophet import Prophet
from prophet.diagnostics import cross_validation

cvs = {}
for uid, g in train_df.groupby("unique_id"):
    m = Prophet(interval_width=0.8).fit(g[["ds", "y"]])
    cvs[uid] = cross_validation(m, horizon="7 days", period="7 days", initial="200 days")
frame = adapters.from_prophet(cvs, "Prophet", interval_width=0.8)
```

`yhat` is the forecast, and `yhat_lower` / `yhat_upper` become the 80% interval (pass the `interval_width` your
model used).

## Compare models from different packages

`adapters.combine` puts several frames side by side:

```python
frame = adapters.combine(statsforecast_cv, adapters.from_darts(series, forecasts, "ETS"),
                         adapters.from_prophet(cvs))
ev = evaluate(frame, train=train_df, period=7, reference="SeasonalNaive")
```

It refuses to combine frames whose truth differs (the backtests did not see the same data) or whose model names
clash. By default it keeps only the targets every frame forecast and reports how many it dropped in
`frame.attrs["dropped"]`; `how="exact"` refuses any difference. Line the backtests up (same horizon, same number of
windows, same step between them) and nothing is dropped.

## From anything else

Write a table with the columns of the [forecast frame](../reference/frame.md) (`unique_id`, `ds`, `cutoff`, `y`,
one column per model) to parquet or CSV, and score it from the command line:

```bash
horizoneval score cv.parquet --train train.parquet --period 7 --reference SeasonalNaive --out results/my-run
```

## What the arguments do

| Argument | Why it matters |
|---|---|
| `train` | The history, in the same long format (`unique_id`, `ds`, `y`). MASE and scaled CRPS divide by how much each series moves in its own history, so they need it; for each window only rows with `ds <= cutoff` are used. Without it those two scores are empty. |
| `period` | The seasonal period (24 for hourly data with a daily cycle, 7 for daily, 12 for monthly). It sets the scale of MASE. Leave it out for non-seasonal data. |
| `reference` | The model column every other model is compared with (skill and paired tests). Use the forecast your team relies on today, or a seasonal naive. |
| `series` | A table (`unique_id`, `dataset`, `period`) when one frame mixes datasets or seasonal periods. Ranks and the Friedman test are computed over datasets. |
| `dataset` | The name of the single dataset when `series` is not given. |

## Run horizoneval's scores inside Nixtla's evaluation

If your pipeline already uses `utilsforecast.evaluation.evaluate`, the same scores are available as losses:

```python
from utilsforecast.evaluation import evaluate as uf_evaluate
from horizoneval import nixtla

uf_evaluate(cv, metrics=[nixtla.mase(7), nixtla.smape(), nixtla.coverage80()], train_df=train_df)
```

They are computed by the same code as `horizoneval.evaluate`. utilsforecast's `evaluate` reads intervals only as
`-lo-`/`-hi-` columns; `horizoneval.frame.to_intervals` renames TimeCopilot's `-q-` columns to that form.

## Checks before scoring

The frame is validated first. A target at or before its cutoff (leakage), a duplicated row, or windows of different
lengths stop the run with a [`FrameError`](../reference/api.md#horizoneval.frame.FrameError) that says what to fix.
A model with missing or non-finite forecasts is dropped and listed under `failures` in `config.json`; the remaining
models are still scored.

## Install the packages

The converters need none of these packages. To run the examples above, or the tests that check each converter on
the package's real output, install them as extras: `pip install "horizoneval[nixtla]"`, `[sktime]`, `[darts]`, `[gluonts]`, `[prophet]`, or
all of them with `pip install "horizoneval[integrations]"`. TimeCopilot comes with `pip install "horizoneval[tsfm]"`.
In a clone of the repository the same extras install with `uv sync --extra <name>`; the converter tests run with
`uv sync --extra integrations && uv run pytest tests/test_adapters.py`.
