# Python API

The public entry points are importable from the package root:

```python
from horizoneval import evaluate, Evaluation, FrameError, forecaster, available, load
```

## Scoring

::: horizoneval.evaluate.evaluate

::: horizoneval.evaluate.Evaluation

## Choosing a forecast

::: horizoneval.choose

::: horizoneval.selection

::: horizoneval.verify

## Where the skill comes from

::: horizoneval.ladder

## Result contract and tools

::: horizoneval.result

::: horizoneval.tools

::: horizoneval.explain
    options:
      members: [call, call_json, definitions, TOOLS]

## Evaluation as a service

::: horizoneval.service
    options:
      members: [summary, ci, fails, handle, make_server, serve]

## Checks and settings

::: horizoneval.checks

::: horizoneval.settings

## Replication

::: horizoneval.replicate

## Forecast frame

::: horizoneval.frame
    options:
      members: [FrameError, standardize, validate, models_of, quantile_columns, read, to_intervals, windows, Windows]

## Scores

::: horizoneval.metrics

## Formal comparisons

::: horizoneval.stats

## Forecasts from other packages

::: horizoneval.adapters

## Nixtla losses

::: horizoneval.nixtla

## Forecasters

::: horizoneval.registry
    options:
      members: [forecaster, available, load, register_factory]

::: horizoneval.prediction
    options:
      members: [QUANTILES, Prediction, as_prediction]

::: horizoneval.baselines
