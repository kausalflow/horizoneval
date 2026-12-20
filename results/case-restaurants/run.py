"""Case study: which forecast of daily restaurant visitors should a restaurant group use?

Data: GIFT-Eval `restaurant` (Recruit Restaurant Visitor Forecasting, Japan, daily visitors per restaurant,
2016-2017). Download it first:
    uv run --with "huggingface_hub[cli]" hf download Salesforce/GiftEval --repo-type=dataset \
        --local-dir data/gift-eval --include "restaurant/*"
Then:
    uv sync --extra nixtla --extra tsfm
    uv run --with datasets python results/case-restaurants/run.py          # every package's backtest (slow)
    uv run --with datasets python results/case-restaurants/run.py --score  # combine and score

Every package runs its own backtest (cross_validation) over the same 6 two-week windows; horizoneval combines the
frames and scores them. Writes the run folder next to this script.
"""

import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from horizoneval import adapters, evaluate
from horizoneval.prediction import QUANTILES

H, WINDOWS, PERIOD = 14, 6, 7  # two weeks ahead, six non-overlapping backtest windows, weekly pattern
DAYS = 296                     # the common span of most restaurants: 2016-07-01 .. 2017-04-22
LAST = pd.Timestamp("2017-04-22")  # the last day of the data for 758 of the 807 restaurants
MAX_CLOSED = 0.2               # keep restaurants with at most 20% days without visitors in that span
LEVELS = [80, 90]
OUT = Path(__file__).parent
timings = {}


def load(root):
    from datasets import load_from_disk

    ds = load_from_disk(str(Path(root) / "restaurant"))
    rows = []
    for item, start, target in zip(ds["item_id"], ds["start"], ds["target"], strict=True):
        y = np.asarray(target, dtype=float)
        if len(y) < DAYS:
            continue
        dates = pd.date_range(pd.Timestamp(np.asarray(start).ravel()[0]), periods=len(y), freq="D")[-DAYS:]
        y = y[-DAYS:]
        if dates[-1] != LAST or np.isnan(y).mean() > MAX_CLOSED:
            continue
        # a day without a record is a day without visitors (closed): count it as 0
        rows.append(pd.DataFrame({"unique_id": item, "ds": dates, "y": np.nan_to_num(y, nan=0.0)}))
    df = pd.concat(rows, ignore_index=True)
    return df


def timed(name, f):
    t = time.time()
    out = f()
    timings[name] = round(time.time() - t, 1)
    print(f"{name}: {timings[name]}s", flush=True)
    return out


def statsforecast_cv(df, arima=False):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, Naive, SeasonalNaive

    models = ([AutoARIMA(season_length=PERIOD)] if arima else  # the slowest by far: run on its own
              [SeasonalNaive(season_length=PERIOD), Naive(), AutoETS(season_length=PERIOD),
               AutoTheta(season_length=PERIOD)])
    sf = StatsForecast(models=models, freq="D", n_jobs=-1)
    return sf.cross_validation(df=df, h=H, n_windows=WINDOWS, step_size=H, level=LEVELS)


def mlforecast_cv(df):
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean

    mlf = MLForecast(models={"LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, verbosity=-1)},
                     freq="D", lags=[7, 14, 21, 28],
                     lag_transforms={7: [RollingMean(window_size=7), RollingMean(window_size=28)]},
                     date_features=["dayofweek"])
    return mlf.cross_validation(df=df, h=H, n_windows=WINDOWS, step_size=H)


def neuralforecast_cv(df):
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import NHITS

    nf = NeuralForecast(models=[NHITS(h=H, input_size=8 * PERIOD, max_steps=500, scaler_type="robust",
                                      loss=MQLoss(level=LEVELS), random_seed=0, enable_progress_bar=False,
                                      logger=False, enable_model_summary=False)], freq="D")
    return nf.cross_validation(df=df, n_windows=WINDOWS, step_size=H)


def timecopilot_cv(df, which):
    from timecopilot import TimeCopilotForecaster
    from timecopilot.models.foundation.chronos import Chronos
    from timecopilot.models.foundation.moirai import Moirai
    from timecopilot.models.foundation.tirex import TiRex

    model, quantiles = {
        "chronos": (lambda: Chronos(repo_id="amazon/chronos-bolt-small", alias="ChronosBolt"), QUANTILES),
        "moirai": (lambda: Moirai(repo_id="Salesforce/moirai-2.0-R-small", alias="Moirai2"), QUANTILES),
        # TiRex refuses any quantiles but its own nine (0.1, ..., 0.9)
        "tirex": (lambda: TiRex(alias="TiRex"), [q / 10 for q in range(1, 10)]),
        # a horizoneval forecaster running inside TimeCopilot's backtest
        "damped_drift": (lambda: adapters.timecopilot_model("damped_drift", alias="DampedDrift", period=PERIOD),
                         QUANTILES),
    }[which]
    tcf = TimeCopilotForecaster(models=[model()])
    return tcf.cross_validation(df=df, h=H, freq="D", n_windows=WINDOWS, step_size=H, quantiles=list(quantiles))


PACKAGES = {"statsforecast": statsforecast_cv, "statsforecast_arima": lambda df: statsforecast_cv(df, arima=True),
            "mlforecast": mlforecast_cv, "neuralforecast": neuralforecast_cv,
            **{f"timecopilot_{m}": lambda df, m=m: timecopilot_cv(df, m)
               for m in ("chronos", "moirai", "tirex", "damped_drift")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/gift-eval")
    p.add_argument("--cache", default="data/case-restaurants", help="each package's backtest is kept here")
    p.add_argument("--only", nargs="*", default=list(PACKAGES), help="run only these packages' backtests now")
    p.add_argument("--score", action="store_true", help="combine the cached backtests and score them")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    df = load(a.root)
    print(f"{df['unique_id'].nunique()} restaurants, {df['ds'].min().date()} .. {df['ds'].max().date()}", flush=True)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name in a.only if not a.score else []:
        if not (cache / f"{name}.parquet").exists():
            cv = adapters.from_nixtla(timed(name, lambda name=name: PACKAGES[name](df)))
            cv.to_parquet(cache / f"{name}.parquet")
            (cache / f"{name}.seconds").write_text(str(timings[name]))
    if not a.score:
        return
    for name in PACKAGES:
        timings[name] = float((cache / f"{name}.seconds").read_text())
    frame = adapters.combine(*[pd.read_parquet(cache / f"{name}.parquet") for name in PACKAGES])
    models = [c for c in frame.columns if c not in ("unique_id", "ds", "cutoff", "y")]
    frame[models] = frame[models].round(2)  # a hundredth of a visitor: keeps the committed frame small
    ev = evaluate(frame, train=df, period=PERIOD, dataset="restaurant", reference="SeasonalNaive", ladder=True,
                  config={"case_study": "restaurants", "seconds": timings, "max_closed_share": MAX_CLOSED,
                          "days": DAYS, "closed_days": "counted as 0 visitors"})
    ev.write(OUT, scores=False)  # per-series scores (7 MB) are re-made from forecasts.parquet by evaluate
    print(ev.leaderboard.to_string())


if __name__ == "__main__":
    main()
