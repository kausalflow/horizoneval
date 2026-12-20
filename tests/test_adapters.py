"""Forecasts from other packages: each converter on the package's real output, and the same model run in several
packages scoring the same once converted. Package tests skip when the package is not installed
(`uv sync --extra integrations` installs them all)."""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from horizoneval import FrameError, adapters, evaluate
from horizoneval.frame import standardize

H, WINDOWS, N, LENGTH, PERIOD = 7, 2, 3, 60, 7
CUT0 = LENGTH - H * WINDOWS  # index of the first target of the first window


@pytest.fixture(autouse=True)
def _quiet():
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def series_df(n=N, length=LENGTH, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2024-01-01", periods=length, freq="D")
    t = np.arange(length)
    return pd.concat([pd.DataFrame({"unique_id": f"s{i}", "ds": ds,
                                    "y": 10 + (i + 1) * np.sin(2 * np.pi * t / PERIOD) + rng.normal(0, 0.3, length)})
                      for i in range(n)], ignore_index=True)


def seasonal_naive_frame(df, name="snaive") -> pd.DataFrame:
    """The reference: seasonal naive on the same windows, written by hand."""
    rows = []
    for uid, g in df.groupby("unique_id"):
        y, ds = g["y"].to_numpy(), g["ds"].to_numpy()
        for c in range(CUT0, LENGTH, H):
            rows.append(pd.DataFrame({"unique_id": uid, "ds": ds[c:c + H], "cutoff": ds[c - 1], "y": y[c:c + H],
                                      name: y[c - PERIOD:c][np.arange(H) % PERIOD]}))
    return pd.concat(rows, ignore_index=True)


def same_values(frame, col, ref):
    key = ["unique_id", "cutoff", "ds"]
    a = frame.sort_values(key, ignore_index=True)
    b = ref.sort_values(key, ignore_index=True)
    assert len(a) == len(b)
    assert (a["unique_id"] == b["unique_id"]).all() and (a["ds"] == b["ds"]).all()
    assert (a["cutoff"] == b["cutoff"]).all()
    np.testing.assert_allclose(a["y"], b["y"])
    np.testing.assert_allclose(a[col], b["snaive"], rtol=1e-5, atol=1e-6)


# --- no package needed ------------------------------------------------------------------------------------------


def test_standardize_ids_index_and_median_only_models():
    df = seasonal_naive_frame(series_df()).rename(columns={"snaive": "M-median"})
    df["M-lo-80"] = df["M-median"] - 1
    df["M-hi-80"] = df["M-median"] + 1
    df["unique_id"] = df["unique_id"].astype("category")
    out, derived = standardize(df.set_index("unique_id"))
    assert derived == ["M"] and pd.api.types.is_string_dtype(out["unique_id"])
    np.testing.assert_array_equal(out["M"], out["M-median"])
    ev = evaluate(df, train=series_df(), period=PERIOD, reference=None, decide=False)
    assert ev.config["point_from_median"] == ["M"] and ev.leaderboard["model"].tolist() == ["M"]
    plain = seasonal_naive_frame(series_df())
    assert standardize(plain)[0] is plain  # an already standard frame is left alone


def test_combine_lines_up_models_and_refuses_mismatches():
    df = series_df()
    a = seasonal_naive_frame(df, "A")
    b = seasonal_naive_frame(df, "B")
    both = adapters.combine(a, b)
    assert list(both.columns) == ["unique_id", "ds", "cutoff", "y", "A", "B"] and len(both) == len(a)
    with pytest.raises(FrameError, match="more than one frame"):
        adapters.combine(a, a)
    bad = b.assign(y=b["y"] + 1)
    with pytest.raises(FrameError, match="truth"):
        adapters.combine(a, bad)
    short = b[b["cutoff"] == b["cutoff"].max()]
    assert adapters.combine(a, short).attrs["dropped"] == len(a) - len(short)
    with pytest.raises(FrameError, match="different targets"):
        adapters.combine(a, short, how="exact")


def test_forecast_long_matches_the_benchmark_forecaster():
    df = series_df()
    train = df[df["ds"] < df["ds"].unique()[CUT0]]
    out = adapters.forecast_long("seasonal_naive", train, H, period=PERIOD, level=[80], quantiles=[0.1, 0.5, 0.9])
    ref = seasonal_naive_frame(df)
    ref = ref[ref["cutoff"] == ref["cutoff"].min()].reset_index(drop=True)
    np.testing.assert_allclose(out["seasonal_naive"], ref["snaive"])
    assert (out["ds"].to_numpy() == ref["ds"].to_numpy()).all()
    np.testing.assert_allclose(out["seasonal_naive-lo-80"], out["seasonal_naive-q-10"])
    point = adapters.forecast_long("drift", train, H, quantiles=[0.1])  # point-only forecaster: point column only
    assert list(point.columns) == ["unique_id", "ds", "drift"]


def test_forecast_long_handles_ragged_lengths_and_integer_time():
    df = pd.concat([series_df(1, 40).assign(unique_id="short"), series_df(1, 60)], ignore_index=True)
    out = adapters.forecast_long("naive", df, 3)
    assert out.groupby("unique_id").size().tolist() == [3, 3]
    last = df.groupby("unique_id")["y"].last()
    first = out.groupby("unique_id")["naive"].first()
    np.testing.assert_allclose(first, last.loc[first.index])
    ints = df.assign(ds=df.groupby("unique_id").cumcount())
    out = adapters.forecast_long("naive", ints, 2)
    assert out.loc[out["unique_id"] == "short", "ds"].tolist() == [40, 41]


def test_from_prophet_shapes_without_prophet():
    df = seasonal_naive_frame(series_df())
    one = df[df["unique_id"] == "s0"]
    cv = pd.DataFrame({"ds": one["ds"], "yhat": one["snaive"], "yhat_lower": one["snaive"] - 1,
                       "yhat_upper": one["snaive"] + 1, "y": one["y"], "cutoff": one["cutoff"]})
    out = adapters.from_prophet({"s0": cv, "s1": cv.assign(y=cv["y"])}, interval_width=0.9)
    assert {"Prophet", "Prophet-lo-90", "Prophet-hi-90"} <= set(out.columns) and out["unique_id"].nunique() == 2


# --- the packages themselves ------------------------------------------------------------------------------------


def test_statsforecast_and_mlforecast():
    pytest.importorskip("statsforecast")
    pytest.importorskip("mlforecast")
    from mlforecast import MLForecast
    from sklearn.linear_model import LinearRegression
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, SeasonalNaive

    df = series_df()
    df["unique_id"] = df["unique_id"].astype("category")  # as utilsforecast's generate_series writes it
    sf = StatsForecast(models=[SeasonalNaive(PERIOD), AutoETS(season_length=PERIOD)], freq="D")
    cv = adapters.from_nixtla(sf.cross_validation(df=df, h=H, n_windows=WINDOWS, step_size=H, level=[80]))
    same_values(cv, "SeasonalNaive", seasonal_naive_frame(series_df()))
    ml = MLForecast(models={"lr": LinearRegression()}, freq="D", lags=[1, PERIOD])
    cvm = adapters.from_nixtla(ml.cross_validation(df, h=H, n_windows=WINDOWS, step_size=H))
    ev = evaluate(adapters.combine(cv, cvm, how="exact"), train=df, period=PERIOD, reference="SeasonalNaive")
    assert set(ev.leaderboard["model"]) == {"SeasonalNaive", "AutoETS", "lr", "combination"}
    assert ev.summary["crps_scaled"].notna().sum() == 2  # the two models with intervals


def test_neuralforecast_quantile_only_model():
    pytest.importorskip("neuralforecast")
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import MLP

    df = series_df()
    model = MLP(h=H, input_size=2 * PERIOD, max_steps=3, loss=MQLoss(level=[80]), enable_progress_bar=False,
                logger=False, enable_model_summary=False, random_seed=0)
    cv = NeuralForecast(models=[model], freq="D").cross_validation(df, n_windows=WINDOWS, step_size=H)
    assert "MLP" not in cv.columns  # only MLP-median and intervals: why from_nixtla is needed
    ev = evaluate(cv, train=df, period=PERIOD, reference=None)
    assert ev.config["point_from_median"] == ["MLP"] and ev.summary["coverage80"].notna().all()


def test_sktime_single_and_panel():
    pytest.importorskip("sktime")
    from sktime.forecasting.model_evaluation import evaluate as sk_evaluate
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.performance_metrics.forecasting.probabilistic import PinballLoss
    from sktime.split import ExpandingWindowSplitter

    df = series_df()
    splitter = ExpandingWindowSplitter(fh=list(range(1, H + 1)), initial_window=CUT0, step_length=H)
    panel = df.set_index(["unique_id", "ds"])[["y"]]
    res = sk_evaluate(NaiveForecaster(strategy="last", sp=PERIOD), splitter, panel, return_data=True)
    fr = adapters.from_sktime(res, "sk_snaive")
    same_values(fr, "sk_snaive", seasonal_naive_frame(df))
    one = df[df["unique_id"] == "s0"].set_index("ds")["y"].asfreq("D")
    res1 = sk_evaluate(NaiveForecaster(strategy="last", sp=PERIOD), splitter, one, return_data=True)
    assert adapters.from_sktime(res1, "m", unique_id="s0")["unique_id"].unique().tolist() == ["s0"]
    resq = sk_evaluate(NaiveForecaster(sp=PERIOD), splitter, panel, return_data=True,
                       scoring=PinballLoss(alpha=[0.1, 0.5, 0.9]))
    frq = adapters.from_sktime(resq, "skq")
    assert {"skq", "skq-q-10", "skq-q-50", "skq-q-90"} <= set(frq.columns)
    assert evaluate(frq, train=df, period=PERIOD, reference=None).summary["coverage80"].notna().all()


def test_darts_point_and_probabilistic():
    pytest.importorskip("darts")
    from darts import TimeSeries
    from darts.models import ExponentialSmoothing, NaiveSeasonal

    df = series_df()
    ts = TimeSeries.from_group_dataframe(df, group_cols="unique_id", time_col="ds", value_cols="y")
    fc = NaiveSeasonal(K=PERIOD).historical_forecasts(ts, start=CUT0, forecast_horizon=H, stride=H, retrain=True,
                                                      last_points_only=False)
    fr = adapters.from_darts(ts, fc, "darts_snaive")
    same_values(fr, "darts_snaive", seasonal_naive_frame(df))
    pd.testing.assert_frame_equal(adapters.history_from_darts(ts), df)
    fcp = ExponentialSmoothing(seasonal_periods=PERIOD).historical_forecasts(
        ts[0], start=CUT0, forecast_horizon=H, stride=H, retrain=True, last_points_only=False, num_samples=200)
    frp = adapters.from_darts(ts[0], fcp, "ets")
    assert "ets-q-10" in frp and len(frp) == H * WINDOWS


def test_gluonts_sample_forecasts():
    pytest.importorskip("gluonts")
    from gluonts.dataset.pandas import PandasDataset
    from gluonts.dataset.split import split
    from gluonts.model.seasonal_naive import SeasonalNaivePredictor

    df = series_df()
    data = PandasDataset.from_long_dataframe(df, item_id="unique_id", timestamp="ds", target="y", freq="D")
    _, template = split(data, offset=-H * WINDOWS)
    test = template.generate_instances(prediction_length=H, windows=WINDOWS, distance=H)
    fc = SeasonalNaivePredictor(prediction_length=H, season_length=PERIOD).predict(test.input)
    fr = adapters.from_gluonts(test, fc, "gl_snaive")
    same_values(fr, "gl_snaive", seasonal_naive_frame(df))
    pd.testing.assert_frame_equal(adapters.history_from_gluonts(data), df)


def test_prophet():
    pytest.importorskip("prophet")
    from prophet import Prophet
    from prophet.diagnostics import cross_validation

    df = series_df(1)
    m = Prophet(interval_width=0.8, daily_seasonality=False, yearly_seasonality=False).fit(df[["ds", "y"]])
    cv = cross_validation(m, horizon=f"{H} days", period=f"{H} days", initial=f"{CUT0 - 1} days", disable_tqdm=True)
    fr = adapters.from_prophet({"s0": cv})
    both = adapters.combine(fr, seasonal_naive_frame(df), how="exact")
    ev = evaluate(both, train=df, period=PERIOD, reference="snaive")
    assert set(ev.leaderboard["model"]) == {"Prophet", "snaive", "combination"}


def test_timecopilot_runs_a_horizoneval_forecaster():
    pytest.importorskip("timecopilot")
    from timecopilot import TimeCopilotForecaster
    from timecopilot.models.stats import SeasonalNaive

    df = series_df()
    tcf = TimeCopilotForecaster(models=[adapters.timecopilot_model("seasonal_naive", alias="he_snaive",
                                                                   period=PERIOD), SeasonalNaive(PERIOD)])
    cv = tcf.cross_validation(df=df, h=H, freq="D", n_windows=WINDOWS, step_size=H, quantiles=[0.1, 0.5, 0.9])
    assert {"he_snaive-q-10", "he_snaive-q-90"} <= set(cv.columns)
    fr = adapters.from_nixtla(cv)
    same_values(fr, "he_snaive", seasonal_naive_frame(df))
    same_values(fr, "SeasonalNaive", seasonal_naive_frame(df))
