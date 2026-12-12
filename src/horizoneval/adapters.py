"""Forecasts from other packages as forecast frames, ready for `horizoneval.evaluate`.

Each converter takes what a package's own backtest returns, unchanged, and gives the forecast frame (unique_id, ds,
cutoff, y, one column per model, quantiles as `<model>-q-<p>`; see horizoneval.frame):

    statsforecast, mlforecast, neuralforecast, TimeCopilot  cross_validation(...)          -> from_nixtla(cv)
    sktime      evaluate(forecaster, cv, y, return_data=True)                              -> from_sktime(res, "name")
    darts       model.historical_forecasts(series, ..., last_points_only=False)            -> from_darts(series, fc, "name")
    GluonTS     predictor.predict(test_data.input)                                         -> from_gluonts(test_data, fc, "name")
    Prophet     prophet.diagnostics.cross_validation(m, ...)                               -> from_prophet(cv, "name")

`combine(a, b, ...)` puts models from different packages side by side and refuses frames whose windows or truth
disagree, so a comparison is always on the same targets. `history_from_darts` / `history_from_gluonts` give the
long history that the scaled scores need. None of the packages is imported here: each converter reads the objects
it is handed, so this module needs only pandas.
"""

import numpy as np
import pandas as pd

from horizoneval.frame import KEYS, FrameError, _fmt, standardize
from horizoneval.prediction import QUANTILES


def from_nixtla(cv: pd.DataFrame) -> pd.DataFrame:
    """A Nixtla or TimeCopilot cross_validation frame, made safe to score.

    The layout is already the forecast frame; this moves unique_id out of the index (older statsforecast), turns
    categorical ids into strings, and gives quantile-only models (neuralforecast with MQLoss writes only
    `<model>-median` and intervals) a point column equal to their median."""
    return standardize(cv)[0]


def _ts(x):
    """Period or Timestamp -> Timestamp (frames compare timestamps)."""
    return x.to_timestamp() if isinstance(x, (pd.Period, pd.PeriodIndex)) else x


def _index(idx):
    return idx.to_timestamp() if isinstance(idx, pd.PeriodIndex) else idx


def _q_name(model, q):
    return f"{model}-q-{_fmt(q)}"


def from_sktime(results: pd.DataFrame, model: str, unique_id: str = "series") -> pd.DataFrame:
    """sktime `evaluate(forecaster, cv, y, return_data=True)` -> forecast frame.

    Works for a single series (y a Series or one-column DataFrame, named `unique_id`) and for panels (a
    (unique_id, time) MultiIndex). Point forecasts come from `y_pred`; with a quantile scoring (e.g. PinballLoss)
    `y_pred_quantiles` become `<model>-q-<p>` columns and their median is the point forecast. The cutoff of each
    series is the last time it saw in `y_train`, so panels with ragged histories are right."""
    need = {"y_test"} | ({"y_pred"} if "y_pred" in results else {"y_pred_quantiles"})
    if not need <= set(results.columns):
        raise FrameError("pass the result of sktime's evaluate(..., return_data=True); it has no y_test / y_pred")
    parts = []
    for _, fold in results.iterrows():
        test = _long(fold["y_test"], unique_id, "y")
        if "y_pred" in results and fold["y_pred"] is not None:
            test = test.merge(_long(fold["y_pred"], unique_id, model), on=["unique_id", "ds"], how="left")
        if "y_pred_quantiles" in results:
            qdf = fold["y_pred_quantiles"]
            for col in qdf.columns:
                q = float(col[-1]) if isinstance(col, tuple) else float(col)
                test = test.merge(_long(qdf[col], unique_id, _q_name(model, q)), on=["unique_id", "ds"], how="left")
        if "y_train" in results and fold["y_train"] is not None:
            last = _long(fold["y_train"], unique_id, "y").groupby("unique_id")["ds"].max().rename("cutoff")
            test = test.join(last, on="unique_id")
        else:
            test["cutoff"] = _ts(fold["cutoff"])
        parts.append(test)
    out = standardize(pd.concat(parts, ignore_index=True))[0]
    return out[_order(out.columns)]


def _long(obj, unique_id, name) -> pd.DataFrame:
    """sktime Series / DataFrame (plain or (unique_id, time) MultiIndex) -> unique_id, ds, <name>."""
    s = obj.iloc[:, 0] if isinstance(obj, pd.DataFrame) else obj
    if isinstance(s.index, pd.MultiIndex):
        ids = s.index.get_level_values(0).astype(str)
        ds = _index(s.index.get_level_values(-1))
    else:
        ids = np.full(len(s), unique_id)
        ds = _index(s.index)
    return pd.DataFrame({"unique_id": ids, "ds": ds, name: s.to_numpy(float)})


def _order(cols):
    return [c for c in KEYS if c in cols] + [c for c in cols if c not in KEYS]


def _darts_id(ts, k):
    sc = getattr(ts, "static_covariates", None)
    if sc is not None and len(sc.columns):
        return str(sc.iloc[0, 0])
    return str(k)


def from_darts(series, forecasts, model: str, quantiles=QUANTILES, unique_ids=None) -> pd.DataFrame:
    """darts `historical_forecasts(series, ..., last_points_only=False)` -> forecast frame.

    `series` is the TimeSeries (or list of them) the backtest ran on, used for the truth and the cutoffs;
    `forecasts` is what historical_forecasts returned (a list of TimeSeries per input series). Series ids come
    from `unique_ids`, else the first static covariate (TimeSeries.from_group_dataframe sets it), else the position.
    A probabilistic model (num_samples > 1) gives its median as the point forecast and `quantiles` as columns."""
    single = not isinstance(series, (list, tuple))
    series = [series] if single else list(series)
    forecasts = [forecasts] if single else list(forecasts)
    if len(series) != len(forecasts):
        raise FrameError(f"{len(series)} series but {len(forecasts)} lists of forecasts")
    parts = []
    for k, (ts, fcs) in enumerate(zip(series, forecasts)):
        uid = str(unique_ids[k]) if unique_ids is not None else _darts_id(ts, k)
        truth = pd.Series(ts.values(copy=False)[:, 0], index=_index(ts.time_index))
        for fc in [fcs] if not isinstance(fcs, (list, tuple)) else fcs:
            idx = _index(fc.time_index)
            before = truth.index[truth.index < idx[0]]
            if not len(before):
                raise FrameError(f"series {uid!r}: a forecast starts at {idx[0]}, before any history")
            vals = fc.all_values(copy=False)[:, 0, :]  # (h, samples)
            part = {"unique_id": uid, "ds": idx, "cutoff": before[-1], "y": truth.reindex(idx).to_numpy()}
            if vals.shape[1] > 1:
                part[model] = np.median(vals, axis=1)
                for q in quantiles:
                    part[_q_name(model, q)] = np.quantile(vals, q, axis=1)
            else:
                part[model] = vals[:, 0]
            parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def history_from_darts(series, unique_ids=None) -> pd.DataFrame:
    """The long history (unique_id, ds, y) of darts TimeSeries, for the scaled scores."""
    series = [series] if not isinstance(series, (list, tuple)) else list(series)
    return pd.concat([pd.DataFrame({"unique_id": str(unique_ids[k]) if unique_ids is not None else _darts_id(ts, k),
                                    "ds": _index(ts.time_index), "y": ts.values(copy=False)[:, 0]})
                      for k, ts in enumerate(series)], ignore_index=True)


def from_gluonts(test_data, forecasts, model: str, quantiles=QUANTILES) -> pd.DataFrame:
    """GluonTS forecasts on rolling windows -> forecast frame.

    `test_data` is what `split(...)[1].generate_instances(prediction_length, windows, distance)` returns (its
    `.input` gives the cutoffs and `.label` the truth); `forecasts` is `predictor.predict(test_data.input)`, in the
    same order. Sample, quantile and distribution forecasts all give their median as the point forecast and
    `quantiles` as columns; ids come from `item_id`."""
    parts = []
    for inp, lab, fc in zip(test_data.input, test_data.label, forecasts, strict=True):
        start = pd.Period(inp["start"]) if not isinstance(inp["start"], pd.Period) else inp["start"]
        cutoff = (start + (len(inp["target"]) - 1)).to_timestamp()
        idx = pd.period_range(fc.start_date, periods=fc.prediction_length, freq=fc.start_date.freq).to_timestamp()
        lab_start = lab["start"] if isinstance(lab["start"], pd.Period) else pd.Period(lab["start"])
        truth = pd.Series(np.asarray(lab["target"], float),
                          index=pd.period_range(lab_start, periods=len(lab["target"])).to_timestamp())
        uid = fc.item_id if fc.item_id is not None else inp.get("item_id")
        part = {"unique_id": str(uid), "ds": idx, "cutoff": cutoff, "y": truth.reindex(idx).to_numpy(),
                model: np.asarray(fc.quantile(0.5), float)}
        for q in quantiles:
            part[_q_name(model, q)] = np.asarray(fc.quantile(q), float)
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def history_from_gluonts(dataset) -> pd.DataFrame:
    """The long history (unique_id, ds, y) of a GluonTS dataset (an iterable of entries with start, target)."""
    parts = []
    for k, e in enumerate(dataset):
        start = e["start"] if isinstance(e["start"], pd.Period) else pd.Period(e["start"])
        y = np.asarray(e["target"], float)
        parts.append(pd.DataFrame({"unique_id": str(e.get("item_id", k)),
                                   "ds": pd.period_range(start, periods=len(y)).to_timestamp(), "y": y}))
    return pd.concat(parts, ignore_index=True)


def from_prophet(cv, model: str = "Prophet", interval_width: float = 0.8) -> pd.DataFrame:
    """Prophet `cross_validation(m, horizon=..., period=..., initial=...)` -> forecast frame.

    `cv` is one result frame (one series) or {unique_id: frame} for several. `yhat` is the point forecast and
    `yhat_lower` / `yhat_upper` become the central interval at `interval_width` (Prophet's default 0.8; pass the
    value your model used)."""
    items = cv.items() if isinstance(cv, dict) else [(cv["unique_id"].iloc[0] if "unique_id" in cv else "series", cv)]
    level = _fmt(interval_width)
    parts = []
    for uid, d in items:
        part = pd.DataFrame({"unique_id": str(uid), "ds": d["ds"].to_numpy(), "cutoff": d["cutoff"].to_numpy(),
                             "y": d["y"].to_numpy(float), model: d["yhat"].to_numpy(float)})
        if {"yhat_lower", "yhat_upper"} <= set(d.columns):
            part[f"{model}-lo-{level}"] = d["yhat_lower"].to_numpy(float)
            part[f"{model}-hi-{level}"] = d["yhat_upper"].to_numpy(float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def combine(*frames: pd.DataFrame, how: str = "inner") -> pd.DataFrame:
    """Models from several frames side by side, on the same (unique_id, cutoff, ds) targets.

    Refuses a model name that appears twice and truth that differs between frames (the backtests then did not see
    the same data). `how="inner"` keeps only the targets every frame forecast and says how many it dropped through
    the frame's `attrs["dropped"]`; `how="exact"` refuses any difference in targets."""
    if not frames:
        raise FrameError("combine needs at least one frame")
    key = ["unique_id", "cutoff", "ds"]
    frames = [standardize(f)[0] for f in frames]
    out = frames[0]
    dropped = 0
    for f in frames[1:]:
        clash = (set(out.columns) & set(f.columns)) - set(KEYS)
        if clash:
            raise FrameError(f"model columns {sorted(clash)} appear in more than one frame; rename them first")
        a, b = out.set_index(key), f.set_index(key)
        common = a.index.intersection(b.index)
        if how == "exact" and (len(common) != len(a) or len(common) != len(b)):
            raise FrameError(f"the frames forecast different targets: {len(a)} and {len(b)} rows, {len(common)} shared")
        ya, yb = a.loc[common, "y"].to_numpy(float), b.loc[common, "y"].to_numpy(float)
        both = np.isfinite(ya) & np.isfinite(yb)
        if not np.allclose(ya[both], yb[both], rtol=1e-6, atol=1e-9):
            bad = int((~np.isclose(ya[both], yb[both], rtol=1e-6, atol=1e-9)).sum())
            raise FrameError(f"the frames disagree on the truth y at {bad} shared targets; they were not run on the "
                             "same data")
        if not len(common):
            raise FrameError("the frames share no (unique_id, cutoff, ds) target; check the horizons and cutoffs")
        dropped += len(a) + len(b) - 2 * len(common)
        out = a.loc[common].join(b.loc[common].drop(columns="y")).reset_index()
    out = out[_order(out.columns)].sort_values(key, kind="stable", ignore_index=True)
    out.attrs["dropped"] = dropped
    return out


# --- horizoneval forecasters inside other packages ---------------------------------------------------------------


def forecast_long(name: str, df: pd.DataFrame, h: int, freq: str | None = None, period: int | None = None,
                  level: list | None = None, quantiles: list | None = None) -> pd.DataFrame:
    """Run a registered horizoneval forecaster on a long frame (unique_id, ds, y), Nixtla style.

    Returns unique_id, ds and a column `name`, plus `name-q-<p>` for `quantiles` or `name-lo-<l>` / `name-hi-<l>`
    for `level` when the forecaster gives quantiles (a point-only forecaster gives only `name`; levels between the ones it gives are interpolated). Series of
    different lengths are forecast in groups of equal length, since a forecaster sees an (N, n) array."""
    from horizoneval.prediction import as_prediction
    from horizoneval.registry import load

    f = load(name)
    d = df.reset_index() if "unique_id" not in df.columns else df
    d = d.sort_values(["unique_id", "ds"], kind="stable")
    want = sorted(set(quantiles or []) | {q for lv in (level or []) for q in _level_q(lv)})
    lengths = d.groupby("unique_id", sort=False, observed=True).size()
    parts = []
    for n, ids in lengths.groupby(lengths):
        sub = d[d["unique_id"].isin(set(ids.index))]
        uids = sub["unique_id"].drop_duplicates().to_numpy()
        Y = sub["y"].to_numpy(float).reshape(len(uids), n)
        pred = as_prediction(f(Y, h, period))
        last = sub.groupby("unique_id", sort=False, observed=True)["ds"].last().loc[uids]
        ds = _future(sub, last, h, freq)
        part = {"unique_id": np.repeat(uids, h), "ds": ds, name: pred.point.ravel()}
        if want and pred.quantiles is not None:
            lv = np.array(pred.levels)
            if want[0] < lv[0] - 1e-9 or want[-1] > lv[-1] + 1e-9:
                raise FrameError(f"forecaster {name!r} gives quantiles {pred.levels}; {want} is outside them")
            Q = pred.quantiles.reshape(-1, len(lv))
            for q in want:
                j = np.searchsorted(lv, q)
                if j < len(lv) and abs(lv[j] - q) < 1e-9:
                    col = Q[:, j]
                else:
                    w = (q - lv[j - 1]) / (lv[j] - lv[j - 1])
                    col = (1 - w) * Q[:, j - 1] + w * Q[:, j]
                part[f"__q{q}"] = col
        parts.append(pd.DataFrame(part))
    out = pd.concat(parts, ignore_index=True)
    out["unique_id"] = out["unique_id"].astype(d["unique_id"].dtype)  # same ids as the input, for the caller's joins
    if want and "__q" + str(want[0]) not in out:  # a point-only forecaster: only the point column
        return out
    for q in quantiles or []:
        out[_q_name(name, q)] = out[f"__q{q}"]
    for lv in level or []:
        lo, hi = _level_q(lv)
        out[f"{name}-lo-{_fmt(lv / 100)}"] = out[f"__q{lo}"]
        out[f"{name}-hi-{_fmt(lv / 100)}"] = out[f"__q{hi}"]
    return out.drop(columns=[c for c in out.columns if c.startswith("__q")])


def _level_q(level):
    a = (1 - level / 100) / 2
    return round(a, 10), round(1 - a, 10)


def _future(sub, last, h, freq):
    steps = np.arange(1, h + 1)
    if not pd.api.types.is_datetime64_any_dtype(sub["ds"]):
        return (last.to_numpy()[:, None] + steps).ravel()
    if freq is None:
        first = sub.groupby("unique_id", sort=False, observed=True)["ds"].apply(lambda s: pd.infer_freq(s.iloc[-min(len(s), 50):]))
        freq = first.dropna().iloc[0] if first.notna().any() else None
        if freq is None:
            raise FrameError("cannot infer the frequency of ds; pass freq (e.g. 'D', 'h', 'MS')")
    off = pd.tseries.frequencies.to_offset(freq)
    return np.concatenate([pd.date_range(t, periods=h + 1, freq=off)[1:].to_numpy() for t in last])


def timecopilot_model(name: str, alias: str | None = None, period: int | None = None):
    """A registered horizoneval forecaster as a TimeCopilot model (install timecopilot, the `tsfm` extra):

        TimeCopilotForecaster(models=[timecopilot_model("damped_drift", period=7), AutoETS()])

    Its forecast and cross_validation follow TimeCopilot's (quantiles as `<alias>-q-<p>`), so a model you invent
    sits next to foundation models in the same backtest."""
    from timecopilot.models.utils.forecaster import Forecaster

    class HorizonevalModel(Forecaster):
        def __init__(self):
            self.alias = alias or name

        def forecast(self, df, h, freq=None, level=None, quantiles=None):
            out = forecast_long(name, df, h, freq=freq, period=period, level=level, quantiles=quantiles)
            return out.rename(columns=lambda c: c.replace(name, self.alias, 1) if c.startswith(name) else c)

    return HorizonevalModel()
