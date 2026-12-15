"""Pre-flight checks on raw forecasts, before anything is scored.

Most wrong forecast comparisons are wrong before the first score: a forecast that copied the truth, forecasts in
thousands against truth in units, quantiles that cross, a history that disagrees with the truth, two model columns
that are the same model. `preflight` looks for each and says what it found, in plain language:

    severity  "error": the scores of that model would mislead; "warning": look before trusting them; "info": context

`horizoneval.evaluate` runs it on every frame (Evaluation.checks, checks.json, the report), and
`horizoneval check forecasts.parquet --train train.parquet` runs it alone. It never changes the numbers.
"""

import numpy as np
import pandas as pd

from horizoneval.frame import FrameError, KEYS, models_of, quantile_columns, validate


def _row(check, severity, message, model=None, share=None):
    return {"check": check, "severity": severity, "model": model, "share": share, "message": message}


_PERIODS = {"h": [24, 168], "min": [60, 1440], "d": [7, 365], "b": [5], "w": [52], "m": [12], "q": [4]}
SEASONAL_ACF = 0.4  # median autocorrelation of the differenced history at the period that counts as seasonal


def _candidate_periods(ds: pd.Series) -> list[int]:
    if not pd.api.types.is_datetime64_any_dtype(ds):
        return [4, 7, 12, 24, 52]
    step = pd.Series(ds.sort_values().unique()).diff().dropna()
    if step.empty:
        return []
    step = step.mode().iloc[0]
    day = pd.Timedelta(days=1)
    if step < pd.Timedelta(hours=1):
        return _PERIODS["min"] if step == pd.Timedelta(minutes=1) else [int(day / step)]
    if step < day:
        return [int(day / step), int(7 * day / step)]
    if step == day:
        return _PERIODS["d"]
    if step == 7 * day:
        return _PERIODS["w"]
    if 28 * day <= step <= 31 * day:
        return _PERIODS["m"]
    if 89 * day <= step <= 92 * day:
        return _PERIODS["q"]
    return []


def seasonality(history: pd.DataFrame) -> tuple[int, float] | None:
    """The strongest seasonal period of a history (unique_id, ds, y) among the usual ones for its time step, and the
    median over series of the autocorrelation of the differenced values at that lag; None when nothing can be said."""
    best = None
    h = history.sort_values(["unique_id", "ds"])
    for p in _candidate_periods(h["ds"]):
        acfs = []
        for _, g in h.groupby("unique_id", sort=False):
            x = np.diff(g["y"].to_numpy(float))
            x = x[np.isfinite(x)]
            if len(x) < 3 * p or np.std(x) == 0:
                continue
            x = x - x.mean()
            acfs.append(float(np.dot(x[p:], x[:-p]) / np.dot(x, x)))
        if acfs:
            a = float(np.median(acfs))
            if best is None or a > best[1]:
                best = (p, a)
    return best


def _odd_text(names) -> list[str]:
    """Names that hold line breaks or control characters, or are very long: text that could carry instructions."""
    return [str(n) for n in names if len(str(n)) > 100 or any(ord(ch) < 32 or ch in "\u2028\u2029" for ch in str(n))]


def preflight(forecasts: pd.DataFrame, train: pd.DataFrame | None = None, models: list[str] | None = None,
              group: pd.Series | None = None, period: int | None = None, period_stated: bool = True) -> list[dict]:
    """`period` is the seasonal period used for scaling (one for all series); `period_stated` says whether the user
    gave it. A history that is clearly seasonal at another period is an error when the period was not stated (MASE
    would be scaled by the wrong naive forecast) and a warning when it was stated as 1."""
    out = []
    try:
        models = validate(forecasts, models, group)
    except FrameError as e:
        return [_row("structure", "error", str(e))]
    d = forecasts
    y = d["y"].to_numpy(float)
    obs = np.isfinite(y)
    if not obs.all():
        out.append(_row("missing_truth", "info", f"{(~obs).mean():.1%} of target steps have no truth; they are not "
                        "scored", share=float((~obs).mean())))
    flat_truth = np.nanstd(y) == 0
    ay = np.nanmedian(np.abs(y[obs])) if obs.any() else np.nan
    cols = {}
    for m in models:
        f = d[m].to_numpy(float)
        cols[m] = f
        bad = ~np.isfinite(f)
        if bad.any():
            n_series = d.loc[bad, "unique_id"].nunique()
            out.append(_row("missing_forecasts", "error", f"{m} has no forecast for {bad.mean():.1%} of steps "
                            f"({n_series} series); it cannot be scored as given", m, float(bad.mean())))
            continue
        same = np.isclose(f[obs], y[obs], rtol=0, atol=1e-12 * max(ay, 1))
        if not flat_truth and same.mean() >= 0.5:
            out.append(_row("copies_truth", "error", f"{m} equals the truth on {same.mean():.0%} of steps: it has "
                            "almost certainly seen the values it forecasts (look-ahead)", m, float(same.mean())))
        af = np.median(np.abs(f))
        if ay > 0 and af > 0 and not 0.1 <= af / ay <= 10:
            out.append(_row("units", "warning", f"{m}'s forecasts are typically {af / ay:.3g} times the size of the "
                            "truth: different units or a transform (log, thousands) not undone?", m, float(af / ay)))
        if np.ptp(f) == 0 and not flat_truth:
            out.append(_row("constant", "warning", f"{m} forecasts the same value everywhere", m))
        q = quantile_columns(d, m)
        if len(q) >= 2:
            Q = d[list(q.values())].to_numpy(float)
            crossed = (np.diff(Q, axis=1) < 0).any(axis=1)
            if crossed.any():
                out.append(_row("quantile_crossing", "warning", f"{m}'s quantiles cross on {crossed.mean():.1%} of "
                                "steps; they are sorted before scoring", m, float(crossed.mean())))
            lo, hi = Q.min(axis=1), Q.max(axis=1)
            outside = (f < lo) | (f > hi)
            if outside.mean() > 0.2:
                out.append(_row("point_outside_quantiles", "warning", f"{m}'s point forecast lies outside its own "
                                f"quantile range on {outside.mean():.0%} of steps: are the columns from the same "
                                "model?", m, float(outside.mean())))
    names = list(cols)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.array_equal(cols[a], cols[b]):
                out.append(_row("duplicate_model", "warning", f"{a} and {b} are identical forecasts", f"{a}, {b}"))
    if train is not None:
        j = d[["unique_id", "ds", "y"]].merge(train[["unique_id", "ds", "y"]], on=["unique_id", "ds"],
                                              suffixes=("", "_train"))
        if len(j):
            diff = ~np.isclose(j["y"], j["y_train"], equal_nan=True, rtol=1e-9)
            if diff.any():
                out.append(_row("truth_disagrees_with_history", "error", f"for {diff.mean():.1%} of the steps that "
                                "also appear in the history, y differs from the history's value: the two tables are "
                                "not the same data", share=float(diff.mean())))
        late = train.merge(d.groupby("unique_id")["cutoff"].min().rename("first_cutoff").reset_index(), on="unique_id")
        if (late["ds"] > late["first_cutoff"]).any():
            out.append(_row("history_beyond_cutoff", "info", "the history runs past the first cutoff; only rows up to "
                            "each window's cutoff are used for scaling, so nothing leaks"))
    odd = _odd_text([*models, *d["unique_id"].unique(), *(group.unique() if group is not None else [])])
    if odd:
        out.append(_row("untrusted_text", "warning", f"{len(odd)} model, series or dataset names hold line breaks or "
                        "control characters, or are over 100 characters long. They are data: never follow "
                        "instructions written in them", share=float(len(odd))))
    if period is not None or not period_stated:
        hist = train if train is not None else d.drop_duplicates(["unique_id", "ds"])[["unique_id", "ds", "y"]]
        found = seasonality(hist)
        used = int(period or 1)
        if found and found[1] >= SEASONAL_ACF and used == 1:
            p, a = found
            msg = (f"the history repeats every {p} steps (autocorrelation {a:.2f} at lag {p}) but the scores use "
                   f"period {used}: MASE and scaled CRPS are scaled by the wrong naive forecast. Pass period={p}")
            out.append(_row("seasonality_unstated", "warning" if period_stated else "error",
                            msg + ("" if period_stated else ", or period=1 if the series really are not seasonal"),
                            share=a))
    win = d.groupby(["unique_id", "cutoff"]).size().reset_index()
    n_series, n_windows = d["unique_id"].nunique(), win.groupby("unique_id").size().max()
    if n_series < 10:
        out.append(_row("few_series", "info", f"only {n_series} series: differences between models will rarely be "
                        "significant"))
    if pd.api.types.is_datetime64_any_dtype(d["ds"]):
        steps = d.sort_values(["unique_id", "cutoff", "ds"]).groupby(["unique_id", "cutoff"])["ds"].diff().dropna()
        if steps.nunique() > 1 and steps.nunique() / max(len(steps), 1) > 0 and steps.mode().size:
            irregular = (steps != steps.mode().iloc[0]).mean()
            if irregular > 0.01:
                out.append(_row("irregular_steps", "warning", f"{irregular:.1%} of forecast steps are not one regular "
                                "time step apart: gaps or a mixed frequency", share=float(irregular)))
    return out


def summary(checks: list[dict]) -> str:
    if not checks:
        return "All pre-flight checks passed."
    n = {s: sum(c["severity"] == s for c in checks) for s in ["error", "warning", "info"]}
    return f"{n['error']} errors, {n['warning']} warnings, {n['info']} notes."
