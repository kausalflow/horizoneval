"""Equivariance probes: which symmetries a forecaster actually has, measured by perturbing its input.

From the naive-forecaster paper (Ma, "Naive forecasters: an operator theory of what a forecast trusts", Sections 2,
3 and 6.4; code in emptymalei/extrapolation-as-forecasts, paper_naive/code/theory_checks.py). A forecaster "trusts"
what it is not symmetric under. The probes ask any forecaster f(Y, h, period), without looking inside it:

    window       does the forecast change when the oldest history is deleted, keeping the last l values?
                 (the identity, repeat-the-last-value, is the only forecaster unchanged down to l = 1: Result 1)
    affine       f(a y + b) = a f(y) + b?   (changing units or adding an offset changes nothing real)
    log          f(exp y) = exp f(y)?        (the identity is the only classic equivariant under a monotone map)
    pass-through add a pattern p (a level, a line, a season) to the history: does the forecast carry the pattern's own
                 continuation?  Delta_p(h) = f(y + a p)_n+h - f(y)_n+h - a p_n+h, and the response ratio
                 rho = (f(y + a p) - f(y)) / (a p_n+h): 1 when the pattern passes through, below 1 when the forecaster
                 shrinks it, 0 when it ignores it.

Every error is in units of the identity's root mean squared error at the same step (read from the history), so 0.01
means "one percent of what repeating the last value typically misses by". A probe holds when that error is below
TOL; the answer for the classics is known exactly (tests/test_paper.py), which checks the instrument.
"""

import warnings

import numpy as np
import pandas as pd

from horizoneval.prediction import as_prediction

TOL = 1e-6      # in units of the identity's RMSE: holds (exact, up to rounding)
APPROX = 0.05   # holds approximately
WINDOWS = (1, 2, 8, 32)


def _point(model, Y, h, period):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F = as_prediction(model(Y, h, period)).point
    if F.shape != (Y.shape[0], h):
        raise ValueError(f"forecaster returned shape {F.shape}, expected {(Y.shape[0], h)}")
    return F


def _try(model, Y, h, period):
    """The forecast, or None where the forecaster is undefined or not finite on this input (it fails the probe)."""
    try:
        F = _point(model, Y, h, period)
    except Exception:  # noqa: BLE001  (a forecaster that cannot run on a short window fails the window probe)
        return None
    return F if np.isfinite(F).all() else None


def naive_rmse(Y: np.ndarray, h: int) -> np.ndarray:
    """(N, h): the identity's RMSE at steps 1..h on each history, sqrt(mean (y_t+k - y_t)^2); the probes' unit."""
    out = np.empty((Y.shape[0], h))
    for k in range(1, h + 1):
        d = Y[:, k:] - Y[:, :-k] if k < Y.shape[1] else np.diff(Y, axis=1)
        out[:, k - 1] = np.sqrt((d ** 2).mean(axis=1))
    return np.maximum(out, 1e-12)


def _verdict(err):
    if err is None or not np.isfinite(err):
        return "fails"
    return "holds" if err < TOL else ("approximately" if err < APPROX else "broken")


def probes(model, Y: np.ndarray, h: int, period: int | None = None, scale: float = 1.0,
           windows=WINDOWS) -> pd.DataFrame:
    """One row per probe: its setting, the mean and largest error over series and steps (in identity RMSEs), the mean
    response ratio for pass-through probes, and the verdict (holds / approximately / broken / fails).

    scale sets the size of the added patterns: a level of `scale` standard deviations of the series, a line rising
    `scale` standard deviations of the differences per step, a season of amplitude `scale` standard deviations.
    """
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[1]
    F0 = _point(model, Y, h, period)
    unit = naive_rmse(Y, h)
    k = np.arange(1, h + 1)
    rows = []

    def add(probe, setting, err=None, rho=None, note=""):
        e = None if err is None else np.abs(err) / unit
        rows.append({"probe": probe, "setting": setting,
                     "error_mean": None if e is None else float(np.nanmean(e)),
                     "error_max": None if e is None else float(np.nanmax(e)),
                     "rho_mean": None if rho is None else float(np.nanmean(rho)),
                     "rho_by_step": None if rho is None else [float(x) for x in np.nanmean(rho, axis=0)],
                     "verdict": "fails" if e is None else _verdict(float(np.nanmax(e))), "note": note})

    for ell in windows:
        if ell >= n:
            continue
        F = _try(model, Y[:, -ell:], h, period)
        add("window", f"last {ell} values", None if F is None else F - F0,
            note="" if F is not None else "the forecaster cannot run on this window")
    sd = np.maximum(Y.std(axis=1, keepdims=True), 1e-12)
    for a, b in ((2.0, 3.0), (0.1, -5.0)):
        F = _try(model, a * Y + b * sd, h, period)
        add("affine", f"a = {a:g}, b = {b:g} sd", None if F is None else (F - (a * F0 + b * sd)) / a)
    mu = Y.mean(axis=1, keepdims=True)
    s = 2 * sd  # exp((y - mu) / 2 sd): a monotone map of moderate curvature, positive by construction
    F = _try(model, np.exp((Y - mu) / s), h, period)
    if F is not None and (F > 0).all():
        add("log", "f(exp y) = exp f(y)", np.log(F) * s + mu - F0)
    else:
        add("log", "f(exp y) = exp f(y)", None, note="the forecast of a positive series is not positive")
    t = np.arange(n) - (n - 1)  # 0 at the last observation
    tf = k.astype(float)
    dsd = np.maximum(np.diff(Y, axis=1).std(axis=1, keepdims=True), 1e-12)
    patterns = {"level": (np.ones(n), np.ones(h), scale * sd),
                "line": (t.astype(float), tf, scale * dsd)}
    if period and period > 1:
        ph = 2 * np.pi / period
        patterns["season"] = (np.sin(ph * (t + 0.5)), np.sin(ph * (tf + 0.5)), scale * sd)
    for name, (p_ctx, p_fut, a) in patterns.items():
        F = _try(model, Y + a * p_ctx[None], h, period)
        if F is None:
            add("pass-through", name, None, note="the forecaster cannot run on the shifted history")
            continue
        target = a * p_fut[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(np.abs(p_fut)[None] > 1e-9, (F - F0) / target, np.nan)
        add("pass-through", name, F - F0 - target, rho)
    return pd.DataFrame(rows)


def symmetries(table: pd.DataFrame) -> dict:
    """A short reading of a probe table: the shortest window the forecast is unchanged on, and which symmetries hold."""
    w = table[table["probe"] == "window"]
    shortest = None
    for ell, v in sorted(zip((int(s.split()[1]) for s in w["setting"]), w["verdict"]), reverse=True):
        if v != "holds":
            break
        shortest = ell  # unchanged on this window and on every longer one probed

    def ok(probe, setting=None):
        t = table[(table["probe"] == probe) & ((table["setting"] == setting) if setting else True)]
        return None if not len(t) else ("holds" if (t["verdict"] == "holds").all() else
                                        "approximately" if t["verdict"].isin(["holds", "approximately"]).all() else
                                        "no")

    return {"no_memory": shortest == 1, "shortest_window": shortest,
            "affine": ok("affine"), "log": ok("log"),
            "passes": {s: ok("pass-through", s) for s in table.loc[table["probe"] == "pass-through", "setting"]}}
