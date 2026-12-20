"""The surrogate test: does a model know anything a linear forecaster cannot, read from what it loses when the phases
of the series are scrambled?

From the naive-forecaster paper, Result 4(c) (phase blindness): the error of a fixed linear forecaster depends on a
series only through its power spectrum, so it is exactly unchanged when the Fourier phases are randomized (a
surrogate, Theiler et al. 1992) or when time is reversed. Whatever a model knows beyond the spectrum lives in the
phases. So:

    phase skill = skill on the data - mean skill on phase-randomized surrogates     (skill over repeating the last
                                                                                     value, in nats, per series)

is zero for every linear forecaster and positive for a model that uses nonlinear structure (the method of analogues
on the logistic map loses almost everything on the surrogate). And a skill that differs between a series and its
time reversal (an arrow of time) shows nonlinear operations: a linear forecaster never shows one.

The result is exact for a fixed filter and the circular error; fitted forecasters, rolling windows and the jump
between the two ends of a finite series weaken it (the paper's Appendix A.9). So horizoneval (1) uses end-corrected
surrogates on series that wander, randomizing the phases of the differences and integrating, and plain surrogates on
stationary series (surrogate_kind), and (2) sends a linear null (a fitted
least-squares AR on the differences, `linear_ar`) through the same pipeline, and reads a model's phase skill only
against the null's: a model is credited with phase skill when its loss on the surrogates, and its loss beyond the
null's, both exceed twice their standard error over series and MIN_EFFECT nats (the arrow of time is read the same
way), and only where the null's own loss is
within its noise (otherwise the surrogate changed the linear structure and the test cannot be read).
"""

import numpy as np
import pandas as pd

from horizoneval.prediction import as_prediction

MIN_EFFECT = 0.1  # nats: a fitted linear null moves by up to about this much on surrogates
NULL = "linear_ar"


def _randomize(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every Fourier coefficient but the mean (and the Nyquist one) turned by a random phase: same periodogram."""
    F = np.fft.rfft(X, axis=1)
    ph = np.exp(2j * np.pi * rng.uniform(size=F.shape))
    ph[:, 0] = 1.0
    if X.shape[1] % 2 == 0:
        ph[:, -1] = 1.0
    return np.fft.irfft(F * ph, n=X.shape[1], axis=1)


STATIONARY_RATIO = 0.1


def surrogate_kind(Y: np.ndarray) -> str:
    """"level" for series that look stationary, "diff" for series that wander (integrated). The rule: Var(y) is about
    n Var(diff y) / 6 for a random walk of n points and far smaller for a stationary series, so the mean over series of
    Var(y) / (n Var(diff y)) below STATIONARY_RATIO reads as stationary."""
    Y = np.asarray(Y, dtype=float)
    r = Y.var(axis=1) / (Y.shape[1] * np.maximum(np.diff(Y, axis=1).var(axis=1), 1e-300))
    return "level" if float(np.mean(r)) < STATIONARY_RATIO else "diff"


def phase_surrogate(Y: np.ndarray, rng: np.random.Generator, kind: str = "diff") -> np.ndarray:
    """A phase-randomized surrogate of each row. kind="diff" randomizes the differences and integrates from the first
    value (end-corrected: no spurious jump between the two ends of a trending series); kind="level" randomizes the
    series around its least-squares line (the classic surrogate, for stationary series: integrating randomized differences of a stationary
    series lets its level wander, which costs a level-based model skill that is not phase skill)."""
    Y = np.asarray(Y, dtype=float)
    if kind == "level":
        t = np.arange(Y.shape[1]) - (Y.shape[1] - 1) / 2
        slope = (Y * t).sum(axis=1, keepdims=True) / (t ** 2).sum()
        line = Y.mean(axis=1, keepdims=True) + slope * t  # kept: a trend is not a phase
        return line + _randomize(Y - line, rng)
    if kind != "diff":
        raise ValueError(f"kind must be 'diff' or 'level', not {kind!r}")
    d = _randomize(np.diff(Y, axis=1), rng)
    return np.concatenate([Y[:, :1], Y[:, :1] + np.cumsum(d, axis=1)], axis=1)


def circular_mse(w: np.ndarray, u: np.ndarray) -> float:
    """Circular one-step MSE of the fixed linear filter u_t ~ sum_j w_j u_t-j (Result 4(c) holds exactly for it)."""
    pred = sum(wj * np.roll(u, j + 1, axis=-1) for j, wj in enumerate(w))
    return float(np.mean((u - pred) ** 2))


def _skill(model, Y, h, period, cuts):
    """(N,) log MSE(naive) / MSE(model) over the windows ending at the cutoffs, per series."""
    se_m, se_n = np.zeros(Y.shape[0]), np.zeros(Y.shape[0])
    for c in cuts:
        T = Y[:, c:c + h]
        F = as_prediction(model(Y[:, :c], h, period)).point
        if not np.isfinite(F).all():
            raise ValueError("the model returned non-finite forecasts")
        se_m += ((F - T) ** 2).sum(axis=1)
        se_n += ((Y[:, c - 1:c] - T) ** 2).sum(axis=1)
    return np.log(np.maximum(se_n, 1e-300) / np.maximum(se_m, 1e-300))


def _mean_se(x):
    x = x[np.isfinite(x)]
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan)


def surrogate_test(models: dict, Y: np.ndarray, h: int, period: int | None = None, windows: int = 8,
                   n_surrogates: int = 4, seed: int = 0, kind: str = "auto") -> pd.DataFrame:
    """Skill of each model on the data, on n_surrogates phase-randomized surrogates and on the time-reversed series,
    with the phase skill and the arrow of time read against the linear null. models maps names to f(Y, h, period);
    the null `linear_ar` is added when absent. The last windows * h points of each series are forecast, h at a time,
    each from everything before it. kind is the surrogate ("auto": surrogate_kind). One row per model."""
    from horizoneval.benchmark import cutoffs
    from horizoneval.registry import load

    models = dict(models)
    if NULL not in models:
        models = {NULL: load(NULL), **models}
    Y = np.asarray(Y, dtype=float)
    if period and period > 1 and Y.shape[1] % period:
        Y = Y[:, Y.shape[1] % period:]  # whole seasons: a season cut mid-way leaks into every frequency
    cuts = cutoffs(Y.shape[1], h, windows, h)
    kind = surrogate_kind(Y[:, :cuts[0]]) if kind == "auto" else kind
    rng = np.random.default_rng(seed)
    variants = {"data": Y, **{f"surrogate{i}": phase_surrogate(Y, rng, kind) for i in range(n_surrogates)},
                "reversed": Y[:, ::-1].copy()}
    sk = {m: {v: _skill(f, X, h, period, cuts) for v, X in variants.items()} for m, f in models.items()}
    surr = [v for v in variants if v.startswith("surrogate")]
    phase = {m: s["data"] - np.mean([s[v] for v in surr], axis=0) for m, s in sk.items()}
    arrow = {m: s["data"] - s["reversed"] for m, s in sk.items()}
    null_phase, null_phase_se = _mean_se(phase[NULL])
    null_ok = abs(null_phase) <= 2 * (null_phase_se if np.isfinite(null_phase_se) else 0) + MIN_EFFECT
    rows = []
    for m, s in sk.items():
        p, pse = _mean_se(phase[m])
        a, ase = _mean_se(arrow[m])
        ex, exse = _mean_se(phase[m] - phase[NULL])
        ax, axse = _mean_se(arrow[m] - arrow[NULL])
        if m == NULL:
            verdict = "linear null" if null_ok else "null moved: unreadable"
            time_verdict = "linear null"
        else:
            verdict = ("unreadable" if not null_ok else
                       "phase skill" if p > 2 * pse and p > MIN_EFFECT and ex > 2 * exse and ex > MIN_EFFECT
                       else "none shown")
            time_verdict = ("time direction matters" if min(abs(a) - 2 * ase, abs(ax) - 2 * axse) > 0
                            and min(abs(a), abs(ax)) > MIN_EFFECT else "none shown")
        rows.append({"model": m, "series": Y.shape[0], "surrogate": kind, "skill_data": _mean_se(s["data"])[0],
                     "skill_surrogate": float(np.mean([_mean_se(s[v])[0] for v in surr])),
                     "skill_reversed": _mean_se(s["reversed"])[0], "phase_skill": p, "phase_skill_se": pse,
                     "beyond_null": ex, "beyond_null_se": exse, "verdict": verdict,
                     "arrow": a, "arrow_se": ase, "arrow_beyond_null": ax, "arrow_beyond_null_se": axse,
                     "arrow_verdict": time_verdict})
    return pd.DataFrame(rows)
