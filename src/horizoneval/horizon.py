"""The horizon law: how skill over repeating the last value should fade with the forecast step, read from the history.

From the naive-forecaster paper, Result 6 (code: paper_naive/code/laws.py). On a series whose changes have short
memory, repeating the last value misses by a sum of h changes, whose variance grows like h, while the part of that sum
the past can predict stays bounded. So the best possible skill fades like 1/h:

    h * log MSE_h(identity) / MSE_h(best)  ->  Var(c) / sigma_LR^2          (c: Beveridge-Nelson transitory part)

and on a stationary series the skill tends to log 2 (forecasting the mean halves the error of a stale last value).
For a series whose changes have the moving-average form v_t = sum_j psi_j e_t-j the whole curve is exact:

    MSE*_k        = s^2 sum_{m=1..k} (psi_0 + ... + psi_m-1)^2                the best linear forecast's error
    MSE_k(id)     = MSE*_k + s^2 sum_{i>=0} (psi_i+1 + ... + psi_i+k)^2        the identity's error
    best skill_k  = log MSE_k(id) / MSE*_k

horizoneval fits an AR(p) to the changes of each history, turns it into psi, and gives the expected curve of the best
linear skill per step, its limit, and the regime. It is a diagnostic, used three ways in the ladder:

- measured skill of the linear rung against the expected curve (an independent check: they should agree within noise
  on series that are linear and do not change between the history and the scored windows);
- persistent negative skill at long steps can only come from a wrong symmetry (a trend or a mean reversion the data do
  not have) or a wrong prior: such a model is flagged, because repeating the last value beats it far out;
- a drift that explains most of the identity's error voids the law (that error then grows like h^2), and is flagged.
"""

import numpy as np
import pandas as pd

P = 8            # AR order fitted to the changes
J = 4000         # terms of psi kept (AR roots well inside the unit circle decay long before)
MEAN_REVERTING = 0.97  # largest root of the AR on the levels below this: the levels are stationary
DRIFT_SHARE = 0.5  # the drift explains more than half of the identity's largest squared error up to step h


def psi_of_ar(coef: np.ndarray, J: int = J) -> np.ndarray:
    """Impulse response psi_0..psi_J-1 of v_t = sum_i coef_i v_t-i + e_t."""
    psi = np.zeros(J)
    psi[0] = 1.0
    for j in range(1, J):
        k = min(j, len(coef))
        psi[j] = np.dot(coef[:k], psi[j - k:j][::-1])
    return psi


def law(psi: np.ndarray, h: int) -> dict:
    """The best linear skill over the identity at steps 1..h for changes with impulse response psi (unit innovation
    variance; it cancels), the limit of h * skill, and the long-run share psi(1)^2 / sum psi^2."""
    cum = np.cumsum(psi)                  # cum[m] = psi_0 + ... + psi_m
    total = cum[-1]
    k = np.arange(1, h + 1)
    mse_opt = np.array([np.sum(cum[:m] ** 2) for m in k])
    var_p = np.array([np.sum((cum[m:] - cum[:len(cum) - m]) ** 2) for m in k])
    tail = total - cum                   # sum_{j>i} psi_j
    lr_share = total ** 2 / np.sum(psi ** 2)
    limit = float(np.sum(tail ** 2) / total ** 2) if lr_share > 1e-12 else np.inf
    return {"skill": np.log1p(var_p / mse_opt), "limit": limit, "long_run_share": float(lr_share)}


def _ar(u: np.ndarray, p: int, ridge: float = 1e-6):
    """Least-squares AR(p) on each (demeaned) row: coefficients (N, p) and residual variances (N,)."""
    n = u.shape[1]
    X = np.stack([u[:, p - lag:n - lag] for lag in range(1, p + 1)], axis=2)
    A = np.einsum("mti,mtj->mij", X, X) + ridge * (n - p) * np.eye(p)
    coef = np.linalg.solve(A, np.einsum("mti,mt->mi", X, u[:, p:])[..., None])[..., 0]
    return coef, ((u[:, p:] - np.einsum("mti,mi->mt", X, coef)) ** 2).mean(axis=1)


def _radius(c: np.ndarray) -> float:
    r = np.abs(np.roots(np.concatenate([[1.0], -c])))
    return float(r.max()) if len(r) else 0.0


def fit(H: np.ndarray, h: int, p: int = P) -> dict:
    """Fit the law to (N, n) histories. Per series: an AR(p) on the demeaned levels; if it is clearly mean-reverting
    (largest root below MEAN_REVERTING) the levels are stationary and the changes' psi follows from it, otherwise an
    AR(p) on the demeaned changes gives psi. Returns the expected best skill per step (mean over series, and per
    series), the regime (majority) and its limit, and how much of the identity's error up to step h the drift explains
    (drift_share, median over series; drift when above DRIFT_SHARE)."""
    Y = np.asarray(H, dtype=float)
    v = np.diff(Y, axis=1)
    N, n = v.shape
    p = max(1, min(p, n // 8))
    mu = v.mean(axis=1, keepdims=True)
    c_lev, _ = _ar(Y - Y.mean(axis=1, keepdims=True), p)
    c_dif, _ = _ar(v - mu, p)
    skills, limits = np.empty((N, h)), np.empty(N)
    stationary = np.zeros(N, dtype=bool)
    for i in range(N):
        if _radius(c_lev[i]) < MEAN_REVERTING:
            stationary[i] = True
            psi = np.diff(np.concatenate([[0.0], psi_of_ar(c_lev[i])]))  # changes of a stationary series
        else:
            c = c_dif[i]
            r = _radius(c)
            if r >= 0.995:  # no psi for a root on or outside the unit circle: shrink it inside
                c = c * (0.995 / r) ** np.arange(1, p + 1)
            psi = psi_of_ar(c)
        lw = law(psi, h)
        skills[i], limits[i] = lw["skill"], lw["limit"]
    # how much of the identity's largest squared error up to step h the drift explains, on the history
    lag = min(h, n - 1)
    worst = np.max([((Y[:, k:] - Y[:, :-k]) ** 2).mean(axis=1) for k in range(1, lag + 1)], axis=0)
    share = (lag * mu[:, 0]) ** 2 / np.maximum(worst, 1e-300)
    regime = "stationary" if stationary.mean() > 0.5 else "integrated"
    lim = float(np.log(2)) if regime == "stationary" else float(np.median(limits[~stationary]))
    return {"expected": skills.mean(axis=0), "expected_per_series": skills, "regime": regime,
            "limit": lim, "limit_of": "skill" if regime == "stationary" else "h_times_skill",
            "stationary_share": float(stationary.mean()), "drift_share": float(np.median(share)),
            "drift": bool(np.median(share) > DRIFT_SHARE), "ar_order": p}


def step_skill(frame: pd.DataFrame, meta: pd.DataFrame, models: list[str], naive: str) -> pd.DataFrame:
    """Per model, dataset, series and step: log MSE(naive) / MSE(model) over the windows, scored by
    horizoneval.evaluate (each step becomes its own one-step series, so one call scores every step)."""
    from horizoneval.evaluate import evaluate

    f = frame.sort_values(["unique_id", "cutoff", "ds"], kind="stable").copy()
    f["step"] = f.groupby(["unique_id", "cutoff"]).cumcount() + 1
    f["series"] = f["unique_id"]
    f["unique_id"] = f["unique_id"].astype(str) + "@" + f["step"].astype(str)
    m = meta.set_index("unique_id")
    ids = f[["unique_id", "series", "step"]].drop_duplicates("unique_id")
    sub_meta = pd.DataFrame({"unique_id": ids["unique_id"].to_numpy(),
                             "dataset": m.loc[ids["series"], "dataset"].to_numpy(), "period": 1})
    ev = evaluate(f.drop(columns=["series", "step"]), None, models=[naive, *models], series=sub_meta,
                  reference=None, decide=False)
    s = ev.scores.assign(se=ev.scores["mse"] * ev.scores["n"])
    g = s.groupby(["model", "dataset", "series"])
    mse = (g["se"].sum() / g["n"].sum().replace(0, np.nan)).unstack("model")
    out = np.log(mse[[naive]].to_numpy().clip(1e-300) / mse[models].to_numpy().clip(1e-300))
    d = pd.DataFrame(out, index=mse.index, columns=models).stack().rename("skill").reset_index()
    d = d.rename(columns={"level_3": "model"}) if "level_3" in d else d
    d.columns = ["dataset", "sub", "model", "skill"]
    d = d.merge(ids.rename(columns={"unique_id": "sub"}), on="sub").drop(columns="sub")
    return d
