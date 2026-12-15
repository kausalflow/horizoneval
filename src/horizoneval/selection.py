"""Systematic model selection: keep the models the data cannot rule out, then choose among them by a stated rule.

Everything here reads loss arrays (windows, series, models) built from the scores `horizoneval.evaluate` produced;
nothing is scored twice (the combination is a forecast column, scored like any other).

- mcs            Model Confidence Set (Hansen, Lunde & Nason 2011, range statistic T_R): the models that contain the best
                 one with probability 1 - alpha. Bootstrap over series and windows at once, so that a shock shared by
                 every series at one cutoff does not make models look different.
- pairs          every model against every other: the paired test robust to correlation within series and within
                 windows (stats.two_way_p), with Holm's correction for the number of comparisons
- ranks          Friedman test over series and the Nemenyi critical difference of mean ranks (Demsar 2006)
- pick           the choice inside the set: the simplest (or your preferred) model the data cannot rule out, else the
                 lowest loss; its honest score is measured on data it was not chosen on
- beats          which models beat your baseline (reference), controlling the chance of any false claim: Romano &
                 Wolf's (2005) stepwise test, with the overall "does anything beat it?" p value of Hansen's (2005)
                 test for superior predictive ability
- equivalence    is a model practically as good as the best? Probability, over the bootstrap, that its loss is within a
                 tolerance of the best loss (a region of practical equivalence, as in Benavoli et al. 2017). The rules
                 "simplest" and "your preference" pick only a model shown to be practically as good.
- horizons       does choosing one model for short horizons and another for long ones beat one model, on unseen data?
- combination    the mean of the set's members, chosen without looking at the window (or series) it forecasts,
                 added to the frame as one more forecast

The statistics are checked by simulation in `horizoneval.verify` and tests/test_selection.py.
"""

import numpy as np
import pandas as pd
from scipy import stats

from horizoneval.stats import two_way_p

ALPHA_SET = 0.1  # the set holds the best model with 90% confidence
ALPHA_TEST = 0.05
TOLERANCE = 0.02  # practically as good: loss within 2% of the best
SURE = 0.95  # "shown to be practically as good" means with this probability
COMBINATION = "combination"
# Simplest first. The baselines of horizoneval and their names in statsforecast; anything else counts as complex.
SIMPLE = ("naive", "Naive", "seasonal_naive", "SeasonalNaive", "mean", "HistoricAverage", "drift",
          "RandomWalkWithDrift", "WindowAverage", "SeasonalWindowAverage")


def complete(L: np.ndarray) -> np.ndarray:
    """Keep only the (window, series) cells that every model scored, so that all models face the same data."""
    ok = np.isfinite(L).all(axis=2)
    return np.where(ok[..., None], L, np.nan)


def means(L: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.nanmean(L, axis=(0, 1))


def boot_means(L: np.ndarray, n_boot=1000, seed=0) -> np.ndarray:
    """(n_boot, M) mean losses under a bootstrap that resamples series and windows at once (pigeonhole bootstrap).

    A resample weights cell (w, s) by (times window w drawn) x (times series s drawn); missing cells weigh nothing."""
    W, S, M = L.shape
    rng = np.random.default_rng(seed)
    ok = np.isfinite(L[..., 0]).astype(float)
    L0 = np.where(np.isfinite(L), L, 0.0)
    out, chunk = [], max(1, 5_000_000 // max(S * M, 1))
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        cw = rng.multinomial(W, np.full(W, 1 / W), size=b).astype(float) if W > 1 else np.ones((b, 1))
        cs = rng.multinomial(S, np.full(S, 1 / S), size=b).astype(float)
        num = np.einsum("bw,wsm,bs->bm", cw, L0, cs, optimize=True)
        den = np.einsum("bw,ws,bs->b", cw, ok, cs, optimize=True)
        with np.errstate(all="ignore"):
            out.append(num / den[:, None])
    return np.concatenate(out)


def pair_variance(L: np.ndarray):
    """(d, sd, df): for every pair (i, j) of models, the mean loss difference, its standard error robust to correlation
    within series and within windows (two-way clustering, as stats.two_way_p), and the degrees of freedom two_way_p
    uses (min(S, W) - 1; S - 1 with one window): with few windows a shock shared by a window is hard to tell from
    noise, so the set stays wide."""
    L = complete(L)
    W, S, _M = L.shape
    ok = np.isfinite(L[..., 0])
    N = ok.sum()
    L0 = np.where(ok[..., None], L, 0.0)
    mu = L0.sum(axis=(0, 1)) / N
    d = mu[:, None] - mu[None, :]
    ns, nw = ok.sum(axis=0), ok.sum(axis=1)  # cells per series, per window
    R, C = L0.sum(axis=0), L0.sum(axis=1)  # (S, M), (W, M)
    # residual sums of pair (i, j) per series are A_i - A_j with A = R - n_s mu, so their squares sum to
    # G_ii + G_jj - 2 G_ij with G = A'A: (M, M) memory whatever the number of series
    def spread(A):
        G = A.T @ A
        return np.diag(G)[:, None] + np.diag(G)[None, :] - 2 * G

    vs = spread(R - ns[:, None] * mu[None]) / N ** 2 * S / max(S - 1, 1)
    Q = np.einsum("wsi,wsj->ij", L0, L0)
    vc = (np.diag(Q)[:, None] + np.diag(Q)[None, :] - 2 * Q - N * d ** 2) / N ** 2
    if W < 2:
        return d, np.sqrt(np.maximum(vs, 0)), max(S - 1, 1)
    vw = spread(C - nw[:, None] * mu[None]) / N ** 2 * W / max(W - 1, 1)
    v = vs + vw - vc
    v = np.where(v > 0, v, np.maximum(vs, vw))
    return d, np.sqrt(v), max(min(S, W) - 1, 1)  # two_way_p's degrees of freedom


def mcs(L: np.ndarray, models: list[str], alpha=ALPHA_SET, n_boot=1000, seed=0) -> dict:
    """The Model Confidence Set: eliminate the worst model while the set's models are significantly different.

    At each step, t_ij = (mean loss of i - mean loss of j) / its standard error, and the test of "all equally good"
    uses the range statistic T_R = max |t_ij| (Hansen et al.'s T_R; T_max, which compares each model with the set's
    average, loses power when several models are equally bad). The standard errors are the two-way clustered ones
    of pair_variance, widened for few windows or series; the bootstrap gives the distribution of the maximum of the
    standardized differences (their correlation across pairs). The model eliminated is the one with the largest
    max_j t_ij. Elimination continues to the last
    model so that every model gets an MCS p value (the largest test p value up to its elimination); the set is the
    models whose p value is at least alpha."""
    L = complete(L)
    M = len(models)
    mu = means(L)
    B = boot_means(L, n_boot, seed)
    keep = np.isfinite(B).all(axis=1)
    B = B[keep]
    D, SD, DF = pair_variance(L)
    alive, p_of, order, running = list(range(M)), {}, [], 0.0
    while len(alive) > 1:
        a = np.array(alive)
        d = D[np.ix_(a, a)]  # (k, k) loss of i minus loss of j
        sd = SD[np.ix_(a, a)]
        db = B[:, a][:, :, None] - B[:, a][:, None, :]
        se = db.std(axis=0, ddof=1) if len(B) > 1 else np.zeros_like(d)
        with np.errstate(all="ignore"):
            t = np.where(sd > 0, d / sd, 0.0)
            t = stats.norm.ppf(stats.t.cdf(t, DF))  # t with DF degrees of freedom on the normal scale of tb
            t = np.clip(np.nan_to_num(t), -40, 40)
            tb = np.abs(np.where(se > 0, (db - db.mean(axis=0)) / se, 0.0)).max(axis=(1, 2))
        p = float(np.mean(tb >= np.abs(t).max())) if len(tb) else 1.0
        running = max(running, p)
        worst = int(a[np.argmax(t.max(axis=1) + 1e-12 * d.mean(axis=1))])
        p_of[models[worst]] = running
        order.append(models[worst])
        alive.remove(worst)
    p_of[models[alive[0]]] = 1.0
    in_set = [m for m in models if p_of[m] >= alpha]
    in_set.sort(key=lambda m: mu[models.index(m)])
    return {"alpha": alpha, "set": in_set, "dropped": [m for m in order if m not in in_set],
            "p_value": {m: p_of[m] for m in models}, "mean": {m: float(mu[j]) for j, m in enumerate(models)},
            "series": int(np.isfinite(L[..., 0]).any(axis=0).sum()), "windows": int(L.shape[0])}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm's step-down adjusted p values: the familywise error stays below alpha whatever the dependence."""
    p = np.asarray(p, float)
    m = len(p)
    if not m:
        return p
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))
    adj = np.maximum.accumulate((m - np.arange(m)) * np.where(np.isfinite(p[order]), p[order], 1.0))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def pairs(L: np.ndarray, models: list[str], alpha=ALPHA_TEST) -> list[dict]:
    """Every pair of models: mean loss difference, robust p value, Holm-adjusted p value, and who is better (or None
    when the adjusted p value is not below alpha)."""
    L = complete(L)
    rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            D = L[:, :, i] - L[:, :, j]
            keep = np.isfinite(D).any(axis=0)
            D = D[:, keep]
            fin = D[np.isfinite(D)]
            if not fin.size or np.allclose(fin, 0):
                mu, p = 0.0, 1.0
            else:
                mu, p, _ = two_way_p(D)
            rows.append({"a": models[i], "b": models[j], "mean_diff": mu, "p": p})
    adj = holm(np.array([r["p"] for r in rows]))
    for r, q in zip(rows, adj):
        r["p_holm"] = float(q)
        r["better"] = (r["a"] if r["mean_diff"] < 0 else r["b"]) if q < alpha else None
    return rows


def ranks(L: np.ndarray, models: list[str], alpha=ALPHA_TEST) -> dict:
    """Friedman test over series (blocks) and models, and the Nemenyi critical difference of mean ranks: two models
    whose mean ranks differ by less than it are not significantly different."""
    with np.errstate(all="ignore"):
        X = np.nanmean(complete(L), axis=0)
    X = X[np.isfinite(X).all(axis=1)]
    n, k = X.shape
    r = stats.rankdata(X, axis=1)
    out = {"series": int(n), "models": int(k),
           "mean_ranks": dict(sorted(zip(models, r.mean(axis=0).tolist()), key=lambda kv: kv[1]))}
    if n >= 2 and k >= 3 and not np.allclose(r, r[0]):
        out["friedman_stat"], out["friedman_p"] = map(float, stats.friedmanchisquare(*X.T))
    if n >= 2 and k >= 2:
        q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
        out["critical_difference"] = float(q * np.sqrt(k * (k + 1) / (6 * n)))
    return out


def equivalence(B: np.ndarray, models: list[str], tolerance=TOLERANCE) -> dict:
    """Per model: probability over the bootstrap that its mean loss is within `tolerance` (relative) of the best
    model's in the same resample."""
    best = B.min(axis=1, keepdims=True)
    within = B <= best * (1 + tolerance) + 1e-12
    return {m: float(within[:, j].mean()) for j, m in enumerate(models)}


def beats(L: np.ndarray, models: list[str], reference: str, alpha=ALPHA_TEST, n_boot=1000, seed=0,
          B: np.ndarray | None = None) -> dict:
    """Which models have lower loss than `reference`, with the chance of any false claim at most alpha.

    Romano & Wolf's (2005) StepM: t_m = (loss of reference - loss of m) / its two-way robust standard error (on the
    normal scale, as in mcs); reject every model whose t exceeds the 1 - alpha quantile of the bootstrap maximum of
    the standardized differences over the models not yet rejected, and repeat until none is. spa_p is the p value of
    "no model beats the reference", Hansen's (2005) consistent SPA test: models clearly worse than the reference are
    recentred at their own mean, so that poor or irrelevant models do not dilute the test."""
    L = complete(L)
    r = models.index(reference)
    others = [j for j in range(len(models)) if j != r]
    if not others:
        return {"reference": reference, "better": [], "spa_p": np.nan, "t": {}}
    D, SD, DF = pair_variance(L)
    d = D[r, others]  # positive: the model has lower loss than the reference
    with np.errstate(all="ignore"):
        t = np.where(SD[r, others] > 0, d / SD[r, others], 0.0)
    t = np.clip(np.nan_to_num(stats.norm.ppf(stats.t.cdf(t, DF))), -40, 40)
    if B is None:
        B = boot_means(L, n_boot, seed)
    B = B[np.isfinite(B).all(axis=1)]
    db = B[:, [r]] - B[:, others]
    se = db.std(axis=0, ddof=1)
    with np.errstate(all="ignore"):
        z = np.where(se > 0, (db - db.mean(axis=0)) / se, 0.0)
    n = max(int(np.isfinite(L[..., 0]).any(axis=0).sum()), 3)
    poor = t <= -np.sqrt(2 * np.log(np.log(n)))
    zc = z + np.where(poor, t, 0.0)  # Hansen's recentring of clearly worse models
    spa_p = float(np.mean(zc.max(axis=1) >= t.max())) if len(zc) else np.nan
    active, better = np.ones(len(others), bool), np.zeros(len(others), bool)
    while active.any():
        crit = np.quantile(z[:, active].max(axis=1), 1 - alpha) if len(z) else np.inf
        new = active & (t > crit)
        if not new.any():
            break
        better |= new
        active &= ~new
    return {"reference": reference, "better": [models[j] for j, b in zip(others, better) if b],
            "spa_p": spa_p, "t": {models[j]: float(v) for j, v in zip(others, t)}}


def pick(in_set: list[str], mean: dict, prefer=None, equiv: dict | None = None) -> tuple[str, str]:
    """(model, rule): the set's lowest mean loss by default; with `prefer` = "simplest", the simplest baseline shown
    to be practically as good as the best; with `prefer` = a list (your order, e.g. cheapest first), the first of it
    shown to be practically as good. "Shown" means `equiv[m]` >= SURE (see equivalence); without `equiv`, being in the
    set is enough.

    Not being ruled out is not enough for these rules: on few series a much worse baseline often stays in the set."""
    if prefer:
        order = list(SIMPLE) if prefer == "simplest" else [prefer] if isinstance(prefer, str) else list(prefer)
        for m in order:
            if m in in_set and (equiv is None or equiv.get(m, 0.0) >= SURE):
                return m, "simplest" if prefer == "simplest" else "your preference"
    return min(in_set, key=lambda m: (mean[m], m.startswith(COMBINATION))), "lowest loss"


def simplest(in_set: list[str]) -> str | None:
    return next((m for m in SIMPLE if m in in_set), None)


def _rounds(W: int, S: int, seed: int):
    """The (selection, evaluation) splits of choose.honest_losses: later windows, or the two halves of the series."""
    if W >= 2:
        for w in range(1, W):
            yield np.arange(w), np.array([w]), np.ones(S, bool), np.ones(S, bool)
    else:
        from horizoneval.choose import _folds

        for sel, ev in _folds(S, seed):
            yield np.arange(1), np.arange(1), sel, ev


def honest_pick(L: np.ndarray, models: list[str], prefer=None, alpha=ALPHA_SET, n_boot=300, seed=0) -> dict:
    """The honest score of choosing by the set and the rule, against choosing the lowest backtest loss, both scored
    on data the choice was not made on (later windows, or the other half of the series)."""
    L = complete(L)
    W, S, M = L.shape
    e_rule, e_low, picks = np.full((max(W - 1, 1), S), np.nan), np.full((max(W - 1, 1), S), np.nan), []
    for r, (ws, we, ss, se) in enumerate(_rounds(W, S, seed)):
        block = L[np.ix_(ws, np.flatnonzero(ss), np.arange(M))]
        if not np.isfinite(block).any():
            continue
        st = mcs(block, models, alpha, n_boot, seed)
        eq = equivalence(boot_means(block, n_boot, seed), models) if prefer else None
        m, _ = pick(st["set"], st["mean"], prefer, eq)
        low = int(np.nanargmin(means(block)))
        row = 0 if W < 2 else r
        idx = np.flatnonzero(se)
        with np.errstate(all="ignore"):
            e_rule[row, idx] = np.nanmean(L[np.ix_(we, idx)][:, :, models.index(m)], axis=0)
            e_low[row, idx] = np.nanmean(L[np.ix_(we, idx)][:, :, low], axis=0)
        picks.append(m)
    with np.errstate(all="ignore"):
        a, b = np.nanmean(e_rule, axis=0), np.nanmean(e_low, axis=0)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    p = (float(2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d) - 1))
         if len(d) >= 3 and d.std(ddof=1) > 0 else (1.0 if len(d) else np.nan))
    return {"rule_score": float(a[ok].mean()) if ok.any() else np.nan,
            "lowest_score": float(b[ok].mean()) if ok.any() else np.nan, "p_value": p, "picks": picks,
            "mode": "later windows" if W >= 2 else "other half of the series"}


def horizons(tensors: list[np.ndarray], weights: list[float], labels: list[str], models: list[str],
             alpha=ALPHA_TEST, seed=0) -> dict:
    """Per horizon bucket: the winner and the set; and whether choosing per bucket beats one model for all steps, both
    chosen on some data and scored on other data (as choose.segments does for segments)."""
    from horizoneval.choose import honest_losses

    w = np.asarray(weights, float) / np.sum(weights)
    Ts = [complete(T) for T in tensors]
    whole = sum(wi * T for wi, T in zip(w, Ts))
    one, _, mode = honest_losses(whole, seed=seed)
    per = sum(wi * honest_losses(T, seed=seed)[0] for wi, T in zip(w, Ts))
    ok = np.isfinite(one) & np.isfinite(per)
    d = per[ok] - one[ok]
    if len(d) >= 3 and d.std(ddof=1) > 0:
        p = float(2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d) - 1))
    else:
        p = 1.0 if len(d) and np.allclose(d, 0) else np.nan
    gain = 1 - per[ok].mean() / one[ok].mean() if ok.any() and one[ok].mean() > 0 else np.nan
    buckets = []
    for lab, T in zip(labels, Ts):
        mu = means(T)
        buckets.append({"steps": lab, "winner": models[int(np.nanargmin(mu))],
                        "mean": {m: float(mu[j]) for j, m in enumerate(models)}})
    winners = {b["winner"] for b in buckets}
    return {"buckets": buckets, "one_model_score": float(one[ok].mean()) if ok.any() else np.nan,
            "per_horizon_score": float(per[ok].mean()) if ok.any() else np.nan, "gain_rel": float(gain),
            "p_value": p, "recommend": bool(len(winners) > 1 and gain > 0 and p < alpha), "mode": mode}


def buckets(h: int) -> list[np.ndarray]:
    """Short, medium and long horizon: the forecast steps split into up to three equal parts."""
    return [b for b in np.array_split(np.arange(h), min(3, h)) if len(b)] if h >= 2 else []


def bucket_label(steps: np.ndarray) -> str:
    return f"steps {steps[0] + 1}-{steps[-1] + 1}" if len(steps) > 1 else f"step {steps[0] + 1}"


def select(L: np.ndarray, models: list[str], prefer=None, horizon=None, n_boot=1000, seed=0, reference=None,
           tolerance=TOLERANCE) -> dict:
    """The whole selection for one dataset: the set, the pairwise tests, the ranks, practical equivalence, the pick and
    its honest score, which models beat the reference, and (with `horizon` = (tensors, weights, labels)) the
    per-horizon check."""
    st = mcs(L, models, ALPHA_SET, n_boot, seed)
    B = boot_means(complete(L), n_boot, seed + 1)
    B = B[np.isfinite(B).all(axis=1)]
    eq = equivalence(B, models, tolerance)
    m, rule = pick(st["set"], st["mean"], prefer, eq)
    out = {"set": st, "pairs": pairs(L, models), "ranks": ranks(L, models), "pick": m, "rule": rule,
           "best_estimate": min(models, key=lambda x: st["mean"][x] if np.isfinite(st["mean"][x]) else np.inf),
           "tolerance": tolerance, "practically_as_good": eq, "prefer": prefer,
           "honest": honest_pick(L, models, prefer, seed=seed) if len(models) > 1 else None, "horizons": None,
           "beats_reference": (beats(L, models, reference, B=B) if reference in models and len(models) > 1
                               else None)}
    if horizon is not None and len(horizon[0]) > 1 and len(models) > 1:
        out["horizons"] = horizons(*horizon, models, seed=seed)
    return out


def sentence(s: dict, metric: str) -> tuple[str, str]:
    """The selection in plain words: (why this pick, from the set; what else the tests found)."""
    st = s["set"]
    kept, dropped = st["set"], st["dropped"]
    conf = f"{100 * (1 - st['alpha']):.0f}%"
    if len(kept) == 1:
        lead = f"It is the only model the data cannot rule out: with {conf} confidence it is the best by {metric}."
    else:
        tol = f"{100 * s.get('tolerance', TOLERANCE):.0f}%"
        why = {"simplest": f"the simplest model shown to be practically as good as the best (within {tol})",
               "your preference": f"first in your order among those shown to be practically as good (within {tol})",
               "lowest loss": "the one with the lowest loss"}[s["rule"]]
        lead = (f"The data cannot rule out {len(kept)} models ({', '.join(kept)}); with {conf} confidence the best "
                f"by {metric} is among them, and {s['pick']} is {why}.")
        if s["pick"] != s["best_estimate"]:
            lead += f" {s['best_estimate']} has the lowest backtest loss, but not by enough to rule the others out."
        elif s["rule"] == "lowest loss" and simplest(kept) and simplest(kept) != s["pick"]:
            sm = simplest(kept)
            p_eq = (s.get("practically_as_good") or {}).get(sm)
            tol = f"{100 * s.get('tolerance', TOLERANCE):.0f}%"
            if p_eq is not None and p_eq >= SURE:
                lead += (f" The simpler {sm} is practically as good (within {tol} of the best with probability "
                         f"{p_eq:.2f}); ask for the simplest model to choose it.")
            else:
                lead += (f" The simpler {sm} cannot be ruled out, but it is not shown to be practically as good "
                         f"(within {tol} of the best with probability {p_eq if p_eq is not None else float('nan'):.2f}).")
    if s.get("prefer") and s["rule"] == "lowest loss" and len(kept) > 1:
        lead += (f" None of the {'simple baselines' if s['prefer'] == 'simplest' else 'models you prefer'} is shown to "
                 f"be practically as good (within {100 * s.get('tolerance', TOLERANCE):.0f}% of the best with "
                 f"probability {SURE:.2f}), so the pick is the lowest loss.")
    if dropped:
        lead += f" {', '.join(dropped)} {'is' if len(dropped) == 1 else 'are'} worse and can be dropped."
    tail = ""
    bt = s.get("beats_reference")
    if bt:
        ref = bt["reference"]
        if bt["better"]:
            tail += (f" {', '.join(bt['better'])} {'beats' if len(bt['better']) == 1 else 'beat'} {ref}, with at most "
                     f"a 5% chance that any such claim is false (stepwise test; p = {bt['spa_p']:.3g} that none does).")
        else:
            tail += f" No model is shown to beat {ref} (p = {bt['spa_p']:.2g} that none does)."
    h = s.get("honest")
    if h and s["pick"] != s["best_estimate"] and np.isfinite(h.get("rule_score", np.nan)) \
            and np.isfinite(h.get("lowest_score", np.nan)):
        tail += (f" Choosing this way scores {h['rule_score']:.3g} on {h['mode']}; always taking the lowest "
                 f"backtest loss scores {h['lowest_score']:.3g}.")
    sig = [r for r in s["pairs"] if r["better"]]
    if len(s["pairs"]) > 1:
        tail += (f" Tested one pair at a time, the stricter test, corrected for the number of pairs (Holm), separates "
                 f"{len(sig)} of {len(s['pairs'])} pairs.")
    if st["series"] < 10:
        tail += f" Only {st['series']} series: read the set with care."
    hz = s.get("horizons")
    if hz:
        w = ", ".join(f"{b['steps']}: {b['winner']}" for b in hz["buckets"])
        if hz["recommend"]:
            tail += (f" Choose per horizon ({w}): {100 * hz['gain_rel']:.1f}% better than one model on {hz['mode']} "
                     f"(p = {hz['p_value']:.3f}).")
        elif len({b["winner"] for b in hz["buckets"]}) > 1:
            tail += (f" Different models lead at different horizons ({w}), but choosing per horizon is not a reliable "
                     f"gain on {hz['mode']} (p = {hz['p_value']:.2f}); one model for every horizon is enough.")
    return lead, tail


def combination_frame(forecasts: pd.DataFrame, scores: pd.DataFrame, metric: str, models: list[str],
                      dataset_of: pd.Series, name=COMBINATION, n_boot=300, seed=0) -> pd.DataFrame:
    """The forecast frame with one more column: the mean of the set's members, where the members forecasting a window
    were chosen without that window. Several windows: window w uses the set of windows before it (window 0, with
    nothing before it, the mean of all models). One window: each half of the series uses the set of the other half.
    Quantile columns are averaged too, at the levels every model gives (Vincentization)."""
    from horizoneval.choose import _folds, loss_tensor
    from horizoneval.frame import quantile_columns

    df = forecasts.copy()
    win = df.groupby("unique_id")["cutoff"].rank(method="dense").astype(int).to_numpy() - 1
    code = np.full(len(df), -1)
    sets: list[tuple] = []

    def mark(rows, st):
        if st not in sets:
            sets.append(st)
        code[rows] = sets.index(st)

    for ds, g in scores[scores["model"].isin(models)].groupby("dataset"):
        L, windows, units, ms = loss_tensor(g, metric)
        L = complete(L)
        rows = df["unique_id"].map(dataset_of).to_numpy() == ds
        W, S = L.shape[:2]
        if W >= 2:
            for k, w in enumerate(windows):
                st = tuple(ms) if k == 0 else tuple(mcs(L[:k], ms, ALPHA_SET, n_boot, seed)["set"])
                mark(rows & (win == w), st)
        else:
            series = np.array([u[1] for u in units])
            for sel, ev in _folds(S, seed):
                st = tuple(mcs(L[:, sel], ms, ALPHA_SET, n_boot, seed)["set"])
                mark(rows & df["unique_id"].isin(set(series[ev])).to_numpy(), st)
    if (code < 0).any():
        mark(code < 0, tuple(models))
    levels = set.intersection(*[set(quantile_columns(df, m)) for m in models]) if models else set()
    point = np.full(len(df), np.nan)
    qs = {q: np.full(len(df), np.nan) for q in sorted(levels)}
    for k, mem in enumerate(sets):
        rows = code == k
        point[rows] = df.loc[rows, list(mem)].to_numpy(float).mean(axis=1)
        for q, arr in qs.items():
            cols = [quantile_columns(df, m)[q] for m in mem]
            arr[rows] = df.loc[rows, cols].to_numpy(float).mean(axis=1)
    df[name] = point
    df.attrs["combination_members"] = [list(s) for s in sets]
    for q, v in qs.items():
        df[f"{name}-q-{q:g}"] = v
    return df
