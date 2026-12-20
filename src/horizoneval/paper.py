"""The naive-forecaster benchmark: the paper's results as a built-in benchmark, and its instrument applied to any model.

    horizoneval paper --models my_model --out results/paper-naive

Paper: L. Ma, "Naive forecasters: an operator theory of what a forecast trusts" (code and data in
emptymalei/extrapolation-as-forecasts, paper_naive/). Two parts:

1. Replication. horizoneval's own code reproduces the paper's checkable predictions and compares them with the
   published numbers, each with a stated tolerance:
     P1  only the identity has no memory, no units and survives a log map (Result 1; horizoneval.probes)
     P2  the response of the classics to an added level and line (the canonical form; horizoneval.probes)
     P4  phase blindness: a fixed linear filter scores identically on a series, its surrogate and its reversal; the
         method of analogues does not (Result 4(c); horizoneval.surrogate)
     P9  the horizon law: exact skill per step for ARIMA(1,1,0) and the stationary AR(1) (Result 6; horizoneval.horizon)
     P6  the ladder's calibration case: L at one step, the offset, the exact model never credited (horizoneval.ladder)
2. Diagnostics of the models you name, next to two controls (linear_ar, linear; analogues, nonlinear):
     probes     which symmetries the model has: window, affine, log, and whether it carries a level, a line, a season
     surrogate  phase skill and arrow of time on the paper's maps (logistic, Henon, Gaussian AR(2)) and on Lorenz
     ladder     simple rule / linear / beyond linear with the paper's decision rule, and the horizon law per step, on
                the six synthetic datasets (a run folder, scored by horizoneval.evaluate like every other run)

Outputs: paper.horizoneval.json (everything, plain JSON), replication.csv, probes.csv, surrogate.csv, report.html,
and ladder/ (a normal run folder with result.horizoneval.json and its own report).
"""

import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from horizoneval.result import clean

CONTROLS = ["linear_ar", "analogues"]
SURROGATE_DATA = ["logistic", "henon", "gaussian_ar2", "lorenz"]

# The published numbers (paper_naive/results: t1_identity.csv, t3_canonical.csv, theory_checks.log, laws.log, and
# Section 9 for the calibration case), with the source of each.
PUBLISHED = {
    "P1": {"naive": True, "last_change": False, "drift": False, "mean": False},
    "P2": {"naive": (1.0, 0.0), "last_change": (1.0, 1.0), "drift": (1.0, 1.0), "mean": (1.0, -10.5),
           "seasonal_naive": (1.0, -3.0)},
    "P4_linear": {"logistic": 0.9991, "henon": 0.7261, "gaussian_ar2": 0.2879},
    "P4_analogues": {"logistic": (0.0001, 1.19, 1.22), "henon": (0.0003, 0.95, 0.0037),
                     "gaussian_ar2": (0.366, 0.366, 0.373)},
    "P9": [("ARIMA(1,1,0) phi=0.5", 0.5, h, v) for h, v in ((1, 0.2877), (4, 0.4506), (16, 0.3678), (64, 0.3413),
                                                            (256, 0.3353))]
          + [("ARIMA(1,1,0) phi=0.8", 0.8, h, v) for h, v in ((1, 1.0217), (2, 1.7160), (4, 2.3939), (16, 2.4831),
                                                              (64, 1.9395), (256, 1.8156))],
    "P9_stationary": [("stationary AR(1) phi=0.5", 0.5, 16, 0.6931), ("stationary AR(1) phi=0.8", 0.8, 64, 0.6931)],
}


def _row(pred, check, paper, ours, tol, passed, note=""):
    return {"prediction": pred, "check": check, "paper": paper, "horizoneval": ours, "tolerance": tol,
            "passed": bool(passed), "note": note}


def _classics() -> dict:
    from horizoneval.ladder import classics
    from horizoneval.registry import load

    return {"naive": load("naive"), "last_change": lambda Y, h, p=None: classics(Y, h, 1)["last_change"],
            "drift": load("drift"), "mean": load("mean"), "seasonal_naive": load("seasonal_naive")}


def replicate_identity(rng) -> list[dict]:
    """P1 and P2 with the paper's settings: a random walk of 200 points at h = 4 (T1); n = 64, h = 3 (T3)."""
    from horizoneval.probes import probes, symmetries

    rows = []
    f = _classics()
    Y = np.cumsum(rng.normal(size=(8, 200)), axis=1)
    for name, exp in PUBLISHED["P1"].items():
        s = symmetries(probes(f[name], Y, 4, None))
        ours = bool(s["no_memory"] and s["affine"] == "holds")
        rows.append(_row("P1", f"{name}: no memory (window 1) and no units (affine), Result 1", exp, ours, "exact",
                         ours == exp))
        if name == "naive":
            rows.append(_row("P1", "naive: equivariant under a log map", True, s["log"] == "holds", "exact",
                             s["log"] == "holds"))
        if name == "last_change":
            rows.append(_row("P1", "last_change: unchanged on every window down to 2 values, not 1", 2,
                             s["shortest_window"], "exact", s["shortest_window"] == 2))
    Y = np.cumsum(rng.normal(size=(8, 64)), axis=1)
    for name, (lev, line) in PUBLISHED["P2"].items():
        t = probes(f[name], Y, 3, 12).set_index("setting")
        for pat, exp in (("level", lev), ("line", line)):
            got = float(t.loc[pat, "rho_by_step"][-1])
            rows.append(_row("P2", f"{name}: response ratio to an added {pat} at step 3", exp, got, 1e-9,
                             abs(got - exp) < 1e-9))
    return rows


def _yule_walker(x, p):
    r = np.array([np.mean(x[:len(x) - k] * x[k:]) for k in range(p + 1)])
    return np.linalg.solve(np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)]), r[1:])


def _analogue_error(v, m=3, k=5):
    """The paper's protocol: delay vectors of m lags from the first half, one-step forecasts of the second half by
    the mean of what followed the k nearest; MSE over the variance."""
    from numpy.lib.stride_tricks import sliding_window_view

    half = len(v) // 2
    tr, te = v[:half], v[half:]
    X, y = sliding_window_view(tr[:-1], m), tr[m:]
    Q, target = sliding_window_view(te[:-1], m), te[m:]
    d = ((Q[:, None, :] - X[None]) ** 2).sum(axis=2)
    near = np.argpartition(d, k - 1, axis=1)[:, :k]
    return float(np.mean((target - y[near].mean(axis=1)) ** 2) / np.var(v))


def replicate_phase(rng, n=4096) -> list[dict]:
    """P4 on 4096 points of each map: one Yule-Walker AR(6) fixed on the data, its circular MSE on the data, a
    phase-randomized surrogate and the reversal; the method of analogues on the same three."""
    from horizoneval.data.synthetic import MAPS
    from horizoneval.surrogate import _randomize, circular_mse

    rows = []
    for name, (gen, _) in MAPS.items():
        x = gen(n, 1, rng)[0]
        x = x - x.mean()
        variants = {"data": x, "surrogate": _randomize(x[None], rng)[0], "reversed": x[::-1].copy()}
        w = _yule_walker(x, 6)
        lin = {k: circular_mse(w, v) / np.var(v) for k, v in variants.items()}
        spread = max(lin.values()) - min(lin.values())
        rows.append(_row("P4", f"{name}: fixed linear filter scores the same on data, surrogate and reversal "
                         "(largest difference, MSE / variance)", 0.0, spread, 1e-9, spread < 1e-9))
        exp = PUBLISHED["P4_linear"][name]
        rows.append(_row("P4", f"{name}: linear MSE / variance", exp, lin["data"], 0.03, abs(lin["data"] - exp) < 0.03,
                         "a sample property: our draw of the map, not the paper's"))
        an = {k: _analogue_error(v) for k, v in variants.items()}
        pd_, ps, pr = PUBLISHED["P4_analogues"][name]
        if name == "gaussian_ar2":
            ok = an["data"] > lin["data"] and max(an.values()) - min(an.values()) < 0.1
            rows.append(_row("P4", "gaussian_ar2: analogues no better than the linear filter, alike on all three "
                             "(no phase skill to find)", f"{pd_} / {ps} / {pr}",
                             f"{an['data']:.3f} / {an['surrogate']:.3f} / {an['reversed']:.3f}", "qualitative", ok))
        else:
            ok = an["data"] < 0.01 and an["surrogate"] > 0.5
            rows.append(_row("P4", f"{name}: analogues near 0 on the data and near 1 on the surrogate (MSE / "
                             "variance)", f"{pd_} / {ps}", f"{an['data']:.4f} / {an['surrogate']:.3f}", "qualitative",
                             ok))
            rev_ok = an["reversed"] < 0.05 if name == "henon" else an["reversed"] > 0.5
            rows.append(_row("P4", f"{name}: analogues on the reversal ("
                             + ("invertible map: stays predictable" if name == "henon" else
                                "two-to-one map: unpredictable") + ")", pr, round(an["reversed"], 4), "qualitative",
                             rev_ok))
    return rows


def replicate_horizon() -> list[dict]:
    """P9 / Result 6: horizoneval.horizon.law from the impulse response against the paper's exact formulas."""
    from horizoneval.horizon import law

    rows = []
    for case, phi, h, v in PUBLISHED["P9"]:
        lw = law(phi ** np.arange(4000), h)
        got = h * float(lw["skill"][-1])
        rows.append(_row("P9", f"{case}: h x skill at h = {h}", v, got, 5e-4, abs(got - v) < 5e-4))
    for phi in (0.5, 0.8):
        lw = law(phi ** np.arange(4000), 4)
        rows.append(_row("P9", f"ARIMA(1,1,0) phi={phi}: limit of h x skill, phi^2 / (1 - phi^2)",
                         phi ** 2 / (1 - phi ** 2), lw["limit"], 1e-9, abs(lw["limit"] - phi ** 2 / (1 - phi ** 2)) < 1e-9))
    for case, phi, h, v in PUBLISHED["P9_stationary"]:
        psi = np.diff(np.concatenate([[0.0], phi ** np.arange(4000)]))  # changes of a stationary AR(1)
        got = float(law(psi, h)["skill"][-1])
        rows.append(_row("P9", f"{case}: skill at h = {h} (tends to log 2)", v, got, 5e-4, abs(got - v) < 5e-4))
    return rows


def replicate_calibration(seeds) -> tuple[list[dict], dict]:
    """P6: the ladder on the paper's one case with a known optimum (horizoneval.ladder.calibrate)."""
    from horizoneval.ladder import PAPER, calibrate

    _, s = calibrate(seeds=seeds)
    m, se = s["mean"], s["se"]
    rows = [_row("P6", "L at step 1 on AR(1) differences (population 0.288)", f"{PAPER['L_h1_paper']} "
                 f"(se {PAPER['L_h1_paper_se']})", m["L_1"], "2 se",
                 abs(m["L_1"] - PAPER["L_h1_population"]) < 2 * max(se["L_1"], PAPER["L_h1_paper_se"] / 2))]
    for g, v in PAPER["offset_paper"].items():
        rows.append(_row("P6", f"offset of the exact model beyond the fitted linear rung, steps {g}", v, m[f"offset_{g}"],
                         "2 se + 0.02", abs(m[f"offset_{g}"] - v) < 2 * se[f"offset_{g}"] + 0.02))
    rows.append(_row("P6", f"exact model credited beyond linear (of {seeds} seeds)", 0, s["credited_beyond_linear"],
                     "exact", s["credited_beyond_linear"] == 0))
    return rows, s


# --------------------------------------------------------------------------------------------------------------------
# Diagnostics of models
# --------------------------------------------------------------------------------------------------------------------


def diagnose_probes(models: dict, rng, N=20, n=256, h=12) -> tuple[pd.DataFrame, dict]:
    from horizoneval.data import load_dataset
    from horizoneval.probes import probes, symmetries

    ds = load_dataset("synthetic:seasonal_trend", N, n, rng)
    tables, summary = [], {}
    for name, f in models.items():
        t = probes(f, ds.Y, h, ds.period)
        tables.append(t.assign(model=name))
        summary[name] = symmetries(t)
    return pd.concat(tables, ignore_index=True), summary


def diagnose_surrogate(models: dict, rng, N=30, h=4, windows=8, n_surrogates=4, seed=0) -> pd.DataFrame:
    from horizoneval.data import load_dataset
    from horizoneval.surrogate import surrogate_test

    out = []
    for d in SURROGATE_DATA:
        ds = load_dataset(f"synthetic:{d}", N, 512 + windows * h, rng)
        out.append(surrogate_test(models, ds.Y, h, ds.period, windows, n_surrogates, seed).assign(dataset=d))
    return pd.concat(out, ignore_index=True)


def narrate_model(name, sym, sur, lad_doc) -> str:
    parts = []
    what = {"affine": "a change of units", "log": "a log map"}
    for verdict, word in (("holds", "unchanged under "), ("approximately", "nearly unchanged under ")):
        held = [what[k] for k in what if sym[k] == verdict]
        if held:
            parts.append(word + " and ".join(held))
    if sym["affine"] == "no":
        parts.append("changes with the units of the data")
    for verdict, word in (("holds", "carries an added {} into the future"),
                          ("approximately", "nearly carries an added {}"), ("no", "does not carry an added {}")):
        pats = [k for k, v in sym["passes"].items() if v == verdict]
        if pats:
            parts.append(word.format(" or ".join(pats)))
    s = sur[sur["model"] == name]
    ph = list(s.loc[s["verdict"] == "phase skill", "dataset"])
    parts.append(("uses structure a linear model cannot see on " + ", ".join(ph)) if ph else
                 "shows no skill beyond the spectrum on the maps")
    if lad_doc:
        cred = [ds.split(":")[-1] for ds, v in lad_doc["credited"].items() if v.get(name) == "beyond linear"]
        if cred:
            parts.append("credited beyond linear on " + ", ".join(cred))
        wrong = [f["dataset"].split(":")[-1] for f in lad_doc["flags"]
                 if f["flag"] == "horizon_wrong_symmetry" and f["values"].get("model") == name]
        if wrong:
            parts.append("worse than repeating the last value far ahead on " + ", ".join(wrong)
                         + " (it assumes a pattern those series do not have)")
    return f"{name}: " + "; ".join(parts) + "."


def run(models=(), out="results/paper-naive", quick=False, seed=0, ladder=True) -> dict:
    """The whole benchmark. quick: fewer calibration seeds and series (a smoke test, not a result to cite)."""
    from horizoneval.benchmark import run as run_benchmark
    from horizoneval.registry import load

    t0 = time.time()
    rng = np.random.default_rng(seed)
    names = list(dict.fromkeys([*CONTROLS, *models]))
    loaded = {m: load(m) for m in names}
    print("replicating the paper's predictions ...")
    rep = replicate_identity(rng) + replicate_phase(rng) + replicate_horizon()
    cal_rows, cal = replicate_calibration(4 if quick else 12)
    rep = pd.DataFrame(rep + cal_rows)
    print(f"  {int(rep['passed'].sum())} of {len(rep)} checks agree with the paper")
    print("probing symmetries ...")
    probe_t, sym = diagnose_probes(loaded, rng)
    print("surrogate test ...")
    sur = diagnose_surrogate({m: f for m, f in loaded.items() if m != "linear_ar"}, rng, N=12 if quick else 30,
                             seed=seed)
    lad_doc, lad_dir = None, None
    if ladder:
        print("skill ladder and horizon law on the synthetic datasets ...")
        lad_dir = Path(out) / "ladder" if out else None
        run_benchmark(names, ["synthetic"], h=12, windows=5, context=600, n_series=12 if quick else 30, seed=seed,
                      out=lad_dir, ladder=True)
        if lad_dir:
            lad_doc = json.loads((lad_dir / "ladder.json").read_text())
    doc = {"horizoneval_paper": "1.0", "paper": "Ma, Naive forecasters: an operator theory of what a forecast trusts",
           "code": "https://github.com/emptymalei/extrapolation-as-forecasts/tree/main/paper_naive",
           "quick": quick, "seed": seed, "models": names, "controls": CONTROLS,
           "replication": {"passed": int(rep["passed"].sum()), "checks": len(rep), "rows": rep, "calibration": cal},
           "symmetries": sym, "probes": probe_t, "surrogate": sur,
           "ladder": {"run": "ladder", "credited": lad_doc["credited"], "flags": [
               f for f in lad_doc["flags"] if f["flag"].startswith("horizon") or f["flag"] == "check_horizon"]}
           if lad_doc else None,
           "text": [narrate_model(m, sym[m], sur, lad_doc) for m in names]}
    doc = clean(doc)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        rep.to_csv(out / "replication.csv", index=False)
        probe_t.to_csv(out / "probes.csv", index=False)
        sur.to_csv(out / "surrogate.csv", index=False)
        (out / "paper.horizoneval.json").write_text(json.dumps(doc, indent=2) + "\n")
        (out / "report.html").write_text(report(doc))
    print(f"done in {time.time() - t0:.0f}s" + (f"; results in {out}/" if out else ""))
    return doc


def report(doc: dict) -> str:
    from horizoneval.report import CSS, _table

    rep = pd.DataFrame(doc["replication"]["rows"])
    good = {"passed": lambda v: "good" if v else "bad"}
    sym = pd.DataFrame([{"model": m, "no memory": s["no_memory"], "shortest window": s["shortest_window"],
                         "affine": s["affine"], "log": s["log"], **{f"carries {k}": v for k, v in s["passes"].items()}}
                        for m, s in doc["symmetries"].items()])
    sur = pd.DataFrame(doc["surrogate"])[["dataset", "model", "surrogate", "skill_data", "skill_surrogate",
                                         "skill_reversed", "phase_skill", "phase_skill_se", "verdict", "arrow",
                                         "arrow_verdict"]]
    lad = ""
    if doc.get("ladder"):
        cred = pd.DataFrame(doc["ladder"]["credited"]).T.reset_index(names="dataset")
        flags = pd.DataFrame([{"dataset": f["dataset"], "flag": f["flag"], "message": f["message"]}
                              for f in doc["ladder"]["flags"]])
        lad = (f"<h2>Skill ladder and horizon law</h2><p class=muted>Verdicts of the paper's decision rule on the six "
               f"synthetic datasets. The full run, with every rung and the skill per step, is in "
               f"<a href='ladder/report.html'>ladder/report.html</a>.</p>{_table(cred)}"
               + (f"<h3>Horizon law</h3>{_table(flags)}" if len(flags) else ""))
    text = "".join(f"<li>{html.escape(t)}</li>" for t in doc["text"])
    r = doc["replication"]
    return (f"<!doctype html><html><head><meta charset=utf-8><title>Naive-forecaster benchmark</title>"
            f"<style>{CSS}</style></head><body><h1>Naive-forecaster benchmark</h1>"
            f"<p class=muted>{html.escape(doc['paper'])}; code: <a href='{doc['code']}'>{doc['code']}</a>"
            f"{' (quick run: not a result to cite)' if doc['quick'] else ''}</p>"
            f"<h2>In plain words</h2><ul>{text}</ul>"
            f"<h2>Replication: {r['passed']} of {r['checks']} checks agree with the paper</h2>{_table(rep, good)}"
            f"<h2>Symmetries (equivariance probes)</h2><p class=muted>holds: exact; approximately: within 5% of the "
            f"identity's error; no: broken. Probed on seasonal series with a trend.</p>{_table(sym)}"
            f"<h2>Surrogate test (phase blindness)</h2><p class=muted>Skill over repeating the last value, in nats, on "
            f"the data, on phase-randomized surrogates and on the time-reversed series. Phase skill is read against "
            f"the linear null (linear_ar).</p>{_table(sur)}{lad}</body></html>")
