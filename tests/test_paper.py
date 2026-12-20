"""The naive-forecaster benchmark: probes, surrogate test and horizon law on cases whose answer the paper gives."""

import numpy as np
import pandas as pd

from horizoneval import evaluate
from horizoneval.data import load_dataset
from horizoneval.horizon import fit, law
from horizoneval.ladder import _case
from horizoneval.paper import replicate_horizon, replicate_identity, replicate_phase
from horizoneval.probes import probes, symmetries
from horizoneval.registry import load
from horizoneval.result import to_result, validate
from horizoneval.surrogate import _randomize, phase_surrogate, surrogate_test


def _all_pass(rows):
    bad = [r for r in rows if not r["passed"]]
    assert not bad, bad


def test_identity_symmetries_and_pass_through_match_the_paper():
    """P1: only the identity has no memory, no units and survives a log map; P2: the classics' response ratios."""
    _all_pass(replicate_identity(np.random.default_rng(0)))


def test_probes_read_the_symmetry_a_model_has():
    Y = np.cumsum(np.random.default_rng(1).normal(size=(6, 120)), axis=1)
    s = symmetries(probes(load("seasonal_naive"), Y, 12, 12))
    assert s["passes"]["season"] == "holds" and s["passes"]["line"] == "no" and s["shortest_window"] == 32
    s = symmetries(probes(load("drift"), Y, 6))
    assert s["passes"] == {"level": "holds", "line": "holds"} and not s["no_memory"]


def test_phase_blindness_and_the_horizon_law_replicate():
    _all_pass(replicate_phase(np.random.default_rng(0), n=2048))
    _all_pass(replicate_horizon())


def test_surrogates_keep_the_periodogram():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(3, 257)).cumsum(axis=1)
    S = _randomize(Y, rng)
    assert np.allclose(np.abs(np.fft.rfft(S, axis=1)), np.abs(np.fft.rfft(Y, axis=1)))
    D = phase_surrogate(Y, rng, "diff")
    assert np.allclose(D[:, [0, -1]], Y[:, [0, -1]])  # end-corrected: same first and last value
    assert np.allclose(np.abs(np.fft.rfft(np.diff(D), axis=1)), np.abs(np.fft.rfft(np.diff(Y), axis=1)))


def test_the_surrogate_test_credits_phase_skill_only_where_it_exists():
    models = {"analogues": load("analogues"), "drift": load("drift")}
    for name, expected in (("logistic", "phase skill"), ("gaussian_ar2", "none shown")):
        ds = load_dataset(f"synthetic:{name}", 20, 512 + 32, np.random.default_rng(3))
        t = surrogate_test(models, ds.Y, 4, None).set_index("model")
        assert t.loc["linear_ar", "verdict"] == "linear null"
        assert t.loc["analogues", "verdict"] == expected, (name, t)
        assert t.loc["drift", "verdict"] == "none shown"
    assert t.loc["linear_ar", "surrogate"] == "level"  # a stationary series gets the plain surrogate


def test_the_law_from_a_fitted_history():
    rng = np.random.default_rng(4)
    from horizoneval.data.synthetic import ar_differences, gaussian_ar2

    f = fit(ar_differences(1024, 40, rng, phi=0.5), 16)
    exact = law(0.5 ** np.arange(4000), 16)["skill"]
    assert f["regime"] == "integrated" and abs(f["limit"] - 1 / 3) < 0.1 and not f["drift"]
    assert np.abs(f["expected"] - exact).max() < 0.05
    assert fit(gaussian_ar2(1024, 20, rng), 8)["regime"] == "stationary"
    drifting = np.cumsum(rng.normal(1.0, 1.0, size=(20, 600)), axis=1)
    assert fit(drifting, 12)["drift"]


def test_the_ladder_carries_the_horizon_law_and_flags_a_wrong_symmetry():
    """Analogues assume the series returns to values it has seen: on a random walk that is a wrong symmetry, and it
    is worse than repeating the last value far out."""
    H, W = 12, 6
    Y = np.cumsum(np.random.default_rng(5).normal(size=(20, 512 + 24 * H + W * H)), axis=1)
    an = load("analogues")
    fc, tr, meta = _case(Y, {"Analogues": lambda X, h: an(X, h)}, H, W, "rw")
    ev = evaluate(fc, tr, series=meta, reference=None, decide=False, ladder=True)
    hz = ev.ladder["horizon"]
    assert set(hz["model"]) == {"ladder_classic", "ladder_linear", "Analogues"} and hz["step"].max() == H
    law_fit = ev.ladder["datasets"]["rw"]["horizon_law"]
    assert law_fit["regime"] == "integrated" and len(law_fit["expected"]) == H
    flags = {f["flag"]: f for f in ev.ladder["flags"]}
    assert flags["horizon_wrong_symmetry"]["values"]["model"] == "Analogues"
    assert flags["check_horizon"]["values"]["agrees"]
    doc = to_result(ev)
    validate(doc)
    assert pd.DataFrame(doc["ladder"]["horizon"])["h_times_skill"].notna().all()
