"""Systematic model selection: simulations with a known answer, exact small cases, and end-to-end behaviour."""

import numpy as np
import pandas as pd

from horizoneval import evaluate, selection, verify
from horizoneval.result import RESULT_VERSION, to_result
from horizoneval.stats import two_way_p

from test_choose import oracle_frames
from test_frame import PERIOD, nixtla_frames


# ---- simulations with a known answer -------------------------------------------------------------------------------

def test_the_set_keeps_equally_good_models_about_90_percent_of_the_time():
    for kw in (dict(W=1), dict(W=3), dict(W=10, shock=0.2)):  # shock: a bad cutoff for one model, shared by all series
        r = verify.mcs_coverage(n_sims=150, **kw)
        assert r["keeps_all"] >= 0.82, (kw, r)


def test_the_set_shrinks_to_the_best_model_when_it_really_is_better():
    r = verify.mcs_coverage(n_sims=100, W=3, gap=0.3)
    assert r["contains_best"] >= 0.95 and r["mean_size"] <= 2.0, r
    r = verify.mcs_coverage(n_sims=100, W=10, gap=0.1)
    assert r["contains_best"] >= 0.95 and r["mean_size"] <= 1.5, r


def test_holm_keeps_the_chance_of_any_false_winner_near_5_percent():
    assert verify.holm_fwer(n_sims=200) <= 0.08
    assert verify.holm_fwer(n_sims=200, W=5, shock=0.3) <= 0.08


def test_per_horizon_choice_is_recommended_only_when_it_helps():
    assert verify.horizons(n_sims=100, effect=0.0) <= 0.1
    assert verify.horizons(n_sims=50, effect=0.3) >= 0.9


# ---- exact small cases ---------------------------------------------------------------------------------------------

def test_holm_adjusts_like_the_textbook():
    assert np.allclose(selection.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert np.allclose(selection.holm(np.array([0.2, 0.9, 0.01])), [0.4, 0.9, 0.03])


def test_pair_standard_errors_match_the_robust_paired_test():
    rng = np.random.default_rng(0)
    L = verify.draw(rng, 4, 30, [0.0, 0.1, 0.2])
    d, sd, df = selection.pair_variance(L)
    from scipy import stats

    for i, j in [(0, 1), (0, 2), (1, 2)]:
        mu, p, df2 = two_way_p(L[:, :, i] - L[:, :, j])
        assert np.isclose(d[i, j], mu) and df == df2
        assert np.isclose(2 * stats.t.sf(abs(d[i, j] / sd[i, j]), df), p)


def test_the_pick_is_the_lowest_loss_unless_you_ask_for_the_simplest_or_your_order():
    mean = {"naive": 1.1, "big_model": 1.0, "other": 1.05}
    assert selection.pick(["big_model", "naive"], mean) == ("big_model", "lowest loss")
    assert selection.pick(["big_model", "naive"], mean, prefer="simplest") == ("naive", "simplest")
    assert selection.pick(["big_model", "other"], mean, prefer="simplest") == ("big_model", "lowest loss")
    assert selection.pick(["big_model", "other", "naive"], mean, prefer=["other", "naive"]) == ("other", "your preference")


# ---- end to end ----------------------------------------------------------------------------------------------------

def test_a_clearly_better_model_is_the_only_one_kept():
    fc, train = oracle_frames(noise=(0.1, 1.0, 1.0))
    ev = evaluate(fc, train, period=PERIOD, reference=None, combine=False)
    s = ev.decision["selection"]["data"]
    assert s["set"]["set"] == ["good"] and s["pick"] == "good"
    assert ev.decision["text"][0].startswith("data: Choose good. It is the only model the data cannot rule out")


def test_the_mean_of_equally_good_forecasts_beats_each_of_them():
    fc, train = oracle_frames(noise=(1.0, 1.0, 1.0))
    ev = evaluate(fc, train, period=PERIOD, reference=None)
    s = ev.decision["selection"]["data"]
    assert s["pick"] == "combination" and s["set"]["set"] == ["combination"]
    assert ev.config["combination"]["name"] == "combination"


def test_the_combination_never_looks_at_the_window_it_forecasts():
    fc, train = oracle_frames(noise=(0.3, 1.0, 1.0))
    last = fc["cutoff"] == fc["cutoff"].max()
    a = evaluate(fc, train, period=PERIOD, reference=None).scores
    changed = fc.copy()
    changed.loc[last, "good"] += 5.0  # wreck the best model on the last window only
    b = evaluate(changed, train, period=PERIOD, reference=None).scores
    early = lambda s: s[(s["model"] == "combination") & (s["window"] < s["window"].max())].sort_values(
        ["series", "window"])["mase"].to_numpy()
    assert np.allclose(early(a), early(b))  # earlier windows: members chosen without the last window
    late = lambda s: s[(s["model"] == "combination") & (s["window"] == s["window"].max())]["mase"].mean()
    assert late(b) > late(a)  # the last window's members were chosen before it, so they include the wrecked model


def test_choosing_per_horizon_is_recommended_when_models_lead_at_different_horizons():
    fc, train = oracle_frames(noise=(1.0, 1.0, 1.0), n_series=60)
    rng = np.random.default_rng(7)
    step = fc.groupby(["unique_id", "cutoff"]).cumcount().to_numpy()
    h = step.max() + 1
    short = step < h / 2
    fc["early"] = fc["y"] + rng.normal(0, 1, len(fc)) * np.where(short, 0.1, 2.0)
    fc["late"] = fc["y"] + rng.normal(0, 1, len(fc)) * np.where(short, 2.0, 0.1)
    ev = evaluate(fc[["unique_id", "ds", "cutoff", "y", "early", "late"]], train, period=PERIOD, reference=None,
                  combine=False)
    hz = ev.decision["selection"]["data"]["horizons"]
    assert hz["buckets"][0]["winner"] == "early" and hz["buckets"][-1]["winner"] == "late"
    assert hz["recommend"] and "Choose per horizon" in ev.decision["text"][0]


def test_your_order_of_preference_decides_inside_the_set():
    fc, train = nixtla_frames()
    ev = evaluate(fc, train, period=PERIOD, reference="Naive", prefer=["combination", "SeasonalNaive"])
    s = ev.decision["selection"]["data"]
    assert s["rule"] == "your preference" and s["pick"] in s["set"]["set"]


def test_the_result_carries_the_selection():
    fc, train = nixtla_frames()
    ev = evaluate(fc, train, period=PERIOD, reference="Naive")
    doc = to_result(ev)
    assert doc["horizoneval_result"] == RESULT_VERSION == "1.1"
    c = doc["choice"]["data"]
    assert c["model"] == c["selection"]["pick"] and set(c["selection"]["set"]) <= set(c["selection"]["mean"])
    assert all({"a", "b", "p_holm", "better"} <= set(r) for r in c["selection"]["pairs"])
    try:
        from horizoneval.result import validate

        validate(doc)
    except ImportError:
        pass


# ---- which models beat the baseline; practical equivalence ----------------------------------------------------------

def test_no_false_claims_of_beating_the_baseline_and_a_better_model_is_found():
    assert verify.beats_reference(n_sims=200)["any_false_claim"] <= 0.08
    r = verify.beats_reference(n_sims=100, gap=0.3, W=10)
    assert r["any_false_claim"] <= 0.12 and r["found"] >= 0.95, r  # measured about 0.10: see docs/explain/choosing.md


def test_simplest_means_shown_to_be_practically_as_good_not_merely_not_ruled_out():
    assert verify.equivalence(n_sims=60, gap=0.05) <= 0.05  # 5% worse with a 2% tolerance: never picked as simplest
    assert verify.equivalence(n_sims=60, gap=0.0, S=400, tolerance=0.05) >= 0.75  # equally good: picked


def test_the_verdict_says_which_models_beat_the_reference():
    fc, train = oracle_frames(noise=(0.3, 1.0, 3.0))
    ev = evaluate(fc, train, period=PERIOD, reference="bad2", combine=False)
    b = ev.decision["selection"]["data"]["beats_reference"]
    assert {"good", "bad1"} <= set(b["better"]) and b["spa_p"] < 0.05
    assert "beat bad2" in ev.decision["text"][0]
