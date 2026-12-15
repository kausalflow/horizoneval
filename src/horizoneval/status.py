"""Whether a result may be acted on, as fields a program cannot skip past.

A person reading "mean and damped_drift are not significantly different" slows down; an AI assistant reading the
same sentence inside a confident verdict often does not. So every caveat that should stop or slow a decision is also
a field of the result:

    status.level          "ok": act on the choice; "caution": the choice is a best guess, say why; "do_not_use":
                          the scores mislead (look-ahead, the truth disagrees with the history, ...)
    status.act_on_choice  true only when level is "ok"
    status.reasons        one record per caveat: code, severity ("stop" or "caution"), dataset, message, and the
                          models concerned
    status.datasets       per dataset: verified (the winner's lead survived a calibrated test) and tied_with (the
                          models the data cannot rule out besides the choice)

It is computed from the result document alone (`status(doc)`), so it is the same wherever the result is read.
"""

P_BEST_SURE = 0.8      # below this, the choice is called uncertain
OPTIMISM = 0.05        # a backtest more than 5% better than the honest score is called optimistic

CODES = {
    "check": "a pre-flight check found a problem with the forecasts or the history",
    "models_not_scored": "some models could not be scored and are missing from the comparison",
    "single_model": "only one model was compared, so there is no choice to make",
    "lead_not_verified": "the chosen model's lead over the runner-up did not survive a calibrated test",
    "tied": "the data cannot rule out other models: they may be as good as the choice",
    "uncertain_best": "the chosen model is the best in fewer than 80% of resamples of the series",
    "optimistic_backtest": "the chosen model scores clearly worse on data it was not chosen on",
    "not_shown_better_than_reference": "the choice is not shown to beat the reference model",
    "few_series": "few series: differences between models are rarely significant",
    "ladder": "the skill ladder raised a warning",
}


def _reason(code, severity, message, dataset=None, models=None):
    return {"code": code, "severity": severity, "dataset": dataset, "models": models or [], "message": message}


def status(doc: dict) -> dict:
    reasons, per = [], {}
    for c in doc.get("checks") or []:
        models = [m.strip() for m in (c.get("model") or "").split(",") if m.strip()]
        if c.get("severity") == "error" and c["check"] != "missing_forecasts":  # missing: see models_not_scored
            reasons.append(_reason(f"check.{c['check']}", "stop", c["message"], models=models))
        elif c.get("severity") == "warning":
            reasons.append(_reason(f"check.{c['check']}", "caution", c["message"], models=models))
        elif c["check"] == "few_series":
            reasons.append(_reason("few_series", "caution", c["message"]))
    if doc.get("failures"):
        reasons.append(_reason("models_not_scored", "caution", "not scored: " + "; ".join(
            f"{m} ({why})" for m, why in doc["failures"].items()), models=sorted(doc["failures"])))
    reference = (doc.get("run") or {}).get("reference")
    for ds, c in (doc.get("choice") or {}).items():
        m, claim, sel = c.get("model"), c.get("claim"), c.get("selection") or {}
        tied = [x for x in sel.get("set") or [] if x != m]
        verified = bool(claim and claim.get("verified"))
        per[ds] = {"model": m, "verified": verified, "tied_with": tied}
        if claim is None:
            reasons.append(_reason("single_model", "caution", f"{ds}: only {m} was compared", ds, [m]))
            continue
        if not verified:
            why = ("they give identical forecasts" if claim.get("identical") else
                   f"p = {claim['p_robust']:.2g}" if claim.get("p_robust") is not None else "not tested")
            reasons.append(_reason("lead_not_verified", "caution", f"{ds}: {m}'s lead over {claim.get('than')} is "
                                   f"not verified ({why}); treat them as equally good", ds, [m, claim.get("than")]))
        if tied:
            reasons.append(_reason("tied", "caution", f"{ds}: the data cannot rule out {', '.join(tied)} besides {m}",
                                   ds, [m, *tied]))
        if c.get("p_best") is not None and c["p_best"] < P_BEST_SURE:
            reasons.append(_reason("uncertain_best", "caution", f"{ds}: {m} is the best in {c['p_best']:.0%} of "
                                   "resamples of the series", ds, [m]))
        wc = c.get("winners_curse") or {}
        if wc.get("optimism_rel") is not None and wc["optimism_rel"] > OPTIMISM:
            reasons.append(_reason("optimistic_backtest", "caution", f"{ds}: choosing this way scores "
                                   f"{wc['optimism_rel']:.0%} worse on data it was not chosen on", ds, [m]))
        bt = sel.get("beats_reference")
        if bt and reference and m != reference and m not in (bt.get("better") or []):
            reasons.append(_reason("not_shown_better_than_reference", "caution", f"{ds}: {m} is not shown to beat "
                                   f"the reference {reference}", ds, [m, reference]))
    for f in (doc.get("ladder") or {}).get("flags") or []:
        if f.get("severity") in ("warning", "error"):
            reasons.append(_reason("ladder", "caution", f"{f['dataset']}: {f['message']}", f["dataset"]))
    level = ("do_not_use" if any(r["severity"] == "stop" for r in reasons)
             else "caution" if reasons else "ok")
    return {"level": level, "act_on_choice": level == "ok", "reasons": reasons, "datasets": per}


def blocking(doc: dict) -> list[dict]:
    """The reasons that make a result unusable (severity 'stop')."""
    return [r for r in (doc.get("status") or status(doc))["reasons"] if r["severity"] == "stop"]
