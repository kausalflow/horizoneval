"""Every scoring run, recorded, so a choice found after many tries can be seen as one.

An assistant (or a person) can score the same series again and again with another horizon, metric, reference or set
of models until a favourite wins. Each try is honest on its own; the last one is not, because it was picked. So each
run folder written by `Evaluation.write` adds a line to `runs.horizoneval.jsonl` next to it (in the parent folder),
and gets `attempts.horizoneval.json`: every earlier run on the same series (same `series_sha256_16`) with its
settings and its choice. `explain` turns that into a caveat when the settings or the choice changed between tries.

The result document itself stays a function of the inputs only; the ledger lives beside it.
"""

import json
import time
from pathlib import Path

LEDGER = "runs.horizoneval.jsonl"
ATTEMPTS = "attempts.horizoneval.json"
MANY = 3  # this many runs on the same series with different settings is "many tries"


def _entry(doc: dict, run: Path) -> dict:
    r = doc.get("run") or {}
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": run.name, "series": r.get("series_sha256_16"),
            "settings": r.get("settings_sha256_16"), "decide_by": r.get("decide_by"), "reference": r.get("reference"),
            "h": r.get("h"), "windows": r.get("windows"), "models": r.get("models"),
            "choice": {ds: c.get("model") for ds, c in (doc.get("choice") or {}).items()}}


def read(folder: Path) -> list[dict]:
    p = Path(folder) / LEDGER
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def record(doc: dict, run: Path) -> dict:
    """Append this run to the ledger beside it and return its attempts (also written into the run folder)."""
    run = Path(run)
    e = _entry(doc, run)
    with open(run.parent / LEDGER, "a") as f:
        f.write(json.dumps(e, sort_keys=True) + "\n")
    same = [x for x in read(run.parent) if x.get("series") == e["series"] and x.get("series")]
    att = summarize(same)
    (run / ATTEMPTS).write_text(json.dumps(att, indent=2) + "\n")
    return att


def summarize(runs: list[dict]) -> dict:
    settings = list(dict.fromkeys(r.get("settings") for r in runs))
    choices = {}
    for r in runs:
        for ds, m in (r.get("choice") or {}).items():
            choices.setdefault(ds, [])
            if m not in choices[ds]:
                choices[ds].append(m)
    changed = {ds: ms for ds, ms in choices.items() if len(ms) > 1}
    many = len(settings) >= MANY or bool(changed and len(runs) > 1)
    msg = None
    if many:
        msg = (f"this run is try {len(runs)} on the same series ({len(settings)} different settings)"
               + (f"; the choice changed between tries ({'; '.join(f'{ds}: ' + ', '.join(ms) for ds, ms in changed.items())})"
                  if changed else "")
               + ". A choice found after many tries is more likely to be luck: report every try, or fix the settings "
                 "before looking at the scores")
    return {"runs": len(runs), "settings": len(settings), "choice_changed": changed, "many_tries": many,
            "message": msg, "history": runs}


def load(run: Path) -> dict | None:
    p = Path(run) / ATTEMPTS
    return json.loads(p.read_text()) if p.exists() else None
