"""The tools horizoneval offers to people, scripts and AI assistants: one registry, every front door built from it.

Each tool is a function of JSON arguments returning a JSON document, with a JSON Schema for its input. The command
line (`--json`), the MCP server (`horizoneval-mcp`), the Agent Skill and function-calling definitions
(`definitions()`) are thin adapters over `call`, so they cannot drift apart: tests/test_tools.py checks that every
path returns byte-identical results.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from horizoneval.result import CHECKS_VERSION, dumps, to_result

MAX_ROWS = int(os.environ.get("HORIZONEVAL_MAX_ROWS", "2000000"))  # larger frames need max_rows (minutes to hours)
PATH_ARGS = ("forecasts", "train", "series", "out", "run", "run_a", "run_b")


class Refused(ValueError):
    """A tool call that would give a misleading or unbounded answer; the message says how to proceed."""


def _rows(path) -> int:
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(p).metadata.num_rows
    with open(p, "rb") as f:
        return max(sum(1 for _ in f) - 1, 0)


def _sized(path, max_rows):
    n = _rows(path)
    limit = MAX_ROWS if max_rows is None else max_rows
    if n > limit:
        raise Refused(f"{path} has {n:,} rows, over the limit of {limit:,}: scoring it can take a long time. Score a "
                      f"sample of series first, or pass max_rows={n} to score it all")
    return path


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., dict]
    read_only: bool = True  # writes nothing (score writes a run folder only when given `out`)
    annotations: dict = field(default_factory=dict)


def _score(forecasts, train=None, series=None, period=None, dataset="data", reference=None, cost=None, segment=None,
           smape_zero="zero", ladder=False, prefer=None, combine=None, tolerance=None, out=None, strict=True,
           max_rows=None):
    from horizoneval.evaluate import evaluate
    from horizoneval.frame import read
    from horizoneval.status import blocking

    _sized(forecasts, max_rows)
    ev = evaluate(read(forecasts), read(train) if train else None, series=read(series) if series else None,
                  period=period, dataset=dataset, reference=reference, cost=cost, segment=segment,
                  smape_zero=smape_zero, ladder=ladder, prefer=prefer, tolerance=tolerance,
                  combine=True if combine is None else combine,
                  config={"source": {"forecasts": forecasts, "train": train}})
    doc = to_result(ev)
    stop = blocking(doc)
    if strict and stop:
        raise Refused("these scores would mislead, so nothing was scored or written: " + " | ".join(
            r["message"] for r in stop) + ". Fix the inputs (or the arguments); pass strict=false only to look at "
            "misleading scores on purpose (the result then says status.level = do_not_use)")
    if out:
        ev.write(out)
    return doc


def _check(forecasts, train=None, period=None, max_rows=None):
    from horizoneval.checks import preflight, summary
    from horizoneval.frame import read

    _sized(forecasts, max_rows)
    found = preflight(read(forecasts), read(train) if train else None, period=period, period_stated=period is not None)
    return {"horizoneval_checks": CHECKS_VERSION, "summary": summary(found), "checks": found,
            "ok": not any(c["severity"] == "error" for c in found)}


def _diff(run_a, run_b):
    from horizoneval.settings import diff

    return diff(run_a, run_b)


def _read_result(run):
    from horizoneval.result import read

    return read(run)


def _explain(run):
    from horizoneval import ledger
    from horizoneval.explain import explain

    return explain(_read_result(run), ledger.load(run))


def _check_explanation(run, text):
    from horizoneval.explain import check_numbers

    return check_numbers(text, _read_result(run))


def _forecasters():
    from horizoneval.registry import available

    return {"forecasters": available()}


_PATH = {"type": "string", "description": "path to a parquet or CSV file"}
_MAX_ROWS = {"type": "integer", "minimum": 1, "description": f"refuse forecast tables with more rows than this "
             f"(default {MAX_ROWS:,}); raise it only when the user agreed to a long run"}
_RO = {"readOnlyHint": True, "openWorldHint": False}
TOOLS = {t.name: t for t in [
    Tool("score",
         "Score forecasts made by any tool and say which model to choose. Input: a forecast table in Nixtla's "
         "cross_validation layout (unique_id, ds, cutoff, y, one column per model; quantiles as <model>-q-<p> or "
         "<model>-lo-<l>/-hi-<l>). Returns the decision (verdict, the models the data cannot rule out and the pick "
         "among them, every pair of models tested, per-horizon winners, probability each model is best, verified "
         "claim, winner's curse), every score, pre-flight checks, and the settings fingerprint.",
         {"type": "object", "required": ["forecasts"], "additionalProperties": False, "properties": {
             "forecasts": _PATH,
             "train": {**_PATH, "description": "history (unique_id, ds, y); needed for MASE and scaled CRPS"},
             "series": {**_PATH, "description": "optional table (unique_id, dataset, period, segment columns)"},
             "period": {"type": "integer", "minimum": 1, "description": "seasonal period of every series"},
             "dataset": {"type": "string", "description": "dataset name when series gives none"},
             "reference": {"type": "string", "description": "model column for skill and paired tests"},
             "cost": {"type": "string", "description": "the user's cost, e.g. 'linlin:0.9' (shortfalls cost 9 times "
                                                       "overshoots) or 'pinball:0.95'; it decides the choice"},
             "segment": {"type": "string", "description": "column of series whose groups may each deserve a model"},
             "smape_zero": {"enum": ["zero", "skip"], "description": "sMAPE where truth and forecast are both 0"},
             "ladder": {"type": "boolean", "description": "also say where each model's skill comes from: how much a "
                                                       "simple rule already gets, how much a linear model fitted on "
                                                       "the history adds, and whether anything beyond linear is "
                                                       "shown (needs train)"},
             "prefer": {"anyOf": [{"const": "simplest"}, {"type": "array", "items": {"type": "string"}}],
                        "description": "how to choose among the models the data cannot rule out: default the lowest "
                                       "loss; 'simplest' for the simplest baseline; or the user's own order of model "
                                       "names (e.g. cheapest first)"},
             "tolerance": {"type": "number", "exclusiveMinimum": 0, "description": "relative loss within which a "
                           "model counts as practically as good as the best (default 0.02 = 2%)"},
             "combine": {"type": "boolean", "description": "add the 'combination' forecast, the average of the models "
                                                         "the data cannot rule out (default true)"},
             "out": {"type": "string", "description": "folder to write the run (report.html, CSVs, result.horizoneval.json); "
                                                  "every run is also logged beside it, so repeated tries show up"},
             "strict": {"type": "boolean", "description": "default true: refuse to score when the scores would "
                                                          "mislead (look-ahead, truth that disagrees with the "
                                                          "history, an unstated seasonal period). Leave it on"},
             "max_rows": _MAX_ROWS}},
         _score, read_only=False, annotations={"readOnlyHint": False, "destructiveHint": False,
                                                "idempotentHint": True, "openWorldHint": False}),
    Tool("check",
         "Pre-flight checks on a forecast table without scoring it: look-ahead (forecasts that copied the truth), "
         "history that disagrees with the truth, missing forecasts, units, crossing quantiles, duplicate models, "
         "irregular time steps.",
         {"type": "object", "required": ["forecasts"], "additionalProperties": False,
          "properties": {"forecasts": _PATH, "train": _PATH,
                         "period": {"type": "integer", "minimum": 1, "description": "seasonal period you will score "
                                    "with; checks that the history does not repeat at another one"},
                         "max_rows": _MAX_ROWS}},
         _check, annotations=_RO),
    Tool("diff",
         "Explain why two evaluation runs disagree: every setting that differs (series, cutoffs, horizon, seasonal "
         "period, truth, a model's forecasts, conventions) in plain language, and the scores it moved.",
         {"type": "object", "required": ["run_a", "run_b"], "additionalProperties": False,
          "properties": {"run_a": {"type": "string", "description": "run folder"},
                         "run_b": {"type": "string", "description": "run folder"}}},
         _diff, annotations=_RO),
    Tool("read_result",
         "Read the result of an earlier run from its folder (result.horizoneval.json, or result.json in older runs).",
         {"type": "object", "required": ["run"], "additionalProperties": False,
          "properties": {"run": {"type": "string", "description": "run folder"}}},
         _read_result, annotations=_RO),
    Tool("explain",
         "Everything needed to explain a run's result to someone who is not a forecaster: the answer in plain "
         "sentences, how to read each table (what nats, F, L, beyond_linear, p_best mean), the caveats that must be "
         "mentioned, why the numbers can be trusted (independent checks that agreed, replications), and a flat list "
         "of facts: every number an explanation may quote, with its percentage and 95% interval. Explain only from "
         "this; then run check_explanation on the draft.",
         {"type": "object", "required": ["run"], "additionalProperties": False,
          "properties": {"run": {"type": "string", "description": "run folder (holds result.horizoneval.json)"}}},
         _explain, annotations=_RO),
    Tool("check_explanation",
         "Check a draft explanation of a run against its result: lists every number in the text that the result does "
         "not support, at the precision it is written with. Fix or remove each one before replying.",
         {"type": "object", "required": ["run", "text"], "additionalProperties": False,
          "properties": {"run": {"type": "string", "description": "run folder (holds result.horizoneval.json)"},
                         "text": {"type": "string", "description": "the draft explanation"}}},
         _check_explanation, annotations=_RO),
    Tool("list_forecasters",
         "List the forecasters horizoneval can run itself (baselines, invented models, foundation-model wrappers).",
         {"type": "object", "additionalProperties": False, "properties": {}},
         _forecasters, annotations=_RO),
]}


def confine(arguments: dict, root) -> dict:
    """Refuse paths outside `root` (after resolving links and '..'): the MCP server reads and writes only there."""
    root = Path(root).resolve()
    for k in PATH_ARGS:
        v = arguments.get(k)
        if v is None:
            continue
        p = (root / v).resolve() if not Path(v).is_absolute() else Path(v).resolve()
        if p != root and root not in p.parents:
            raise Refused(f"{k}={v!r} is outside the folder this server may use ({root}); set HORIZONEVAL_ROOT to "
                          "allow another folder")
        arguments = {**arguments, k: str(p)}
    return arguments


def call(name: str, arguments: dict | None = None, root=None) -> dict:
    """Run a tool and return its JSON document (canonical: what every adapter returns). With `root`, every path
    argument must lie inside that folder."""
    if name not in TOOLS:
        raise KeyError(f"unknown tool {name!r}; tools: {', '.join(TOOLS)}")
    arguments = dict(arguments or {})
    if root is not None:
        arguments = confine(arguments, root)
    return json.loads(dumps(TOOLS[name].fn(**arguments)))


def call_json(name: str, arguments: dict | None = None) -> str:
    return dumps(call(name, arguments))


def definitions(style: str = "mcp") -> list[dict]:
    """Tool definitions for function calling: 'mcp' / 'anthropic' (name, description, input_schema) or 'openai'."""
    if style in ("mcp", "anthropic"):
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in TOOLS.values()]
    if style == "openai":
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.input_schema}} for t in TOOLS.values()]
    raise ValueError("style must be 'mcp', 'anthropic' or 'openai'")
