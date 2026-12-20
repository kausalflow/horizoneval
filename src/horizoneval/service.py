"""Evaluation as a service: score forecasts in CI (the GitHub Action) or over HTTP, through horizoneval.tools.

Two thin front doors over the same tool registry, so they return the canonical `result.horizoneval.json` like every
other way in (tests/test_tools.py checks it):

    horizoneval ci cv.csv --train train.csv --period 7          # what the GitHub Action (action.yml) runs
    horizoneval serve --port 8008                                # POST /v1/score with the tables as CSV text

`summary(doc)` turns a result into a short Markdown summary (status first, then the verdict and the leaderboard) for
a CI job summary or a pull request comment. It is computed from the result alone; names from the user's files are
escaped so they cannot change the layout.
"""

import json
import os
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from horizoneval import tools
from horizoneval.result import RESULT_FILE, RESULT_VERSION

MARKER = "<!-- horizoneval -->"  # first line of the pull request comment, so a rerun updates it instead of adding one
LEVELS = ("ok", "caution", "do_not_use")
BADGE = {"ok": "OK: act on the choice", "caution": "CAUTION: the choice is a best guess",
         "do_not_use": "DO NOT USE: these scores mislead", "refused": "REFUSED: nothing was scored"}
MAX_BODY = int(os.environ.get("HORIZONEVAL_MAX_BODY", str(200 * 2**20)))  # bytes of one HTTP request
TABLES = ("forecasts", "train", "series")  # HTTP: CSV text in the request; CI: file paths
COLUMNS = (("mean_mase", "MASE"), ("mean_crps_scaled", "scaled CRPS"), ("mean_coverage80", "80% coverage"),
           ("mean_skill", "skill"), ("mean_rank", "rank"))


def _md(text) -> str:
    """User text inside Markdown: no tags, links, tables, emphasis or @mentions can come from a model or dataset
    name (a word joiner after @ keeps GitHub from notifying anyone)."""
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", str(text)).replace("\n", " ").replace("@", "@\u2060")


def _num(x) -> str:
    return "" if x is None else f"{x:.3g}" if isinstance(x, float) else str(x)


def summary(doc: dict | None, refused: str | None = None, run: str | None = None, top: int = 10) -> str:
    """Markdown summary of a result (or of a refusal): status, reasons, verdict, leaderboard."""
    lines = [MARKER, "## horizoneval"]
    if refused is not None or doc is None:
        return "\n".join([*lines, "", f"**{BADGE['refused']}**", "", _md(refused or "no result"), ""])
    st = doc["status"]
    lines += ["", f"**{BADGE[st['level']]}**"]
    if st["reasons"]:
        lines += [""] + [f"- {'stop' if r['severity'] == 'stop' else 'caution'}: {_md(r['message'])}"
                         for r in st["reasons"]]
    lines += ["", "### Verdict", ""] + [_md(v) for v in doc["verdict"]]
    board = doc["leaderboard"][:top]
    cols = [(k, name) for k, name in COLUMNS if any(r.get(k) is not None for r in board)]
    lines += ["", f"### Leaderboard (ranked by {_md(doc['run']['rank_by'])})", "",
              "| model | " + " | ".join(name for _, name in cols) + " |",
              "|---|" + "---:|" * len(cols)]
    lines += ["| " + _md(r["model"]) + " | " + " | ".join(_num(r.get(k)) for k, _ in cols) + " |" for r in board]
    if len(doc["leaderboard"]) > top:
        lines.append(f"\n{len(doc['leaderboard']) - top} more models in {RESULT_FILE}.")
    if doc.get("failures"):
        lines += ["", "Not scored: " + "; ".join(f"{_md(m)} ({_md(w)})" for m, w in doc["failures"].items())]
    run_info = doc["run"]
    lines += ["", f"<sub>result {RESULT_VERSION} · {run_info['windows']} windows · horizon {run_info['h']} · "
                  f"settings {run_info['settings_sha256_16']} · forecasts {run_info['forecasts_sha256_16']}"
                  + (f" · run folder `{_md(run)}`" if run else "") + "</sub>", ""]
    return "\n".join(lines)


def fails(level: str, fail_on: str) -> bool:
    """Whether a status level fails a CI job: fail_on is 'do_not_use' (default), 'caution' or 'never'."""
    if fail_on == "never":
        return False
    return LEVELS.index(level) >= LEVELS.index(fail_on)


def _write_outputs(path, values: dict):
    if path:
        with open(path, "a") as f:
            f.writelines(f"{k}={' '.join(str(v).split())}\n" for k, v in values.items())  # one line each, whatever the names hold


def ci(arguments: dict, fail_on: str = "do_not_use", summary_file=None, outputs_file=None) -> int:
    """Score in CI: write the run folder (`arguments['out']`), append the Markdown summary to `summary_file` (the
    job summary) and the outputs (status, model, result, act_on_choice) to `outputs_file`. Returns the exit code."""
    if fail_on not in (*LEVELS, "never"):
        raise ValueError(f"fail_on must be one of {', '.join((*LEVELS, 'never'))}, not {fail_on!r}")
    out = arguments["out"]
    try:
        doc = tools.call("score", arguments)
    except (tools.Refused, ValueError, KeyError, FileNotFoundError) as e:
        text = summary(None, refused=f"{type(e).__name__}: {e}")
        level, model, result, act = "refused", "", "", "false"
    else:
        text = summary(doc, run=out)
        level, act = doc["status"]["level"], str(doc["status"]["act_on_choice"]).lower()
        model = ",".join(f"{ds}={c['model']}" for ds, c in doc["choice"].items())
        result = str(Path(out) / RESULT_FILE)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "summary.md").write_text(text)
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(text + "\n")
    _write_outputs(outputs_file, {"status": level, "model": model, "result": result, "act_on_choice": act,
                                  "summary": str(Path(out) / "summary.md")})
    print(text)
    if level == "refused":
        return 0 if fail_on == "never" else 1
    return 1 if fails(level, fail_on) else 0


# --- HTTP -----------------------------------------------------------------------------------------------------------

SCORE_FIELDS = set(tools.TOOLS["score"].input_schema["properties"]) - {"out"}
CHECK_FIELDS = set(tools.TOOLS["check"].input_schema["properties"])


class BadRequest(ValueError):
    pass


def handle(tool: str, body: dict) -> dict:
    """Run `score` or `check` on tables sent as CSV text: each is written to a private temporary folder, scored there
    and deleted. Only the tables and the tool's own options are accepted (no paths, no `out`)."""
    allowed = {"score": SCORE_FIELDS, "check": CHECK_FIELDS}.get(tool)
    if allowed is None:
        raise KeyError(tool)
    if not isinstance(body, dict) or not isinstance(body.get("forecasts"), str):
        raise BadRequest('send a JSON object with "forecasts": the forecast table as CSV text (unique_id, ds, cutoff, '
                         'y, one column per model)')
    extra = set(body) - allowed
    if extra:
        raise BadRequest(f"unknown fields for {tool}: {', '.join(sorted(extra))}; allowed: {', '.join(sorted(allowed))}")
    with tempfile.TemporaryDirectory(prefix="horizoneval-") as d:
        args = dict(body)
        for k in TABLES:
            if k in args and args[k] is not None:
                if not isinstance(args[k], str):
                    raise BadRequest(f"{k} must be CSV text")
                (Path(d) / f"{k}.csv").write_text(args[k])
                args[k] = f"{k}.csv"
        return tools.call(tool, args, root=d)


class Handler(BaseHTTPRequestHandler):
    server_version = f"horizoneval/{RESULT_VERSION}"

    def _send(self, code, text, kind="application/json"):
        data = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code, message):
        self._send(code, json.dumps({"error": message, "status": code}) + "\n")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/health"):
            return self._send(200, json.dumps({"ok": True, "horizoneval_result": RESULT_VERSION,
                                               "endpoints": ["POST /v1/score", "POST /v1/check", "GET /v1/tools"]})
                              + "\n")
        if path == "/v1/tools":
            return self._send(200, json.dumps([t for t in tools.definitions() if t["name"] in ("score", "check")])
                              + "\n")
        return self._error(404, f"no such endpoint {path}")

    def do_POST(self):
        path, _, query = self.path.partition("?")
        m = re.fullmatch(r"/v1/(score|check)", path)
        if not m:
            return self._error(404, f"no such endpoint {path}; use POST /v1/score or /v1/check")
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            return self._error(413, f"request of {size:,} bytes is over the limit of {MAX_BODY:,} "
                                    "(HORIZONEVAL_MAX_BODY)")
        try:
            body = json.loads(self.rfile.read(size) or b"null")
            doc = handle(m.group(1), body)
        except json.JSONDecodeError as e:
            return self._error(400, f"the body is not JSON: {e}")
        except BadRequest as e:
            return self._error(400, str(e))
        except tools.Refused as e:
            return self._error(422, f"refused: {e}")
        except Exception as e:  # noqa: BLE001 - the caller sees the reason and can fix the tables
            return self._error(422, f"{type(e).__name__}: {e}")
        if "format=markdown" in query.split("&") and m.group(1) == "score":
            return self._send(200, summary(doc), "text/markdown")
        return self._send(200, tools.dumps(doc) + "\n")


def make_server(host="127.0.0.1", port=8008) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def serve(host="127.0.0.1", port=8008):
    httpd = make_server(host, port)
    print(f"horizoneval {RESULT_VERSION} on http://{host}:{httpd.server_port} (POST /v1/score, /v1/check; GET "
          "/v1/tools). No authentication: keep it on localhost or behind your own gateway.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
