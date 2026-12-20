"""Evaluation as a service: the CI command behind the GitHub Action, its Markdown summary, and the HTTP server."""

import json
import re
import threading
import urllib.error
import urllib.request

import pytest
from test_frame import PERIOD, nixtla_frames

from horizoneval import tools
from horizoneval.service import MARKER, ci, fails, make_server, summary


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("svc")
    fc, train = nixtla_frames()
    fc.to_csv(d / "cv.csv", index=False)
    train.to_csv(d / "train.csv", index=False)
    return d


def _args(d, out, **extra):
    return {"forecasts": str(d / "cv.csv"), "train": str(d / "train.csv"), "period": PERIOD, "reference": "Naive",
            "out": str(out), **extra}


def test_fail_on_levels():
    assert not fails("caution", "do_not_use") and fails("do_not_use", "do_not_use")
    assert fails("caution", "caution") and not fails("ok", "caution") and not fails("do_not_use", "never")


def test_ci_writes_the_run_summary_and_outputs(files, tmp_path):
    summ, outs = tmp_path / "summary.md", tmp_path / "outputs.txt"
    assert ci(_args(files, tmp_path / "run"), summary_file=summ, outputs_file=outs) == 0  # caution passes by default
    assert ci(_args(files, tmp_path / "run2"), fail_on="caution") == 1
    out = dict(line.split("=", 1) for line in outs.read_text().splitlines())
    assert out["status"] == "caution" and out["model"] == "data=SeasonalNaive" and out["act_on_choice"] == "false"
    doc = json.loads((tmp_path / "run" / "result.horizoneval.json").read_text())
    text = summ.read_text()
    assert text.startswith(MARKER) and "CAUTION" in text and "| SeasonalNaive |" in text
    assert text.strip() == (tmp_path / "run" / "summary.md").read_text().strip() == summary(doc, run=out["result"]
                                                                                            .rsplit("/", 1)[0]).strip()


def test_ci_refusal_fails_the_job_and_says_why(files, tmp_path):
    args = _args(files, tmp_path / "run")
    del args["period"]  # the history repeats every 7 steps: an unstated period is refused
    outs = tmp_path / "outputs.txt"
    assert ci(args, outputs_file=outs) == 1
    assert ci({**args, "out": str(tmp_path / "r2")}, fail_on="never") == 0
    assert "status=refused" in outs.read_text()
    text = (tmp_path / "run" / "summary.md").read_text()
    assert "REFUSED" in text and "period" in text and not (tmp_path / "run" / "result.horizoneval.json").exists()


def test_summary_escapes_names_from_the_users_files(files, tmp_path):
    doc = tools.call("score", {k: v for k, v in _args(files, tmp_path).items() if k != "out"})
    doc["leaderboard"][0]["model"] = "<img src=x> [link](http://e) | @someone"
    text = summary(doc)
    assert not re.search(r"(?<!\\)<img", text) and "\\[link\\]" in text and "\\|" in text and "@someone" not in text


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_http_endpoints(files):
    httpd = make_server(port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_port
    cv, train = (files / "cv.csv").read_text(), (files / "train.csv").read_text()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert json.loads(r.read())["ok"]
        code, text = _post(port, "/v1/score?format=markdown", {"forecasts": cv, "train": train, "period": PERIOD})
        assert code == 200 and text.startswith(MARKER)
        code, text = _post(port, "/v1/check", {"forecasts": cv, "train": train})
        assert code == 200 and "checks" in json.loads(text)
        code, text = _post(port, "/v1/score", {"forecasts": cv, "train": train})  # unstated period: refused
        assert code == 422 and "period" in json.loads(text)["error"]
        code, text = _post(port, "/v1/score", {"forecasts": cv, "out": "/tmp/x"})  # no paths, no writing
        assert code == 400 and "out" in json.loads(text)["error"]
        code, _ = _post(port, "/v1/score", {"forecasts": cv, "train": "/etc/passwd"})  # text, never a path
        assert code == 422
        code, _ = _post(port, "/v1/explain", {})
        assert code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
