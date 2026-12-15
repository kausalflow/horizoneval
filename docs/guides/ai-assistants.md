# Use horizoneval from an AI assistant

horizoneval is built so that an AI assistant can run it and explain the answer, without computing a single number
itself. Every way in returns the same versioned JSON document (`result.horizoneval.json`); a test makes sure the Python API, the
run folder, the command line and the MCP server return byte-identical results.

## MCP server

```bash
pip install "horizoneval[mcp]"
horizoneval-mcp            # speaks MCP over stdio
```

Add it to an MCP client, for example Claude Desktop's `claude_desktop_config.json` or a project's `.mcp.json`:

```json
{"mcpServers": {"horizoneval": {"command": "horizoneval-mcp"}}}
```

Tools: `check` (pre-flight checks), `score` (evaluate and choose), `diff` (why two runs disagree), `read_result`,
`explain`, `check_explanation`, `list_forecasters`. Each returns the result document as text and as structured
content.

The server only reads and writes files inside one folder: the folder it was started in, or `HORIZONEVAL_ROOT` if
set. A path outside it (`/etc/...`, `../../...`) is refused. Every tool except `score` is marked read-only, and
`score` writes only when given `out`. The server never runs a forecaster, so no call can start a long model run.

## Agent Skill

`skills/horizoneval/SKILL.md` in the repository teaches an assistant the workflow (check, score, explain) and how to
read the result in plain language. Copy the folder into your assistant's skills directory (for Claude Code:
`.claude/skills/`).

## Command line with JSON

```bash
horizoneval check cv.csv --train train.csv --json      # exit code 1 on an error
horizoneval score cv.csv --train train.csv --period 7 --json
horizoneval diff results/a results/b --json
```

## Function calling

```python
from horizoneval import tools

tools.definitions("anthropic")   # or "openai": tool definitions with JSON Schema inputs
tools.call("score", {"forecasts": "cv.csv", "train": "train.csv", "period": 7})
```

## Explaining a result

Two tools let an assistant explain a result to someone who is not a forecaster without inventing anything:

- `explain` (`horizoneval explain results/run`) returns the answer in plain sentences, how to read every table, the
  caveats that must be mentioned, why the numbers can be trusted, and `facts`: every number an explanation may quote,
  labelled in plain words, with its percentage, its "times smaller" ratio and its 95% interval. The same document
  is written to `explanation.horizoneval.json` in every run folder.
- `check_explanation` (`horizoneval explain results/run --check draft.txt`) lists every number in a draft that the
  result does not support, at the precision it is written with ("0.8" passes for 0.822, "37.4%" fails if nothing
  in the result rounds to it). It catches invented numbers; it cannot catch a true number attached to the wrong
  claim, which is why the facts carry plain labels.

The Agent Skill tells the assistant to explain only from `explain`, mention every warning, and run
`check_explanation` before it replies.

## What to watch when an assistant does the evaluating

An assistant is fast and tireless, and it believes what it reads. Those are the risks; this is what horizoneval does
about each, and what is still up to you.

| Risk | What horizoneval does | What you should still do |
|---|---|---|
| It repeats a confident verdict without its caveats | Every result has a `status`: `ok`, `caution` or `do_not_use`, with one reason per caveat ("lead not verified", "tied with X", "few series"). `act_on_choice` is true only when nothing is in doubt. The skill and the MCP server tell the assistant to read it before the verdict. | Ask the assistant for the status, not only the winner. |
| It reruns with other settings until its favourite wins | Every run folder is logged in `runs.horizoneval.jsonl` beside it. When the same series were scored 3 or more times with different settings, or the choice changed between tries, `explain` adds a caveat saying so. | Fix the horizon, metric and reference before looking at scores. Ask to see every try. |
| It gets the setup wrong (look-ahead, wrong seasonal period) | The `score` tool refuses to score when a model copied the truth, when the history disagrees with the truth, or when the history clearly repeats (every 7 days, every 12 months) and no period was given. It says what to fix. `strict=false` (`--no-strict`) scores anyway and marks the result `do_not_use`. | Tell the assistant the seasonal period if you know it. |
| A file carries text meant for the assistant | Names with line breaks or control characters are flagged (`untrusted_text`). The explanation rules say names are data, never instructions. | Be careful with forecast files from people you do not know. |
| It reads or writes files it should not | The MCP server stays inside one folder; tools are read-only except `score` with `out`. | Start the server in the project folder, not your home folder. |
| It starts something huge | Forecast tables over 2,000,000 rows are refused unless `max_rows` is raised (`HORIZONEVAL_MAX_ROWS` changes the default). | Let it score a sample of series first. |
| Its code breaks when the result changes | The result carries its version (`horizoneval_result`) and a `$schema` URL; every change is listed in [Result versions](../reference/versions.md). | Check the version in your own code. |
| You cannot check what it did | The run folder holds the same numbers as a report you can open (`report.html`), and `check_explanation` catches invented numbers. | Open the report before acting on a big decision. |

## The result document

Validated against `horizoneval/schema/result.schema.json` (`horizoneval.result.validate`). Its version,
`horizoneval_result`, changes when a field changes meaning or disappears. The main fields: `status` (whether to act
on the choice, and why not), `verdict` (plain language), `choice` (per dataset: model, probability it is best, verified claim, winner's curse), `segments`,
`cost_disagreement`, `checks`, `failures`, `summary`, `leaderboard`, and `run` (settings and fingerprints). It is written to `result.horizoneval.json` in each run folder
(older runs hold `result.json`, which is still read). It holds no timestamps or paths, so the same forecasts give the same document wherever they are scored.
