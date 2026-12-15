# horizoneval

Evaluate time series forecasts from any tool, and invent forecasters to evaluate (repository: kausalflow/horizoneval). See README.md for the forecast frame, the contract and the evaluation.

- Python via uv (`uv sync`, `uv run pytest -q`). Heavy deps are extras: `tsfm` (timecopilot, pinned), `gift` (datasets).
- New forecasters go in `src/horizoneval/models/<name>.py` with `@forecaster("<name>")`; never edit the baselines to make a model look better.
- Other packages' backtests (Nixtla, TimeCopilot, sktime, darts, GluonTS, Prophet) become forecast frames in `horizoneval.adapters` (pandas only; package tests in tests/test_adapters.py run with `--extra integrations`).
- All scoring goes through `horizoneval.evaluate` on the forecast frame (`horizoneval.frame`, Nixtla `cross_validation` layout); never add a second scoring path.
- AI front doors (CLI `--json`, `horizoneval-mcp`, `skills/horizoneval`, `tools.definitions`) are thin adapters over `horizoneval.tools`; they must return the canonical `result.horizoneval.json` (`horizoneval.result.dumps`), and tests/test_tools.py checks they are identical.
- The result is an API for agents: any field change bumps `RESULT_VERSION`, the schema `$id`, `docs/schema/result-<v>.json` and `docs/reference/versions.md` (tests/test_agents.py checks). Caveats that should stop or slow a decision go into `status` (horizoneval.status) as fields, not only prose; the `score` tool stays strict by default.
- Keep code simple and vectorized over series (numpy, (N, n) -> (N, h)); outputs are CSV/JSON plus the static report.
- A comparison claim needs the run folder committed under `results/` and the reference stated.
- Docs live in `docs/` (Zensical + mkdocstrings, config in `zensical.toml`, `uv sync --group docs`, `uv run zensical build --strict`); written for non-forecasters first. Charts on the landing page and tour are drawn from committed runs by `docs/scripts/figures.py` (plain SVG, styled in `docs/stylesheets/extra.css`); rerun it after re-committing `results/ladder-synthetic`. The `docs` workflow deploys main to GitHub Pages.
- Related research code: emptymalei/extrapolation-as-forecasts (naive-forecaster theory, TSFM probes).
