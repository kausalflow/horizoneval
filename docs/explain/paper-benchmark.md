# Test a model against the naive-forecaster paper

L. Ma's *Naive forecasters: an operator theory of what a forecast trusts* (code and data in
[extrapolation-as-forecasts](https://github.com/emptymalei/extrapolation-as-forecasts), `paper_naive/`) asks what a
forecast is entitled to assume, and gives an instrument to measure it. horizoneval ships that instrument as one
benchmark:

```bash
uv run horizoneval paper --models my_model --out results/paper-naive
```

It does two things. It **replicates the paper's checkable predictions** with horizoneval's own code and compares them
with the published numbers, so you can see that the instrument works before trusting it on your model. Then it
**diagnoses the models you name**, next to two controls whose answers are known: `linear_ar` (a plain least-squares
autoregression, linear by construction) and `analogues` (the method of analogues, nonlinear: it forecasts what
followed the past moments that looked most like now).

It needs no download: every dataset is simulated. A full run takes a few minutes; `--quick` is a smoke test with
fewer seeds and series, not a result to cite.

## Part 1: the paper, replicated

Every row of `replication.csv` is one prediction of the paper, the published value, horizoneval's value and the
tolerance. The committed run (`results/paper-naive`) agrees on all 47:

| Prediction | What is checked | Result |
|---|---|---|
| **P1** the identity | Of the classics, only "repeat the last value" gives the same forecast from its last value alone, ignores the units of the data and survives a log transform. Last change needs two values. | exact, all six rows |
| **P2** pass-through | The response of each classic to a level and a line added to its history, at step 3: naive 1 and 0, last change and drift 1 and 1, mean 1 and −10.5, seasonal naive 1 and −3 | to 10⁻⁹ |
| **P4** phase blindness | A fixed linear filter scores exactly the same on a series, its phase-randomized surrogate and its time reversal; the method of analogues does not (near 0 on the logistic map, near 1 on its surrogate; the invertible Hénon map stays predictable reversed, the two-to-one logistic map does not; on a Gaussian AR(2) analogues find nothing) | exact for the filter; the rest as in the paper |
| **P9** horizon law | `h × skill` of the best forecast of ARIMA(1,1,0) at h = 1 … 256 and its limit φ²/(1−φ²); skill → log 2 on a stationary AR(1) | to 5·10⁻⁴ |
| **P6** calibration | The skill ladder on the one case with a known optimum: L at step 1, the offset of the exact model, never credited beyond linear | within noise |

## Part 2: what your model trusts

### Symmetries (equivariance probes)

A forecaster that is unchanged by some transformation of its input cannot be fooled by it; one that is not
"trusts" something about the data. The probes perturb the history and watch the forecast, without looking inside the
model:

| Probe | Question | Holds for |
|---|---|---|
| window | is the forecast the same when the oldest history is deleted? | naive down to 1 value; seasonal naive down to one season |
| affine | does `a·y + b` give `a·forecast + b`? (units and offsets change nothing real) | every classic; any model that normalizes its input |
| log | does `exp(y)` give `exp(forecast)`? | naive, seasonal naive |
| carries a level / line / season | when a pattern is added to the history, does the forecast carry its continuation? The **response ratio** is 1 when it does, 0 when the model ignores it, between when it shrinks it | naive: level; drift: level and line; seasonal naive: level and season |

Errors are in units of what repeating the last value typically misses by at the same step. "holds" means exact
(below 10⁻⁶ of that), "approximately" within 5%, "no" otherwise. The probes are measurements on the data given
(seasonal series with a trend in the benchmark), so a model that is symmetric only on some inputs can read
differently elsewhere. In Python: `horizoneval.probes.probes(model, Y, h, period)`.

### Phase skill (the surrogate test)

A linear model's error depends only on the power spectrum of a series. Randomizing the Fourier phases keeps the
spectrum and destroys every other structure, so a linear model scores the same on the surrogate and a model that
knows something beyond the spectrum loses it. The benchmark runs each model on the data, on four surrogates and on
the time-reversed series of the paper's maps (logistic, Hénon, Gaussian AR(2)) and of Lorenz, and reports:

- `phase_skill`: skill on the data minus skill on the surrogates, in nats, with its standard error over series;
- `verdict`: **phase skill** when that loss, and the loss beyond the linear null's, both exceed twice their
  standard error and 0.1 nats; **none shown** otherwise; **unreadable** when the linear null itself moved, which
  happens on smooth, nearly periodic series where a finite surrogate smears the spectral lines;
- `arrow_verdict`: **time direction matters** when skill differs between the series and its reversal. A linear model
  never shows an arrow of time, so this too is evidence of nonlinear structure.

Read against the controls: `analogues` should show phase skill on the logistic and Hénon maps and none on the
Gaussian AR(2); `linear_ar` is the null. Surrogates of series that wander are end-corrected (the phases of the
differences are randomized, then integrated); stationary series get the classic surrogate around their trend line.
In Python: `horizoneval.surrogate.surrogate_test({"name": model}, Y, h, period)`.

### Skill ladder and horizon law

The benchmark runs every model on the six synthetic datasets with the [skill ladder](skill-ladder.md), which says
how much of each model's gain a simple rule and a linear model already get, and whether anything is left beyond
linear by the paper's decision rule. The ladder now also carries the **horizon law** (see
[How skill should fade with the step](skill-ladder.md#how-skill-should-fade-with-the-step-the-horizon-law)): a model
that is worse than repeating the last value far ahead is flagged `horizon_wrong_symmetry`, because it assumes a
pattern the data do not have. The run folder is `ladder/` inside the benchmark folder, with its own report.

## Outputs

| File | Holds |
|---|---|
| `paper.horizoneval.json` | everything below, as plain JSON, and one plain sentence per model (`text`) |
| `replication.csv` | prediction, check, paper, horizoneval, tolerance, passed |
| `probes.csv` | per model and probe: mean and largest error, response ratio per step, verdict |
| `surrogate.csv` | per dataset and model: skill on data, surrogates and reversal, phase skill, arrow of time, verdicts |
| `report.html` | the same, readable |
| `ladder/` | a normal run folder (`result.horizoneval.json`, `ladder.json` with the horizon law, `report.html`) |

The command exits with status 1 when a replication check disagrees with the paper.
