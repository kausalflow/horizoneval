# Real data: which forecast should a restaurant group use?

The [tour](tour.md) uses synthetic series. This page does the same on public, real data: twelve forecasts from four
popular packages, statsforecast, mlforecast, neuralforecast and TimeCopilot (with three foundation models), compared
on the daily visitors of 576 restaurants. Every number below is read from the committed run folder
[`results/case-restaurants`](https://github.com/kausalflow/horizoneval/tree/main/results/case-restaurants), and the
[full report](examples/case-restaurants.html) is published too.

<div class="hz-stage"><b>1</b> The question</div>

## The question

A restaurant group wants to plan staff and food two weeks ahead. It has the daily visitor counts of each restaurant
and wants to know: **which forecasting model should it use, and how sure can it be?**

The data is the Recruit Restaurant Visitor Forecasting set (restaurants in Japan, as packaged in
[GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval), `restaurant`). We keep the 576 restaurants with
records from 1 July 2016 to 22 April 2017 (296 days) and at most 20% of days without visitors. A day without a record
counts as 0 visitors: the restaurant was closed. A typical restaurant sees 16 visitors a day, and most of them have a
strong weekly rhythm (busy weekends, a quiet or closed day).

<div class="hz-stage"><b>2</b> Let each package forecast the past</div>

## Each package runs its own backtest

Every package already knows how to *backtest*: hide the end of the history, forecast it, and compare. We asked each
one for the same thing: six two-week windows, one after the other, covering 29 January to 22 April 2017. At each
window a model sees only the days before it.

| Package | Models | Time on 4 CPUs |
|---|---|---|
| statsforecast | `SeasonalNaive` (repeat the last week), `Naive` (repeat the last day), `AutoETS`, `AutoTheta` | 87 s |
| statsforecast | `AutoARIMA` | 27 min |
| mlforecast | `LightGBM` on last weeks' values and the day of the week | 6 s |
| neuralforecast | `NHITS` (a neural network, trained once) | 37 s |
| TimeCopilot | `ChronosBolt` (Chronos-Bolt small), `Moirai2` (Moirai 2.0 small), `TiRex` | 37 s, 8 min, 8 min |
| TimeCopilot | `DampedDrift`, horizoneval's own template forecaster run inside TimeCopilot | 22 s |

Each package returns its own table; horizoneval turns each into the same
[forecast frame](reference/frame.md) and puts them side by side, refusing to combine them if they disagree on the
true values:

```python
from horizoneval import adapters, evaluate

frame = adapters.combine(*(adapters.from_nixtla(cv) for cv in (sf_cv, mlf_cv, nf_cv, tc_cv)))
ev = evaluate(frame, train=df, period=7, reference="SeasonalNaive", ladder=True)
ev.write("results/case-restaurants")
```

The whole script, with the exact settings of every model, is
[`results/case-restaurants/run.py`](https://github.com/kausalflow/horizoneval/blob/main/results/case-restaurants/run.py).
Here is one typical restaurant, the last three windows, the model horizoneval picks below and the simplest sensible
forecast:

<div class="hz-figure-card">
--8<-- "docs/assets/figures/case-backtest.svg"
</div>

The closed day comes back every week, and both forecasts know it. The shaded band is Moirai 2's 80% range: the truth
should fall inside it about 80% of the time. Across all restaurants it does 84% of the time, so the bands are a little
too wide, but usable.

<div class="hz-stage"><b>3</b> Score every miss</div>

## Who makes the smallest errors?

Each miss is measured against `SeasonalNaive`, repeating the last week, which costs nothing and is what a manager
would do by hand. (The score is MASE: the error divided by the typical day-to-week change of that restaurant, so a
big restaurant does not count more than a small one.)

<div class="hz-figure-card">
--8<-- "docs/assets/figures/case-error.svg"
<p class="hz-caption">Average error of each model compared with repeating the last week, over 576 restaurants and six windows. Colour shows the package.</p>
</div>

Eight of the twelve forecasts make about a fifth less error than repeating the last week. The best, Moirai 2, makes
24% less. Repeating the last *day* (`Naive`) is much worse, because it ignores the weekly rhythm. `DampedDrift` gives
exactly the same forecasts as `Naive` here, since these restaurants have no trend to extend; horizoneval notices
and says so (`check.duplicate_model`). `combination` is the average of the models the data cannot rule out, chosen
without looking at the window it forecasts.

The ranges agree with the point forecasts: on the probabilistic score (CRPS) Moirai 2 is best too, followed by TiRex
and Chronos-Bolt. The packages report different quantiles (statsforecast gives 80% and 90% intervals, TiRex the
deciles), so horizoneval compares them on the quantiles all of them share, 10% and 90%, and records that in
`config.json` (`crps_levels`).

<div class="hz-stage"><b>4</b> Reach a verdict</div>

## How sure is the choice?

horizoneval's answer, word for word from the run:

> Choose Moirai2. The data cannot rule out 2 models (Moirai2, combination); with 90% confidence the best by mase is
> among them, and Moirai2 is the one with the lowest loss. [...] Moirai2 beats TiRex (p = 0.0426, confirmed by
> simulating equally good forecasters on your data). Choosing this way holds up on later windows (within under 0.1%).

How much worse would the other leading models be? If the group picked one of them instead, it should expect this much
more error:

<div class="hz-figure-card">
--8<-- "docs/assets/figures/case-regret.svg"
</div>

Three things are worth saying in plain words:

- **The gaps at the top are small.** TiRex is 1.1% worse than Moirai 2, AutoETS 1.8%. AutoETS, together with three other
  statsforecast models, ran all six windows for 576 restaurants in a minute and a half and needs no model download;
  Moirai 2 took eight minutes here. If running cost matters, `evaluate(..., prefer=[...])` with the cheapest model first picks it only when it is
  shown to be practically as good ([how](explain/choosing.md)).
- **"Significant" depends on what you count.** Comparing Moirai 2 and TiRex restaurant by restaurant and window by
  window, the difference looks overwhelming (p = 0.000000000007). But all 576 restaurants share the same six fortnights: a holiday or a bad-weather
  fortnight moves them all together. Counting the six windows as what they are, the evidence is
  p = 0.04, real but thin. horizoneval reports the second number, and checks it by simulating two equally good
  forecasters on this data ([trust](explain/trust.md)).
- **The status is "caution", not "ok".** The run says why, field by field, in `result.horizoneval.json`: the
  combination cannot be ruled out, two models are identical, and the skill ladder below could not be fully built. An
  AI assistant reading the result is told not to act on the choice without saying this.

## Where does the skill come from?

The [skill ladder](explain/skill-ladder.md) asks how much of a model's gain a simple rule already gets. Here the best
simple rule (for most restaurants the average of the history) already removes about 56% of the squared error of
repeating the last day; the best models remove about 73%.

It also says what it *cannot* tell. The ladder fits linear models on each restaurant's history, and 296 days leave
too little history before the first window to fit them well (72 points; the paper behind the ladder uses 512). None
of them beat the simple rule, so the ladder does not credit any model with skill "beyond linear": a linear model such
as AutoETS, fitted on the whole history, does nearly as well as the foundation models. The run flags this
(`linear_is_rule`), and also that on 27 restaurants the first day of every window was a closed day that every rule
forecasts exactly, which those restaurants are left out of the first-day rungs for (`exact_zero_errors`).

## What we would tell the restaurant group

Use Moirai 2, or AutoETS if a model download and a few more minutes of computing are a problem; both cut the error of
"same as last week" by about a quarter. Expect the 80% ranges to hold about 84% of the time. Re-run the comparison
after a few more months: six fortnights are enough to rule out most models, not enough to separate the top three
with confidence.

## What this run taught us about horizoneval

Running real packages on real data found four problems, all fixed in the same change as this page:

- horizoneval's own `tirex` forecaster asked TiRex for quantiles it refuses (it only gives its nine deciles).
- The CRPS of two models was computed on each model's own quantiles, which is unfair when packages report different
  ones; it is now computed on the quantiles every model shares.
- A forecast with no error at all (a closed day forecast as 0) made the skill ladder report an absurd skill of
  hundreds of nats at one step ahead; such series are now left out of that step and flagged.
- On a short history the ladder credited even a linear model (ETS) with skill "beyond linear"; now, when the history is too
  short and no fitted linear model beats the simple rule, it credits no one and says why.

To reproduce the run (about 50 minutes on 4 CPUs, mostly AutoARIMA and the foundation models):

```bash
uv sync --extra nixtla --extra tsfm
uv run --with "huggingface_hub[cli]" hf download Salesforce/GiftEval --repo-type=dataset \
    --local-dir data/gift-eval --include "restaurant/*"
uv run --with datasets python results/case-restaurants/run.py           # each package's backtest, cached
uv run --with datasets python results/case-restaurants/run.py --score   # combine, score, write the run folder
```
