# Choosing a forecast

A leaderboard tells you which model scored best on the past. What you need to know is which model to use from now
on, and how sure you can be. Every evaluation in horizoneval ends with a short answer to that, at the top of the
report under **What to choose**, in `decision.json`, and in `ev.decision` in Python:

> Choose B. The data cannot rule out 2 models (B, C); with 90% confidence the best by MASE is among them, and B is
> the one with the lowest loss. A, naive are worse and can be dropped. By MASE, B is the best model with probability
> 0.82; counting the cases where another model is better, picking it costs on average 0.4% more than picking the best
> would. Backtests flatter the winner: choosing this way scores 1.27 on later windows, not 1.25 (1.6% worse).

Each part of that answer comes from one check.

## Which models can you rule out?

Before picking one model, horizoneval asks a more modest question: which models are clearly worse? The rest are
the **models the data cannot rule out** (statisticians call them the *model confidence set*; Hansen, Lunde &
Nason 2011). The best model is among them with 90% confidence. Models outside it can be dropped. A model inside it is
not shown to be as good as the best, only not shown to be worse: with few series, the set is wide.

How it works: while the remaining models differ significantly, drop the worst one. The test compares every pair of
remaining models, with standard errors that allow for series being related and for a shock that hits every series
at the same cutoff (with few windows, such shocks are hard to tell from noise, so the set stays wide on purpose).

Then the **pick**: by default the model in the set with the lowest loss. You can ask for another rule. A simpler or
cheaper model is then chosen only if it is shown to be **practically as good**: its loss is within a tolerance of the
best (2% by default) in at least 95% of the redraws of your series. Not being ruled out is not enough, because with
few series a much worse baseline often stays in the set.

```python
ev = evaluate(cv, train=train_df, prefer="simplest")                 # the simplest baseline that cannot be ruled out
ev = evaluate(cv, train=train_df, prefer=["ETS", "AutoARIMA", "TFT"]) # your own order, e.g. cheapest first
```

```bash
horizoneval score cv.parquet --train train.parquet --prefer simplest
horizoneval score cv.parquet --train train.parquet --prefer ETS,AutoARIMA,TFT
```

Set the tolerance to what a difference is worth to you: `tolerance=0.05` (`--tolerance 0.05`) treats models within
5% of the best as equally good. Showing that two models are within 2% of each other takes many series; within 5%,
a few hundred are usually enough. `selection.practically_as_good` gives every model's probability.

When a simpler baseline is in the set, the answer says whether it is practically as good. When the rule picks something other than the lowest
backtest loss, the answer also gives the honest score of both ways of choosing (see *Will it hold up?* below).

## Every pair of models

`selection.pairs` tests each pair of models on its own: the mean difference in loss, a p value robust to related
series and shared shocks, and that p value corrected for the number of pairs tested (Holm's method, `p_holm`). With
ten models there are 45 pairs, so a few would look "significant" by chance without the correction. `better` names
the winner of a pair only when `p_holm` is below 0.05. These tests are stricter than the set, so the set can drop a
model that no single pair shows to be worse.

`selection.ranks` ranks the models on every series (1 = best) and gives the mean rank, the Friedman test of "all
models rank the same", and the Nemenyi critical difference: models whose mean ranks are closer than it are not
significantly different (Demšar 2006). Ranks ignore how much a model wins by, so one disastrous series cannot
dominate them.

## Does anything beat your baseline?

With a `reference` (say, seasonal naive), the answer also says which models beat it. Testing ten models against a
baseline one by one would find a "winner" by luck about four times in ten; this test keeps the chance of any false
claim at 5%. It tests all models at once, removes those clearly better, and tests the rest again (Romano & Wolf's
stepwise test), and it gives a p value for "no model beats the baseline" that is not diluted by adding poor models
(Hansen's test for superior predictive ability). In `selection.beats_reference`: `better` and `spa_p`.

## Short horizons and long horizons

A model that is best one step ahead is not always best twelve steps ahead. horizoneval splits the forecast steps into
short, medium and long, finds the winner of each, and checks whether choosing per horizon beats one model for all
steps on data the choices were not made on (the same honest scoring as below). It recommends choosing per horizon
only when the gain is positive and significant at 5%.

## Averaging the models you cannot rule out

Averaging forecasts often beats every one of them: their errors partly cancel. horizoneval adds one more forecast,
`combination`: the average of the models the data cannot rule out. To keep it honest, the members are chosen without
looking at the data the average forecasts: for each window, from the earlier windows only (the first window averages
every model); with one window, each half of the series uses the members chosen on the other half. It is scored like
every other model, through the same scoring path, and it is picked only if it wins. The members used are in
`config.json` under `combination`. Turn it off with `combine=False` (`--no-combine`).

## How sure is the choice?

Your series are a sample. With a different sample, would the same model win? horizoneval redraws your series many
times (a bootstrap; all windows of a series stay together) and counts how often each model comes out best.

- **Probability of best** (`p_best`): the share of redraws in which the model is best. 0.5 between two models means
  the data cannot tell them apart.
- **Expected loss** (`expected_loss_rel`): how much worse than the best a model is on average over the redraws. A
  model can be best only half the time and still be a safe choice, if it is never much worse when it loses.

When another model is best in at least a fifth of the redraws, the answer says so: you may need more series or
windows before the choice is clear.

## Is the winner really better?

The answer also says whether the best model beats the runner-up, with a test checked on your own data by
simulating equally good forecasters. See [Can you trust a comparison?](trust.md).

## Will it hold up?

Picking the model with the best backtest score and then quoting that score is optimistic: among several models,
the one that got lucky tends to win. This is the winner's curse. horizoneval measures it by choosing the way a
backtest chooses, but scoring the choice on data it was not chosen on:

- with several windows, before each window it chooses using only the earlier windows, then scores that choice on
  the window;
- with one window, it chooses on half of your series and scores on the other half, both ways round.

The **honest score** is what you should expect from the model you pick. When it is clearly worse than the
backtest's best score, the answer tells you how much.

## One model, or a model per group?

If your series fall into groups (regions, product lines, the datasets of a run), a different model may win in each.
Choosing per group is only worth it if it helps on data the choices were not made on, so horizoneval scores both
strategies the honest way above and tests the difference per series. It recommends choosing per group only when the
gain is positive and significant at 5%.

```python
ev = evaluate(cv, train=train_df, series=series_df, segment="region")
```

`series_df` has one row per `unique_id` and a `region` column. Without `segment`, the datasets of a run are the groups.

## Your cost, not ours

MASE and CRPS treat over- and under-forecasting the same. If running out of stock costs you nine times more than
holding too much, give horizoneval that cost and it decides by it:

```python
ev = evaluate(cv, train=train_df, cost="linlin:0.9")     # shortfalls cost 0.9 per unit, overshoots 0.1
ev = evaluate(cv, train=train_df, cost="pinball:0.95")   # scores the 95% quantile if the model has one
ev = evaluate(cv, train=train_df, cost=lambda y, f: ...) # any per-series cost of truth and point forecast
```

```bash
horizoneval score cv.parquet --train train.parquet --cost linlin:0.9
```

When your cost picks a different model than MASE or CRPS would, the answer says which, and how much more the
standard pick would cost you.

## How we know these numbers are right

The checks above are themselves checked by simulation, where the right answer is known
(`horizoneval.verify`, run in the test suite):

- with identical models, each is best in about one redraw in K;
- of the choices made with probability of best near 0.8, about 80% are right;
- with identical models, the backtest's best score is optimistic and the honest score is not;
- choosing per group is recommended in at most about 5% of simulations where it does not help, and almost always
  when it does;
- with equally good models, the set keeps all of them in about 90% of simulations (89% with one window, 92% with
  three, 90% with ten windows that share shocks), and when one model is better it shrinks to that model;
- with five equally good models, the chance that any pair is called different after Holm's correction stays at or
  below 5%, also when windows share shocks;
- choosing per horizon is never recommended when one model leads everywhere, and always when two models lead at
  different horizons;
- the combination does not change on earlier windows when a later window's forecasts change (it never looks ahead);
- when no model beats the baseline, one is claimed to in 5% of simulations; when one model does, it is found, and
  another is wrongly claimed in about 8-10% of simulations (a little above the 5% aimed for, from the standard
  errors on few windows);
- "simplest" never picks a baseline that is 5% worse with a 2% tolerance, and picks an equally good one in about 90%
  of simulations with 400 series and a 5% tolerance.

## Methods and where they come from

| What | Method | Reference |
|---|---|---|
| Models the data cannot rule out | Model confidence set, range statistic | Hansen, Lunde & Nason (2011), [Econometrica 79(2)](https://doi.org/10.3982/ECTA5771) |
| Averaging the models you cannot rule out | Trimming a pool with the model confidence set before averaging | Samuels & Sekkel (2017), [IJF 33(1)](https://econpapers.repec.org/RePEc:eee:intfor:v:33:y:2017:i:1:p:48-60) |
| Why a plain average is hard to beat | The forecast combination puzzle | Frazier, Covey, Martin & Poskitt (2023), [arXiv 2308.05263](https://arxiv.org/abs/2308.05263) |
| Which models beat the baseline | Stepwise multiple testing (StepM) | Romano & Wolf (2005), Econometrica 73(4) |
| Does anything beat the baseline | Test for superior predictive ability | Hansen (2005), [JBES 23(4)](https://ideas.repec.org/p/wyi/wpaper/002018.html) |
| Is one model better than another | Paired test of equal accuracy, robust to related series and shared shocks | Diebold & Mariano (1995); Cameron, Gelbach & Miller (2011); for panels of forecasts Qu, Timmermann & Zhu ([panel tests](https://rady.ucsd.edu/_files/faculty-research/timmermann/Panel_DM.pdf)) |
| Every pair at once | Holm's step-down correction | Holm (1979), Scand. J. Statistics 6 |
| Ranks over series | Friedman test, Nemenyi critical difference | Demšar (2006), JMLR 7; for forecasts Koning, Franses, Hibon & Stekler (2005), [IJF 21(3)](https://econpapers.repec.org/RePEc:eee:intfor:v:21:y:2005:i:3:p:397-409) |
| Practically as good | Region of practical equivalence | Benavoli, Corani, Demšar & Zaffalon (2017), [JMLR 18](https://jmlr.org/papers/v18/16-305.html) |
| Honest score of a choice | Rolling-origin evaluation | Tashman (2000), IJF 16(4); Bergmeir, Hyndman & Koo (2018), [CSDA 120](https://econpapers.repec.org/RePEc:eee:csdana:v:120:y:2018:i:c:p:70-83) |

Not built (yet): which model to use *when*, from what is known at the time of the forecast (Giacomini & White 2006,
[Econometrica 74(6)](https://econpapers.repec.org/RePEc:ecm:emetrp:v:74:y:2006:i:6:p:1545-1578); its power is often
low in practice), and choosing a model from features of each series (Talagala, Hyndman & Athanasopoulos,
[FFORMS](https://cran.r-project.org/package=seer)), which learns from other datasets rather than testing on yours.

The scores themselves are tested against utilsforecast, and against changes that must not move them (row order,
series names, units, adding another model). Each run records fingerprints of its forecasts, its history and its
protocol (series, cutoffs, horizon, periods, deciding metric) in `config.json`, so two runs can be compared only when
they were evaluated the same way.
