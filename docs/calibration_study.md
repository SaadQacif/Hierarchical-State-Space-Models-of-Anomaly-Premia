# Size of the test with the frozen model

The seventeen processes of [simulation_study.md](simulation_study.md) were run with an earlier specification. This study measures the yearly $`t`$ test with the model as it was frozen, yearly shocks and specific share included. It was made after the holdout run, in answer to two reviews, and changes no verdict.

## Design

All panels have the dates, categories and missing months of the 212 anomalies and are evaluated from 2015 to 2025. They are drawn from the two models fitted to the returns up to December 2009. No later return is used.

Three kinds of noise are compared. In the first, months are Gaussian with the covariance that the forecasters use, and their sizes are those of the returns. The static forecast is then right when nothing drifts, and the drifting one when expected returns drift at the fitted rate. In the second, whole residual months of the returns are drawn at random, so the correlations and the tails are the real ones and differ from the estimate that the forecasters use. In the third, the residual months of a year come in blocks of three consecutive months from the years within seven of its own, so that volatility and correlations move through the decades as they did. The years from 2010 repeat the surroundings of 1994 to 2009. Each month or block of real residuals has a random sign, since residuals average to zero over a year only with the weights of months, and expected returns would otherwise move.

Two more worlds change one thing in the third and keep its random numbers. In one, three in ten anomalies leave out the twentieth part of their years in which their noise was worst, so missing years are informative. In the other, the decline around publication is gradual. The loading falls along a line from the end of the sample until ten years after publication, where the forecasters assume two steps.

The parameters are either held at the fit to the returns up to 2009 or estimated again each January together with the noise, as in the study. Held parameters make the drifting forecaster revise in every panel, so that the test always has something to judge.

**Number of panels.** With full estimation the number was fixed before the run, in commit 720647b, by a target for its precision. If one panel in a hundred supports H1, the exact upper limit of the rate has to lie below five percent in each world without drift and with moving conditions, which takes 110 panels. Random months are the easier case and get 40. The gradual decline moves expected returns, so no error rate is measured there, and 40 panels describe it.

**Population slope.** Constant expected returns do not make the population slope zero. If the forecasters use a wrong covariance, the errors of the static forecast can be predicted in part, and the revisions may do so. The slope of each world is therefore estimated as the ratio of the average moments $`\sum_ta_t`$ and $`\sum_tb_t`$ over panels, with the standard error of a ratio. The panels behind it are not the ones whose confidence sets are judged. With held parameters 400 separate panels serve in each world without drift and 200 in each with drift. With full estimation the slope for even panels comes from the odd ones, and the reverse. The moments of every panel are on record, by year.

**Two questions.** H1 asks whether the revisions carry information. H4 asks whether a drift of zero is rejected. The table keeps them apart. The likelihood ratio of January 2015 is compared with 3.84, which is above the 97.5 percent point of the 199 null draws of the study.

## Results

| Parameters and noise | Panels | Forecasts differ | Population slope | H1 supported, percent | H2 supported, percent | Coverage, percent | Zero drift rejected, percent |
|---|---|---|---|---|---|---|---|
| estimated, random months | 40 | 18 | 0.78 (0.32) | 2.5 (0.1 to 13.2) | 0.0 (0.0 to 8.8) | 97.5 (86.8 to 99.9) | 0.0 (0.0 to 8.8) |
| estimated, moving conditions | 110 | 57 | 0.74 (0.38) | 2.7 (0.6 to 7.8) | 0.9 (0.0 to 5.0) | 98.2 (93.6 to 99.8) | 0.9 (0.0 to 5.0) |
| estimated, worst years hidden | 110 | 59 | 0.73 (0.29) | 1.8 (0.2 to 6.4) | 0.9 (0.0 to 5.0) | 99.1 (95.0 to 100.0) | 3.6 (1.0 to 9.0) |
| held, noise of the model | 200 | 200 | -0.01 (0.006) | 2.5 (0.8 to 5.7) | 0.0 (0.0 to 1.8) | 95.0 (91.0 to 97.6) |  |
| held, random months | 200 | 200 | 0.03 (0.006) | 3.5 (1.4 to 7.1) | 0.0 (0.0 to 1.8) | 95.5 (91.6 to 97.9) |  |
| held, moving conditions | 200 | 200 | 0.10 (0.007) | 9.0 (5.4 to 13.9) | 0.0 (0.0 to 1.8) | 96.0 (92.3 to 98.3) |  |
| estimated, gradual decline | 40 | 30 | 0.65 (0.27) | 2.5 (0.1 to 13.2) | 0.0 (0.0 to 8.8) | 100.0 (91.2 to 100.0) | 5.0 (0.6 to 16.9) |
| held, drift, noise of the model | 200 | 200 | 1.01 (0.005) | 100.0 (98.2 to 100.0) | 100.0 (98.2 to 100.0) | 96.5 (92.9 to 98.6) |  |
| held, drift, random months | 200 | 200 | 1.04 (0.004) | 100.0 (98.2 to 100.0) | 100.0 (98.2 to 100.0) | 95.5 (91.6 to 97.9) |  |

The first six rows are without drift, the seventh has the gradual decline, and the last two have drift. Intervals are exact 95 percent intervals, and the slope has its standard error in brackets. Coverage refers to the slope estimated from other panels. Moving that slope by two standard errors in either direction changes the coverage by at most 1.5 percentage points in any row with held parameters.

If the noise is that of the model, the test has its nominal size and the sets their nominal coverage, although every forecast after 2015 uses the holdout years before it. With real residual months drawn at random the rate is 3.5 percent, which is within the simulation error of 2.5.

With moving conditions and held parameters H1 is supported in 9.0 percent of the panels without drift. The population slope is 0.10 there, with a standard error of 0.007, and not zero. The likely reason is that the correlations at the time of a forecast differ from the average of the past, so that the static forecast gives wrong weights to related anomalies and the drifting model, which trusts recent years more, corrects a part of that. Support for H1 alone is thus not proof of drift. It shows that the revisions contain information that the static forecast lacks, and changing correlations can supply a little of it.

With everything estimated again each January the rates of support are 2.7 percent with moving conditions (three of 110 panels), 1.8 percent with informative missing years (two of 110) and 2.5 percent with random months (one of 40). The target of an upper limit below five percent would have needed at most one panel in 110. With three the limit is 7.8 percent, so the figures agree with the nominal rate and do not establish it more closely than that. In about half of the panels the two forecasts never differ. Where they do, the revisions are minute. The sum of $`b_t`$ over the evaluation is 0.2 to 0.3 on average and never above 2.8 in a panel without drift, against 182 in the holdout. For the same reason the population slope is hardly determined. It is 0.74 with a standard error of 0.38 under moving conditions, a ratio of two small numbers. What the revisions add, the average of $`\sum_ta_t`$, is 0.18 with a standard error of 0.11, against 106 in the holdout.

Zero drift is rejected in 0.9 percent of the panels with moving conditions and in 3.6 percent with informative missing years, and one panel in each of the two rejects it and supports H1 as well. The estimated rate never exceeds 0.0017 and the likelihood ratio never 7.4. In the returns the rate is between 0.026 and 0.030 and the ratio 287 in January 2015 and larger later. Neither moving conditions nor informative gaps produce anything like the drift that is found.

The gradual decline gives the same picture. H1 is supported in one of 40 panels and zero drift is rejected in two, with a rate of at most 0.0011. At the haircuts of the returns up to 2009, which are smaller than those assumed in the study of seventeen processes, a decline that takes ten years is not mistaken for the drift of the returns.

## What this means for the holdout

The slope of the holdout is 0.58. Over the 600 panels without drift and with held parameters the largest slope is 0.47. A $`p`$-value as small as that of the holdout occurs in three of the 200 panels with moving conditions and held parameters and in none of the 300 panels with full estimation. Tested against a slope of 0.10, the value that moving conditions produce without drift, the holdout has a one-sided $`p`$-value of 0.008, and against a slope larger by two standard errors one of 0.009. Moving conditions alone are therefore an unlikely explanation of the result, and they lower its strength.

## Limits

The panels assume that yearly shocks have the form of the model. The blocks keep dependence over three months and not longer. Residual months come from returns up to 2009, so conditions after that date, such as those of 2020, are not represented. The specific share is chosen at 0.15 or 0.2 in most panels and at 0.3 in the returns, so the correlations of the returns are less stable than those of the panels. A rate of 2.5 percent has a standard error of 1.1 percentage points in 200 panels and of 1.5 in 110. All fits of both models converged in the 300 panels with full estimation. The one with the largest remaining derivative was fitted again from three starting rates, which raised the log density by less than 0.01.

The scripts are `scripts/final_size.py` for held parameters, `scripts/calibrated_size.py` for full estimation and `scripts/size_report.py` for the table, whose figures are in `results/size.json`. The record of every panel, with its seed, its yearly moments, the estimates of each January and the state of each optimisation, is in `results/records`.
