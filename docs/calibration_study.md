# Size of the test with the frozen model

The seventeen processes of [simulation_study.md](simulation_study.md) were run with an earlier specification. This study measures the yearly $`t`$ test with the model as it was frozen, yearly shocks and specific share included. It was made after the holdout run, in answer to a review, and changes no verdict.

## Design

All panels have the dates, categories and missing months of the 212 anomalies and are evaluated from 2015 to 2025. They are drawn from the two models fitted to the returns up to December 2009. No later return is used.

Three kinds of noise are compared. In the first, months are Gaussian with the covariance that the forecasters use, and their sizes are those of the returns. The static forecast is then right when nothing drifts, and the drifting one when expected returns drift at the fitted rate. In the second, whole residual months of the returns are drawn at random, so the correlations and the tails are the real ones and differ from the estimate that the forecasters use. In the third, the residual months of a year come in blocks of three consecutive months from the years within seven of its own, so that volatility and correlations move through the decades as they did. The years from 2010 repeat the surroundings of 1994 to 2009. Each month or block of real residuals has a random sign, since residuals average to zero over a year only with the weights of months, and expected returns would otherwise move.

The parameters are either held at the fit to the returns up to 2009 or estimated again each January together with the noise, as in the study. Held parameters are the harder case for the test. With full estimation the estimated rate is close to zero in most panels without drift, and the two forecasts then hardly differ.

## Results

| Parameters and noise | Panels | Forecasts differ | Population slope | H1 supported, percent | H2 supported, percent | Coverage, percent |
|---|---|---|---|---|---|---|
| estimated anew, random months | 20 | 7 | 0.00 | 5.0 (0.1 to 24.9) | 0.0 (0.0 to 16.8) | 90.0 (68.3 to 98.8) |
| estimated anew, moving conditions | 20 | 11 | 0.00 | 0.0 (0.0 to 16.8) | 0.0 (0.0 to 16.8) | 100.0 (83.2 to 100.0) |
| held, noise of the model | 200 | 200 | 0.01 | 2.5 (0.8 to 5.7) | 0.0 (0.0 to 1.8) | 95.5 (91.6 to 97.9) |
| held, random months | 200 | 200 | 0.02 | 3.5 (1.4 to 7.1) | 0.0 (0.0 to 1.8) | 94.0 (89.8 to 96.9) |
| held, moving conditions | 200 | 200 | 0.11 | 9.0 (5.4 to 13.9) | 0.0 (0.0 to 1.8) | 95.5 (91.6 to 97.9) |
| held, drift, noise of the model | 200 | 200 | 1.01 | 100.0 (98.2 to 100.0) | 100.0 (98.2 to 100.0) | 96.5 (92.9 to 98.6) |
| held, drift, random months | 200 | 200 | 1.03 | 100.0 (98.2 to 100.0) | 100.0 (98.2 to 100.0) | 96.0 (92.3 to 98.3) |

The first two rows and the three after them are without drift, and the last two have drift. Intervals are exact 95 percent intervals. The population slope is the ratio of the averages over panels, and zero by assumption where parameters are estimated anew. Coverage refers to it.

If the noise is that of the model, the test has its nominal size and the sets their nominal coverage, although every forecast after 2015 uses the holdout years before it. The adaptive nature of the forecasts is therefore not a source of visible error at the size of the real panel. With real residual months drawn at random the rate is 3.5 percent, which is within the simulation error of 2.5.

With moving conditions and held parameters H1 is supported in 9.0 percent of the panels without drift. The sets still have their coverage, but for a slope of 0.11 and not of zero. The likely reason is that the correlations at the time of a forecast then differ from the average of the past, so that the static forecast gives wrong weights to related anomalies and the drifting model, which trusts recent years more, corrects a part of that. Support for H1 alone is thus not proof of drift. It shows that the revisions contain information that the static forecast lacks, and changing correlations can supply a little of it.

With everything estimated again each January, the forecasts coincide in 22 of 40 panels without drift, and H1 is supported in one. Together with the 40 panels drawn before the holdout was opened this is 1 of 80, or 1.3 percent, with an exact interval from 0.0 to 6.8. The estimated rate of drift never exceeds 0.0008 in the new panels and the likelihood ratio never exceeds 0.8. In the returns the rate is between 0.026 and 0.030 and the ratio 287 in January 2015 and larger later. In the one panel with support the rate is 0.0003 and the revisions are minute.

## What this means for the holdout

The slope of the holdout is 0.58. Over the 600 panels without drift and with held parameters the largest slope is 0.47. A $`p`$-value as small as that of the holdout occurs in 3 of the 200 panels with moving conditions. Tested against a slope of 0.11, the value that moving conditions produce without drift, the holdout has a one-sided $`p`$-value of 0.008. Moving conditions alone are therefore an unlikely explanation of the result, and they lower its strength.

## Limits

The panels assume that yearly shocks have the form of the model. The blocks keep dependence over three months and not longer. Residual months come from returns up to 2009, so conditions after that date, such as those of 2020, are not represented. The specific share is chosen at 0.15 or 0.2 in the panels and at 0.3 in the returns, so the correlations of the returns are less stable than those of the panels. A rate of 2.5 percent in 200 panels has a standard error of 1.1 percentage points.

The scripts are `scripts/final_size.py` for held parameters, `scripts/calibrated_size.py` for full estimation and `scripts/size_report.py` for the table, whose figures are in `results/size.json`.
