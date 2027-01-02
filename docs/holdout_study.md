# Holdout study

The preregistration was frozen as version 1.0 on 1 January 2027 (`FREEZE.json`, commit 3556060). The holdout, January 2015 to December 2025, was then evaluated once, and the log of that single run is in `results/holdout_log.jsonl`. This document reports every hypothesis in the order and with the words fixed in advance. There was no departure from the preregistration.

## Verdicts

| Hypothesis | Estimate | $`p`$-value | Verdict |
|---|---|---|---|
| H1, the revisions of the drifting model predict errors of the static model | slope 0.58, 95 percent set 0.21 to 1.00 | 0.0026 | supported |
| H2, the slope exceeds one half, so that the drifting forecast has the lower weighted squared error | the same | 0.32 | not supported |
| H3, the drifting model beats each of the six simpler rules | see below | 0.43 at the least | not reached |
| H4, the likelihood ratio rejects zero drift in January 2015 | ratio 286.9 | 0.005 | supported |

H1 and H4 are each tested at the one-sided level of 0.025. The sequence stops at H2, so the comparisons of H3 are descriptive.

## Primary result

For 132 months and up to 207 anomalies, a revision of one unit by the drifting model was followed by 0.58 units of realised return in the same direction. A slope of zero would mean that the revisions carry no information, and a slope of one that they have the right size. The set excludes zero and contains one half, the point above which using the revisions in full lowers the weighted error. Part of what the drifting model learns from recent years therefore comes true out of sample, and the data do not decide whether its revisions are small enough to be used in full.

The moving-block bootstrap gives the same slope with a set from 0.28 to 0.93. Precision-weighted inference, in which a month counts in proportion to its estimated precision, gives 0.85 with a set from 0.58 to 1.10. Neither changes a verdict. The development, validation and holdout periods give slopes of 0.69, 0.62 and 0.58.

The estimated rate of drift stays between 0.026 and 0.030 in all eleven years, a half-life of 23 to 26 years. Every fit converged.

## Accuracy

| Forecast of the yearly average | Mean squared error | $`p`$-value, Holm |
|---|---|---|
| drifting model | 0.1293 | |
| static, discounted with a half-life of 2 years | 0.1307 | 0.43 |
| average kept since publication | 0.1321 | 0.43 |
| static model | 0.1322 | |
| zero | 0.1349 | 0.43 |
| static without haircuts | 0.1399 | 0.43 |
| own average | 0.1447 | 0.43 |
| own average of discoveries, zero otherwise | 0.1447 | 0.43 |

The drifting model has the lowest error of the eight methods, 2.2 percent below the static model, and no difference is significant. The unweighted error of single months is lower by 0.002, with a one-sided $`p`$-value of 0.27, and the joint log predictive density is higher by 0.0005 per return and month, also with a $`p`$-value of 0.27. A forecast of zero is only 4 percent worse than the best method, which shows how little of a yearly average can be predicted after publication.

## Calibration

The squared distance of the returns from their forecast is 1.06 with a target of one, and 88 percent of the returns lie in their 90 percent intervals. The densities are too narrow in 2020, when the distance is 2.20 and the coverage 74 percent, because the size of a coming month is taken to be average.

## Variants

These were run after the main result and are descriptive.

| Version | Slope | 95 percent set | Rate in 2025 | Error, static | Error, drifting | Distance |
|---|---|---|---|---|---|---|
| as in the study | 0.58 | 0.21 to 1.00 | 0.027 | 0.1322 | 0.1293 | 1.06 |
| no category term | 0.60 | 0.22 to 1.04 | 0.027 | 0.1324 | 0.1289 | 1.06 |
| no market-wide variance | 0.62 | 0.27 to 0.99 | 0.030 | 0.1322 | 0.1305 | 1.06 |
| free market-wide variance | 0.58 | 0.21 to 1.00 | 0.027 | 0.1322 | 0.1291 | 1.06 |
| no haircuts | 0.73 | 0.48 to 1.00 | 0.026 | 0.1399 | 0.1295 | 1.06 |
| no yearly shocks | 0.64 | 0.35 to 0.95 | 0.035 | 0.1324 | 0.1293 | 1.07 |
| random walk | 0.46 | 0.04 to 0.94 | 0.024 | 0.1322 | 0.1303 | 1.07 |
| no specific share | -0.28 | -0.66 to 0.04 | 0.376 | 0.1321 | 0.1305 | 2.61 |
| neither shocks nor share | -0.03 | -0.31 to 0.22 | 0.444 | 0.1333 | 0.1307 | 2.61 |
| uncorrelated noise | 0.30 | -0.01 to 0.56 | 0.431 | 0.1327 | 0.1397 | 1.24 |

The seven versions that share the noise estimate of the study have slopes from 0.46 to 0.73 and sets that exclude zero. The result does not depend on the haircuts, on the yearly shocks or on the treatment of the market-wide variance. It does depend on the noise. Without the share of variance that is set aside for single anomalies, the estimated rate is above 0.37 and the slope is not different from zero. That share was introduced on the years up to 2009 and was part of the design before the validation run, and in these versions the distance from the forecasts is 2.61, so their densities are far from calibrated. A reader should take the finding as conditional on a noise covariance that handles near-duplicate anomalies.

Static shrinkage averaged over the date of one common break has an error of 0.1301, close to the drifting model. Abrupt change is not ruled out.

## Exploratory analyses

These were not planned. They were made after the result was known, test nothing that was registered and change no verdict.

**Single years.** The ratio of the yearly terms is positive in nine of eleven years and slightly negative in 2020 and 2021. When any single year is left out, the slope lies between 0.48 and 0.70 and the $`p`$-value stays below 0.007.

**Signs.** The sign test of Proposition 13 in `docs/theory.md` is exact for any way in which the forecasts learn, given errors that are symmetric around the static forecast. Revision and error agree in sign in 86 of 132 months, with a one-sided $`p`$-value of 0.0003. The revision of 1 January agrees with the error of the yearly average in 9 of 11 years, with a $`p`$-value of 0.033. `scripts/sign_test.py` computes both.

**Forecasts that learn.** Proposition 15 gives the worst case of the yearly $`t`$ test over every way in which the size of a year's revision may depend on earlier errors, for yearly terms that are normal given the past. For the statistic of the holdout it is at most 0.013, against a nominal $`p`$-value of 0.0026. A critical value of 3.21 in place of 2.23 holds the level of 2.5 percent under any reaction, and the slopes it keeps run from 0.06 to 1.21. Both figures allow for the numerical error (`scripts/certified_bound.py`). The proposition is exact for forecasts that are made on 1 January and held until December. That version of the statistic has a slope of 0.66 with a 95 percent set from 0.29 to 1.07, a positive term in ten of eleven years, a nominal $`p`$-value of 0.0010 and a worst case of at most 0.004, from `scripts/january_terms.py`.

**Drift and re-estimated parameters.** The two models are fitted separately, so a revision contains the effect of drift and that of variances, haircuts and a yearly shock that differ between the fits. A third forecast takes the parameters of the drifting fit with the rate set to zero. The step from the static forecast to it is due to the parameters, and the step from it to the drifting forecast is due to drift alone.

| Period | Slope, drift alone | 95 percent set | Slope, parameters alone | 95 percent set |
|---|---|---|---|---|
| 1990 to 2009 | 0.77 | 0.49 to 1.09 | -0.76 | -2.14 to 1.37 |
| 2010 to 2014 | 0.68 | 0.46 to 0.89 | -0.17 | -0.79 to 0.42 |
| 2015 to 2025 | 0.72 | 0.46 to 1.00 | -1.09 | -1.82 to -0.36 |

Drift alone contributes more than the whole of the sum of products of revision and error, 126 percent in the holdout, and the parameters take the rest away. The predictive content of the revisions is thus due to drift within the model. `scripts/revision_parts.py` computes the split.

**Common and cross-sectional part.** The January revisions can be split into their average over anomalies and the deviations from it. In the holdout the static model expected 0.109 on average and the drifting model 0.061, and 0.063 was realised. The common part of the revisions has an unweighted slope of 1.02 with a one-sided $`p`$-value of 0.06, and the cross-sectional part a slope of 0.58 with a $`p`$-value of 0.0003. The evidence is therefore not only that premia declined together. The script is `scripts/forecast_paths.py`, and its result for 1990 to 2025 is in `results/paths.json`.

## Reproduction by a second program

`replication/replicate.py` shares no code with the package. It reads the published files, scales the returns, selects the anomalies, estimates the noise with its specific share, and forms the forecasts from one Gaussian vector of all yearly averages without a filter. It takes the hyperparameters from the stored result and checks them: the dense likelihood gives the stored likelihood ratio in every January, and for 2015 moving any single parameter by two percent in either direction lowers it. This is a local check along the coordinates and does not establish that the optimum is global. The specific share is the same in all eleven years. The terms of the slope agree in every month to $`2\times10^{-9}`$ and the yearly errors to $`3\times10^{-13}`$, and the slope is 0.5831568 in both programs. The record is `results/replication.json`. Both programs were written for this study, so this is a check of the computation and not a replication by others.

The frozen commit was also run again from a fresh clone with the locked versions in a new environment. The result and the monthly scores are identical in every digit, and only the time of the start differs. On 2 January 2027 the workflow `reproduce` repeated this on a machine of GitHub with the file downloaded from the publisher. All 2,991 values agree with the stored ones in every digit, and the second program agrees as well.

## Interpretation

The reading fixed in advance for this outcome is that the revisions of the drifting model predict part of the static model's errors out of sample. This is evidence about forecasts. In panels without drift whose correlations move as in the returns, the slope is 0.10 and H1 is supported in 9 percent of the cases, so a small part of such information need not come from drift. Against a slope of 0.10 the holdout has a $`p`$-value of 0.008. Slowly varying expected returns would produce it, and so could a single break, a haircut of the wrong form or priced risk that changes slowly. The test rests on eleven yearly averages, and its nominal $`p`$-value assumes that the size of the revisions hardly responds to earlier errors of the holdout. Section 9 of `docs/theory.md` bounds what happens otherwise, and `docs/calibration_study.md` measures the size for the frozen model. The returns are before trading costs, and nothing here is a tradable profit.

The evaluation is pseudo out of sample, conditional on the data release of October 2026. Forecasts respect the order of months and of publications, and the holdout was closed until the freeze. The returns themselves were reconstructed in 2026 from databases that have been revised, and the earlier vintages are not part of the release, so the study does not show what a forecaster with the files of 2015 would have obtained. All methods use the same returns. The effect of the revisions on the slope cannot be measured here. It is stated as a limit in Section 10 of the preregistration, and the verdicts stand as they were reached.

## Reproduction

The commands `python scripts/check_readiness.py`, `python scripts/run_study.py holdout` and `python scripts/run_ablations.py holdout` produce the figures, the second only where no result is stored. The result is in `results/holdout.json` with the commit, the digests and the versions it was made with, the monthly scores are in `results/holdout_scores.csv`, and the primary $`p`$-values can be recomputed from the latter with a one-sample $`t`$ test on yearly averages.
