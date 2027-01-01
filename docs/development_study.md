# Development study

This document describes the returns up to December 2009, the choices that were made on them, and what the forecasts for 1990 to 2009 show. The period was used to settle the design, so its results are exploratory. They carry no confirmatory weight, and the tests of the preregistration are meant for the years from 2015 on.

## Data

The file `PredictorPortsFull.parquet` of release 2026.10 has the SHA-256 digest that its publisher shows, recorded in `data_digests.json`. All 212 anomalies of the documentation file have returns. Through 2014 four of them have gaps inside their history, 25 months in total: BetaLiquidityPS 11, FirmAgeMom 8, ChNAnalyst 5 and DivOmit 1. Five series end before 2014, namely Activism1, Activism2 and Governance in 2007, PatentsRD in 2008 and ProbInformedTrading in 2013. They stay in the study until they end. After scaling by lagged volatility and the rule of 60 months, 13 anomalies can be forecast in 1990, 84 in 2005, 165 in 2010 and 206 in 2015.

Up to 2009 the scaled returns have a standard deviation of 1.04 and a largest absolute value of 11.8. Their mean is 0.216 in the original samples, 0.145 between the end of the sample and publication, and 0.116 after publication. Correlations average 0.30 within an economic category and 0.04 across, and range from $`-0.88`$ to 0.99.

## Noise

Two features of the returns matter for a question about drift.

The first is weak dependence between months. Pooled over anomalies, the autocorrelation of monthly deviations is 0.10 at a distance of one month and 0.03 at two. By the formula in Section 1 of the theory notes such values inflate the variance of every yearly average. The model therefore has a yearly shock, in the static and in the drifting version alike, whose size relative to the noise is estimated. In January 2010 it adds 15 percent to the variance of a yearly average in the drifting model and 29 percent in the static one.

The second is near duplication. Many anomalies are variants of one another, and a sample correlation matrix understates the variance of the differences between them. The share of variance that is set aside for single anomalies, chosen each January by cross-validation on past years, rises from zero in 1990 to 0.1 in 1995, 0.2 in 2005 and 0.3 in 2010, as the number of published anomalies grows from 13 to 165.

With both features the forecasts are close to calibrated. The squared distance of the returns from their forecast in units of the predictive covariance, divided by the number of anomalies, is 0.93 with a target of one, and 89.9 percent of the returns lie in their 90 percent intervals. The distance is still high in turbulent years and low in calm ones, since a forecaster takes the size of the coming month to be average.

## Estimated drift

| January of | Anomalies | Rate $`\gamma`$ | Half-life in years | Likelihood ratio | $`s`$ | $`p`$ | $`\kappa`$ |
|---|---|---|---|---|---|---|---|
| 1990 | 13 | 0.001 | over 500 | 0.1 | 0.01 | -0.08 | 1.35 |
| 1995 | 24 | 0.005 | 141 | 1.3 | 0.07 | -0.08 | 0.77 |
| 2000 | 48 | 0.011 | 63 | 28.0 | 0.00 | 0.04 | 0.51 |
| 2005 | 84 | 0.026 | 27 | 77.3 | 0.11 | 0.18 | 0.40 |
| 2010 | 165 | 0.030 | 23 | 205.5 | 0.13 | 0.18 | 0.15 |

The estimated rate grows with the number of anomalies and the length of the history and settles near a half-life of 23 to 27 years. The criterion has one peak along $`\gamma`$ in January 2010. It is 103 units of log density higher at 0.03 than at zero, and within 2 units of its maximum between 0.02 and 0.04. The haircuts of the drifting model, 0.13 and 0.18, are smaller than those of the static model, 0.22 and 0.29, because part of the decline after publication is described as drift.

## Forecasts

The slope of realised returns on the revisions made by the drifting model is 0.69, with a 95 percent set from 0.29 to 1.15 and a one-sided $`p`$-value of 0.003 against zero. The set contains one half, the break-even point, with a $`p`$-value of 0.15. The moving-block bootstrap gives a slope of 0.69 with a set from 0.27 to 1.17, and the version weighted by calm months 0.77 with a set from 0.41 to 1.20. In the terms of the preregistration, H1 would be supported and H2 would not.

For the average return of a calendar year forecast in January, the mean squared errors over the twenty years are as follows. The last column is the one-sided $`p`$-value that the drifting model has the lower error, with Holm's correction.

| Forecast | Mean squared error | $`p`$-value |
|---|---|---|
| drifting model | 0.1449 | |
| static model | 0.1472 | |
| static, discounted with a half-life of 2 years | 0.1427 | 0.75 |
| static without haircuts | 0.1495 | 0.07 |
| average kept since publication | 0.1509 | 0.07 |
| own average | 0.1564 | 0.02 |
| own average of discoveries, zero otherwise | 0.1573 | 0.02 |
| zero | 0.1820 | 0.01 |

The discounted rule has the lowest error, and the drifting model does not improve on it. Its half-life was chosen on the same twenty years among ten values, which favours it, while the drifting model has nothing tuned to forecast errors. The two rules share an idea, which is that recent returns say more than old ones. Most of a yearly average is noise, so the differences between rules are small next to the error of every one of them.

The difference in joint log predictive density per return and month is 0.0005 in favour of the drifting model, with a one-sided $`p`$-value of 0.17. For single months the two models forecast almost equally well, and the evidence for drift lies in the direction of the revisions and not in a large gain in accuracy.

## Variants

Each variant changes the named element in both models and keeps everything else. They are descriptive.

| Version | Slope | 95 percent set | Rate in 2009 | Error, static | Error, drifting | Distance |
|---|---|---|---|---|---|---|
| as in the study | 0.69 | 0.29 to 1.15 | 0.028 | 0.1472 | 0.1449 | 0.93 |
| no category term | 0.71 | 0.26 to 1.23 | 0.028 | 0.1468 | 0.1439 | 0.93 |
| no market-wide variance | 0.69 | 0.27 to 1.13 | 0.030 | 0.1472 | 0.1455 | 0.93 |
| free market-wide variance | 0.69 | 0.29 to 1.14 | 0.028 | 0.1472 | 0.1447 | 0.93 |
| no haircuts | 0.74 | 0.42 to 1.10 | 0.030 | 0.1495 | 0.1452 | 0.93 |
| no yearly shocks | 0.74 | 0.56 to 0.92 | 0.042 | 0.1486 | 0.1460 | 0.94 |
| random walk | 0.55 | 0.09 to 1.06 | 0.031 | 0.1472 | 0.1461 | 0.93 |
| no specific share | 0.40 | -0.05 to 0.86 | 0.314 | 0.1482 | 0.1449 | 1.83 |
| neither shocks nor share | 0.59 | 0.21 to 0.96 | 0.389 | 0.1514 | 0.1466 | 1.83 |
| uncorrelated noise | 0.08 | -0.29 to 0.67 | 0.447 | 0.1544 | 0.1543 | 1.12 |

The conclusion does not depend on the haircuts or on how the market-wide variance is treated. It depends on the noise. Without the specific share the estimated rate in 2009 is about ten times as high, the joint forecasts are too sure of themselves, and the set for the slope includes zero. If correlations are ignored altogether the slope is close to zero, since close variants of one strategy then count as independent evidence. The static model averaged over the date of a single common break has an error of 0.1456, between the static and the drifting model.

## Size and power

The tests were applied to synthetic panels that resemble these returns. Both models were fitted to all returns up to 2009. Panels were then drawn from 1963 to 2025 on the dates of the real anomalies, with whole months of residuals, their sizes, the correlations and the yearly shocks taken from the returns. The evaluation is the one planned for 2015 to 2025, with yearly estimation. Intervals in parentheses are exact 95 percent intervals for the rates.

| Expected returns | Panels | H1 supported | H2 supported | H4 rejects | Median rate found |
|---|---|---|---|---|---|
| constant | 40 | 0.00 (0.00 to 0.09) | 0.00 (0.00 to 0.09) | 0.00 (0.00 to 0.09) | 0.000 |
| drift, half-life of 100 years | 20 | 1.00 (0.83 to 1.00) | 0.95 (0.75 to 1.00) | 1.00 (0.83 to 1.00) | 0.006 |
| drift at the estimated rate | 20 | 1.00 (0.83 to 1.00) | 1.00 (0.83 to 1.00) | 1.00 (0.83 to 1.00) | 0.031 |

None of the 40 panels without drift leads to a false claim, and in half of them the estimated rate is zero in every year. The likelihood ratio of H4 stays below 1.5 in these panels. Its simulated null distribution is concentrated at zero, so its upper percentile alone would reject in 6 of the 40, and the preregistration therefore also asks for a ratio above 3.84. Panels with drift are recognised even at a half-life of 100 years. The distance of the returns from their forecast is 1.00 to 0.97, close to the 0.93 of the real returns.

These rates hold in a world where the fitted model is true, and the returns are less regular than that. The confidence set for the slope has a median width of 0.26 in the panels with the estimated rate and a width of 0.86 in the real returns of 1990 to 2009. A more cautious figure takes the spread of the yearly terms from the returns themselves. If the eleven years from 2015 have the same mean and variance of these terms as the twenty development years, the $`t`$ test supports H1 with probability 0.53 and H2 with probability 0.11. More anomalies can be forecast after 2015 than before 2010, which should help, and the period was used to settle the design, which makes the figure optimistic. The empirically calibrated power for H1 is therefore about one half.

## Limits

The yearly shock, the specific share and the half-life of the discounted rule were all chosen after looking at these years, so the figures above are favourable to the final specification. The table of variants shows how much. The results also rest on few anomalies in the early years, since only 13 could be forecast in 1990. The autocorrelation of 0.09 at a distance of twelve months points to a seasonal pattern, which neither model describes.

The tables come from `scripts/run_study.py`, `scripts/run_ablations.py`, `scripts/calibrated_study.py` and `scripts/calibrated_report.py`, and the figures behind them are in `results/development.json`, `results/ablations_development.json` and `results/calibrated.json`.
