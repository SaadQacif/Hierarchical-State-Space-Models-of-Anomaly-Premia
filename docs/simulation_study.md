# Simulation study

The study runs the planned procedure from start to finish on synthetic panels, before any real return is read. It asks four things. Does the estimator recover the drift rate at the size of the real panel? Do the tests stay quiet when there is no drift? How often do they find drift that is there? And what do they do when the model is wrong?

The panels below were run with version 0.4 of the specification (commit 32f92c2), which has no yearly shock and no share of variance set aside for single anomalies, and the processes contain neither feature. Their purpose is to compare processes under one procedure. The size and power that apply to the final specification, measured on panels with the noise of the real returns, are in [development_study.md](development_study.md).

## Design

Each panel has the 212 anomalies of the documentation file, with their sample years, publication years and economic categories, over January 1963 to December 2025. Unless a process says otherwise, expected returns have a mean of 0.15 monthly Sharpe units, standard deviations of 0.05 for the market-wide and category parts and 0.07 for the individual part, and haircuts of 0.26 and 0.58, the declines reported by McLean and Pontiff (2016). Noise is correlated 0.5 within and 0.05 across categories. These settings are plausible values chosen by hand. They are not estimates.

On the first of January of every year from 2015 to 2025 the noise, the static model and the drifting model are estimated again on what a forecaster then holds. Each month of the year is predicted, scored and only then used. The likelihood ratio of H4 is computed in January 2015, together with one draw from its bootstrap null distribution. Comparing the ratios of all panels of a process with the draws of all its panels gives the rejection rate of the bootstrap test at the cost of one draw per panel (Giacomini, Politis and White, 2013).

There are seventeen processes with 150 panels each. Seven satisfy the model: constant expected returns, drift with half-lives of 50, 20 and 7 years, drift with little dispersion, months whose size varies independently, and months missing at random. Ten violate it: a break in 40 percent of the series, a common premium that switches between two levels, heavy tails of single anomalies, correlations that switch, persistent volatility with and without drift, bad months that go unreported, publication granted only when the $`t`$ statistic of the sample exceeds 1.96, a decline spread over ten years after publication, and drift rates that differ across anomalies.

With 150 panels a rate of 2.5 percent has a standard error of 1.3 percentage points and a rate of one half has one of 4.1. The number was set by the computing time and is enough to tell a test at its nominal level from one that rejects three times as often in a single process, and from one that rejects twice as often over the six driftless processes together.

All 2538 panels that were estimated converged in every year. In 12 of the 150 panels with selection the generator found no draw in which every anomaly passed the hurdle, because the market or a category had too low a mean. These panels are counted and enter no rate, so that process describes markets in which all 212 anomalies could be published.

## Tests

The population slope is the ratio of sums over all panels of a process, which is what $`\beta`$ estimates there. H1 and H2 are tested at a one-sided level of 0.025 as in the preregistration. Square brackets hold 95 percent Wilson intervals and parentheses hold Monte Carlo standard errors.

| Process | Population slope | H1 supported | H2 supported | Set covers the slope | Bounded | H4 rejects at 0.05 |
|---|---|---|---|---|---|---|
| constant expected returns | 0.08 (0.17) | 0.013 [0.00, 0.05] | 0.013 [0.00, 0.05] | 0.960 [0.92, 0.98] | 0.56 | 0.060 (0.048) |
| half-life of 50 years | 0.87 (0.05) | 0.353 [0.28, 0.43] | 0.113 [0.07, 0.17] | 0.973 [0.93, 0.99] | 1.00 | 0.907 (0.037) |
| half-life of 20 years | 0.96 (0.03) | 0.627 [0.55, 0.70] | 0.160 [0.11, 0.23] | 0.913 [0.86, 0.95] | 1.00 | 1.000 (0.000) |
| half-life of 7 years | 0.96 (0.03) | 0.653 [0.57, 0.72] | 0.207 [0.15, 0.28] | 0.913 [0.86, 0.95] | 1.00 | 1.000 (0.000) |
| one break for 40 percent of series | 0.97 (0.06) | 0.207 [0.15, 0.28] | 0.080 [0.05, 0.13] | 0.960 [0.92, 0.98] | 0.97 | 0.527 (0.076) |
| common premium switches between two levels | 0.28 (0.07) | 0.073 [0.04, 0.13] | 0.007 [0.00, 0.04] | 0.960 [0.92, 0.98] | 0.95 | 0.667 (0.083) |
| independent turbulent months | 0.26 (0.20) | 0.027 [0.01, 0.07] | 0.027 [0.01, 0.07] | 0.960 [0.92, 0.98] | 0.52 | 0.120 (0.051) |
| heavy tails by anomaly | 0.11 (0.15) | 0.007 [0.00, 0.04] | 0.000 [0.00, 0.02] | 0.987 [0.95, 1.00] | 0.57 | 0.073 (0.030) |
| correlation switches between two levels | -0.05 (0.16) | 0.020 [0.01, 0.06] | 0.013 [0.00, 0.05] | 0.973 [0.93, 0.99] | 0.58 | 0.114 (0.054) |
| persistent volatility | -0.45 (0.27) | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] | 0.920 [0.87, 0.95] | 0.56 | 0.067 (0.048) |
| persistent volatility, half-life 20 | 0.98 (0.02) | 0.880 [0.82, 0.92] | 0.400 [0.33, 0.48] | 0.947 [0.90, 0.97] | 1.00 | 1.000 (0.000) |
| months missing at random | 0.03 (0.22) | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] | 0.987 [0.95, 1.00] | 0.51 | 0.047 (0.031) |
| worst months unreported | 0.85 (0.12) | 0.047 [0.02, 0.09] | 0.013 [0.00, 0.05] | 0.987 [0.95, 1.00] | 0.52 | 0.100 (0.032) |
| published because t exceeds 1.96 | 0.12 (0.16) | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] | 0.986 [0.95, 1.00] | 0.47 | 0.065 (0.040) |
| decline spread over ten years | 0.66 (0.07) | 0.067 [0.04, 0.12] | 0.027 [0.01, 0.07] | 0.980 [0.94, 0.99] | 0.75 | 0.240 (0.044) |
| little dispersion, half-life 20 | 0.91 (0.15) | 0.107 [0.07, 0.17] | 0.067 [0.04, 0.12] | 0.947 [0.90, 0.97] | 0.81 | 0.333 (0.061) |
| half never drift, the rest at 20 or 5 years | 0.63 (0.04) | 0.253 [0.19, 0.33] | 0.040 [0.02, 0.08] | 0.953 [0.91, 0.98] | 1.00 | 0.987 (0.015) |

**Size.** In six processes expected returns are constant and the static forecast is right given its parameters: constant returns, turbulent months, heavy tails, switching correlations, persistent volatility and months missing at random. Of their 900 panels 899 were completed. H1 was supported in 12 of these, or 1.3 percent, and H2 in 10, or 1.1 percent, against a nominal 2.5. The test is conservative there. One reason is that the estimated drift is often zero, in which case the two forecasts coincide and nothing can be supported. The bootstrap test of H4 rejects in 3.0 percent of these panels (standard error 1.3) at the planned level of 2.5 percent, and in 8.0 percent (standard error 1.8) at 5 percent, which is on the high side.

**Power.** With a half-life of 50, 20 or 7 years H1 is supported in 35, 63 and 65 percent of the panels and H2 in 11, 16 and 21 percent. The gap between the two follows from the theory, in which the statistic of H2 is half as large. H4, which uses 52 years of history and not eleven years of forecasts, finds a half-life of 50 years in 91 percent of the panels at a level of 5 percent and the two shorter ones in every panel. With little dispersion between anomalies there is little to track. At a half-life of 20 years H1 is then supported in only 11 percent and H4 rejects in 33 percent.

**Model misspecification.** Breaks in part of the series and a common premium that switches look like drift to the likelihood. H4 rejects constant returns in 53 and 67 percent of the panels, and it should, since expected returns do move. The revisions carry information after breaks, with a slope of 0.97, and less after a switch, with 0.28. A decline that is spread over ten years, which the model takes for a step, gives a slope of 0.66 and leads H4 to reject in 24 percent of the panels although deviations from the mean are constant. This is the case in which a wrong haircut is read as drift, and it is why H4 speaks about drift within the model and H1 about forecasts only. Unreported bad months have a similar but weaker effect, with a slope of 0.85 and support for H1 in 5 percent. Publication by a hurdle does not produce spurious support: H1 is supported in 1 percent of those panels.

**Confidence sets.** Over all processes the 95 percent set holds the population slope in 95.9 percent of the panels. The lowest rate is 91.3 percent, for the process labelled half-life of 20 years, with a 95 percent interval from 85.7 to 94.9. With half-lives of 20 and 7 years together it is 91.3 percent of 300 panels, which is below the nominal level by more than chance. The sets are therefore somewhat too narrow when drift is strong. This does not touch the size of H1, which concerns a slope of zero. In the driftless processes 51 to 58 percent of the sets are bounded intervals. The others are unbounded because the revisions are tiny or zero, which is the correct answer.

## Forecasts

The columns compare the drifting with the static forecast, per anomaly-month. A positive difference in log score and a negative one in squared error favour drift. The last two columns give the share of realised returns inside the 90 percent predictive interval and the squared distance of the realised cross-section from its forecast, divided by its size, which is one if the predictive covariance is right.

| Process | Joint score x1000 | Marginal score x1000 | Squared error, percent | Joint gain supported | Share in 90% interval, static and drifting | Distance |
|---|---|---|---|---|---|---|
| constant expected returns | -0.002 (0.001) | -0.008 (0.004) | 0.002 (0.001) | 0.013 [0.00, 0.05] | 0.899, 0.899 | 1.005 |
| half-life of 50 years | 0.049 (0.006) | 0.094 (0.026) | -0.018 (0.005) | 0.120 [0.08, 0.18] | 0.899, 0.899 | 1.004 |
| half-life of 20 years | 0.125 (0.009) | 0.168 (0.030) | -0.032 (0.006) | 0.200 [0.14, 0.27] | 0.899, 0.899 | 1.006 |
| half-life of 7 years | 0.143 (0.010) | 0.256 (0.049) | -0.049 (0.010) | 0.240 [0.18, 0.31] | 0.899, 0.899 | 1.005 |
| one break for 40 percent of series | 0.028 (0.004) | 0.015 (0.009) | -0.003 (0.002) | 0.080 [0.05, 0.13] | 0.899, 0.899 | 1.005 |
| common premium switches between two levels | -0.013 (0.004) | 0.030 (0.038) | -0.006 (0.008) | 0.007 [0.00, 0.04] | 0.899, 0.899 | 1.004 |
| independent turbulent months | -0.001 (0.001) | 0.004 (0.005) | -0.001 (0.001) | 0.013 [0.00, 0.05] | 0.912, 0.912 | 1.006 |
| heavy tails by anomaly | -0.002 (0.001) | -0.002 (0.005) | 0.001 (0.001) | 0.007 [0.00, 0.04] | 0.912, 0.912 | 1.012 |
| correlation switches between two levels | -0.003 (0.001) | 0.005 (0.007) | -0.001 (0.001) | 0.007 [0.00, 0.04] | 0.899, 0.899 | 1.011 |
| persistent volatility | -0.001 (0.002) | -0.003 (0.004) | 0.002 (0.001) | 0.020 [0.01, 0.06] | 0.906, 0.906 | 1.028 |
| persistent volatility, half-life 20 | 0.255 (0.033) | 0.360 (0.062) | -0.078 (0.011) | 0.200 [0.14, 0.27] | 0.909, 0.909 | 0.992 |
| months missing at random | -0.002 (0.001) | -0.002 (0.006) | 0.000 (0.001) | 0.007 [0.00, 0.04] | 0.899, 0.899 | 1.005 |
| worst months unreported | 0.005 (0.002) | 0.008 (0.007) | -0.000 (0.001) | 0.007 [0.00, 0.04] | 0.901, 0.901 | 0.995 |
| published because t exceeds 1.96 | -0.004 (0.002) | -0.002 (0.002) | 0.001 (0.000) | 0.007 [0.00, 0.04] | 0.899, 0.899 | 1.005 |
| decline spread over ten years | 0.009 (0.003) | 0.052 (0.015) | -0.010 (0.003) | 0.027 [0.01, 0.07] | 0.899, 0.899 | 1.005 |
| little dispersion, half-life 20 | 0.006 (0.002) | 0.008 (0.012) | -0.001 (0.002) | 0.073 [0.04, 0.13] | 0.899, 0.899 | 1.003 |
| half never drift, the rest at 20 or 5 years | 0.028 (0.007) | 0.091 (0.032) | -0.017 (0.006) | 0.040 [0.02, 0.08] | 0.899, 0.899 | 1.005 |

The gains are small. At a half-life of 20 years the joint log score rises by 0.125 thousandths per anomaly-month, and the squared error falls by a few hundredths of a percent. A test on the score difference alone supports the gain in 20 percent of the panels where the test of H1 finds the added information in 63. Where nothing drifts, estimating a drift costs next to nothing, because its estimated rate is close to zero. The predictive intervals cover between 89.9 and 91.2 percent, for a nominal 90.

## Recovery

Estimates are those of January 2015. Each cell gives bias and root mean squared error where the process has a true value for the parameter, and the mean estimate elsewhere.

| Process | True gamma | Median gamma [10%, 90%] | gamma | Category sd | Own sd | s | p |
|---|---|---|---|---|---|---|---|
| constant expected returns | 0.0000 | 0.0005 [0.0000, 0.0048] | +0.0016, 0.0028 | +0.000, 0.012 | +0.001, 0.005 | -0.001, 0.065 | -0.004, 0.052 |
| half-life of 50 years | 0.0139 | 0.0144 [0.0075, 0.0222] | +0.0007, 0.0057 | -0.000, 0.011 | +0.001, 0.005 | +0.002, 0.065 | +0.003, 0.059 |
| half-life of 20 years | 0.0347 | 0.0376 [0.0235, 0.0517] | +0.0030, 0.0120 | -0.003, 0.012 | +0.001, 0.005 | +0.003, 0.071 | +0.005, 0.063 |
| half-life of 7 years | 0.0990 | 0.1052 [0.0734, 0.1389] | +0.0090, 0.0272 | +0.000, 0.010 | +0.001, 0.006 | +0.004, 0.069 | -0.001, 0.071 |
| one break for 40 percent of series | 0.0000 | 0.0063 [0.0011, 0.0138] | mean 0.007 | mean 0.047 | mean 0.070 | mean 0.260 | mean 0.578 |
| common premium switches between two levels | 0.0000 | 0.0067 [0.0016, 0.0123] | mean 0.007 | mean 0.061 | mean 0.070 | mean 0.256 | mean 0.578 |
| independent turbulent months | 0.0000 | 0.0003 [0.0000, 0.0035] | +0.0012, 0.0019 | -0.000, 0.011 | +0.001, 0.005 | +0.003, 0.048 | -0.001, 0.039 |
| heavy tails by anomaly | 0.0000 | 0.0007 [0.0000, 0.0054] | +0.0019, 0.0033 | +0.001, 0.010 | +0.001, 0.005 | -0.006, 0.068 | +0.001, 0.052 |
| correlation switches between two levels | 0.0000 | 0.0006 [0.0000, 0.0049] | mean 0.002 | mean 0.047 | mean 0.070 | mean 0.262 | mean 0.585 |
| persistent volatility | 0.0000 | 0.0005 [0.0000, 0.0025] | +0.0009, 0.0014 | -0.001, 0.011 | +0.000, 0.005 | -0.004, 0.046 | -0.002, 0.038 |
| persistent volatility, half-life 20 | 0.0347 | 0.0368 [0.0289, 0.0478] | +0.0029, 0.0080 | -0.000, 0.009 | +0.001, 0.004 | -0.002, 0.048 | -0.001, 0.047 |
| months missing at random | 0.0000 | 0.0001 [0.0000, 0.0047] | +0.0015, 0.0026 | -0.001, 0.012 | -0.000, 0.006 | +0.002, 0.063 | +0.000, 0.054 |
| worst months unreported | 0.0000 | 0.0000 [0.0000, 0.0038] | mean 0.001 | mean 0.051 | mean 0.078 | mean 0.212 | mean 0.468 |
| published because t exceeds 1.96 | 0.0000 | 0.0000 [0.0000, 0.0179] | mean 0.007 | mean 0.004 | mean 0.038 | mean 0.105 | mean 0.088 |
| decline spread over ten years | 0.0000 | 0.0015 [0.0000, 0.0066] | mean 0.002 | mean 0.047 | mean 0.070 | mean -0.021 | mean 0.295 |
| little dispersion, half-life 20 | 0.0347 | 0.0449 [0.0000, 0.3613] | +0.1693, 0.5865 | +0.000, 0.014 | +0.003, 0.011 | +0.008, 0.065 | -0.002, 0.069 |
| half never drift, the rest at 20 or 5 years | 0.0347 | 0.0237 [0.0139, 0.0367] | mean 0.025 | mean 0.047 | mean 0.068 | mean 0.256 | mean 0.570 |

The drift rate is recovered in order and in size when the model holds, with a small upward bias at short half-lives. Its root mean squared error at a half-life of 20 years, 0.0120, compares with a lower bound of 0.0093 for unbiased estimates (`docs/theory.md`, Section 6). With little dispersion the rate is poorly determined and can be very large. When half the anomalies never drift the estimate falls between zero and the rates of the others. When the decline after publication is gradual the published haircut is too small, because the model averages over anomalies at different points of the decline.

## Secondary versions of the test

The preregistration reports two more versions of H1 beside the primary one.

| Process | Yearly t | Moving-block bootstrap, 6 months | Precision-weighted |
|---|---|---|---|
| constant expected returns | 0.013 [0.00, 0.05] | 0.027 [0.01, 0.07] | 0.013 [0.00, 0.05] |
| half-life of 50 years | 0.353 [0.28, 0.43] | 0.420 [0.34, 0.50] | 0.353 [0.28, 0.43] |
| half-life of 20 years | 0.627 [0.55, 0.70] | 0.740 [0.66, 0.80] | 0.627 [0.55, 0.70] |
| half-life of 7 years | 0.653 [0.57, 0.72] | 0.740 [0.66, 0.80] | 0.653 [0.57, 0.72] |
| one break for 40 percent of series | 0.207 [0.15, 0.28] | 0.240 [0.18, 0.31] | 0.207 [0.15, 0.28] |
| common premium switches between two levels | 0.073 [0.04, 0.13] | 0.073 [0.04, 0.13] | 0.073 [0.04, 0.13] |
| independent turbulent months | 0.027 [0.01, 0.07] | 0.007 [0.00, 0.04] | 0.020 [0.01, 0.06] |
| heavy tails by anomaly | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] |
| correlation switches between two levels | 0.020 [0.01, 0.06] | 0.013 [0.00, 0.05] | 0.007 [0.00, 0.04] |
| persistent volatility | 0.007 [0.00, 0.04] | 0.007 [0.00, 0.04] | 0.013 [0.00, 0.05] |
| persistent volatility, half-life 20 | 0.880 [0.82, 0.92] | 0.920 [0.87, 0.95] | 0.920 [0.87, 0.95] |
| months missing at random | 0.007 [0.00, 0.04] | 0.013 [0.00, 0.05] | 0.007 [0.00, 0.04] |
| worst months unreported | 0.047 [0.02, 0.09] | 0.093 [0.06, 0.15] | 0.053 [0.03, 0.10] |
| published because t exceeds 1.96 | 0.007 [0.00, 0.04] | 0.014 [0.00, 0.05] | 0.007 [0.00, 0.04] |
| decline spread over ten years | 0.067 [0.04, 0.12] | 0.107 [0.07, 0.17] | 0.073 [0.04, 0.13] |
| little dispersion, half-life 20 | 0.107 [0.07, 0.17] | 0.107 [0.07, 0.17] | 0.107 [0.07, 0.17] |
| half never drift, the rest at 20 or 5 years | 0.253 [0.19, 0.33] | 0.313 [0.24, 0.39] | 0.253 [0.19, 0.33] |

Over the six driftless processes the bootstrap supports H1 in 1.2 percent of the panels and the weighted version in 1.1 percent. The bootstrap finds drift more often, and the study with known hyperparameters shows that it also exceeds its nominal level when revisions are not close to zero (`docs/inference_study.md`). Weighting months helps when volatility is persistent. It needs noise that is symmetric given the weights and stays secondary.

The null distribution of the likelihood ratio depends on the noise. The 95th percentile under Gaussian noise of constant size is exceeded by 10.7 percent of the panels with turbulent months, 8.0 percent of those with heavy tails and 5.3 percent of those with persistent volatility. The null draws therefore use resampled residual months and pass through the whole estimation.

## What the drift is worth

The gain can be computed exactly for a balanced panel with known hyperparameters (Proposition 6 of `docs/theory.md`). The table uses 40 years of history and the variances and correlations above. The right column applies the publication haircut to the month being forecast.

| Half-life, years | Loading 1 | Loading 0.42 |
|---|---|---|
| 200 | 0.03 | 0.01 |
| 100 | 0.10 | 0.02 |
| 50 | 0.29 | 0.05 |
| 20 | 0.79 | 0.14 |
| 10 | 1.19 | 0.21 |
| 7 | 1.29 | 0.23 |
| 3 | 1.18 | 0.21 |
| 1 | 0.88 | 0.15 |

The gain is largest at a half-life of about seven years. Slower drift leaves the static model nearly right, and faster drift cannot be followed. After publication the gain falls by a factor of five or more, and this limits what any holdout made of published anomalies can show.

## Limits

The processes are chosen by hand, and the real one may differ from all of them. The simulated breaks, switches and correlations have one setting each. Rates near 2.5 percent are known to about one percentage point in a single process. The rate of H4 is that of the warp-speed method, which pools null draws over panels, and not of a full bootstrap within each panel.

The tables are written by `scripts/process_study.py` and `scripts/process_report.py`. `results/processes_panels.csv` has one line per panel, `results/processes_manifest.jsonl` holds the commands, commits and versions of the runs, and each panel has its own random stream, so any single one can be drawn again.

## References

Giacomini, R., Politis, D. N. and White, H. (2013). A warp-speed method for conducting Monte Carlo experiments involving bootstrap estimators. *Econometric Theory* 29(3), 567-589.

McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1), 5-32.
