# Simulation study

The study asks three things before any real return is read. Does the estimator recover the drift rate at the size of the real panel? Does the planned test stay quiet when there is no drift? And how often would it find drift that is there?

## Design

Each synthetic panel has the 212 anomalies of the documentation file, with their sample years, publication years and economic categories, over January 1963 to December 2025. Returns are drawn from the model in `docs/theory.md` with a common mean of 0.15 monthly Sharpe units, standard deviations of 0.05 for the market-wide and category parts and 0.07 for the individual part, and haircuts of 0.26 and 0.58, the declines reported by McLean and Pontiff (2016). Noise is correlated 0.5 within and 0.05 across categories. The drift rate takes four values, no drift and half-lives of 50, 20 and 7 years. Three kinds of noise are used: Gaussian, Student with five degrees of freedom and one scale for the whole month, and Student with a separate scale for each anomaly and month. These settings are plausible values chosen by hand. They are not estimates.

For each panel the noise, the static model and the drifting model are estimated on what a forecaster holds in January 2015, that is, the history of the 206 anomalies published by then. The two models then forecast every month of 2015 to 2025, with the noise estimated again and newly published anomalies added each January. Hyperparameters stay at their 2015 values here, where the study itself will estimate them again each year. All 360 pairs of fits converged. On eight panels the optimiser was started from three drift rates and not one, and the log likelihood improved by at most 0.002.

## Recovery

Standard deviations across panels are in parentheses and 95 percent Wilson intervals in square brackets. The critical value of the likelihood ratio, 2.77, is the 95th percentile of the first row, so the 0.05 there holds by construction.

| Half-life | Panels | True gamma | Median estimate [10%, 90%] | At zero | Cluster sd (true 0.05) | Own sd (true 0.07) | s (true 0.26) | p (true 0.58) | LR test rejects static |
|---|---|---|---|---|---|---|---|---|---|
| none | 80 | 0.0000 | 0.0017 [0.0000, 0.0052] | 0.34 | 0.047 (0.014) | 0.073 (0.005) | 0.256 (0.057) | 0.573 (0.053) | 0.05 [0.02, 0.12] |
| 50 years | 40 | 0.0139 | 0.0184 [0.0067, 0.0284] | 0.03 | 0.053 (0.012) | 0.071 (0.005) | 0.258 (0.061) | 0.570 (0.055) | 0.90 [0.77, 0.96] |
| 20 years | 40 | 0.0347 | 0.0421 [0.0262, 0.0552] | 0.00 | 0.050 (0.010) | 0.072 (0.005) | 0.267 (0.068) | 0.554 (0.054) | 1.00 [0.91, 1.00] |
| 7 years | 40 | 0.0990 | 0.1142 [0.0936, 0.1640] | 0.00 | 0.052 (0.012) | 0.075 (0.006) | 0.275 (0.076) | 0.582 (0.071) | 1.00 [0.91, 1.00] |
| none, turbulent months | 40 | 0.0000 | 0.0006 [0.0000, 0.0033] | 0.35 | 0.051 (0.011) | 0.069 (0.005) | 0.252 (0.037) | 0.581 (0.037) | 0.12 [0.05, 0.26] |
| 20 years, turbulent months | 40 | 0.0347 | 0.0362 [0.0269, 0.0464] | 0.00 | 0.053 (0.008) | 0.070 (0.004) | 0.264 (0.055) | 0.581 (0.045) | 1.00 [0.91, 1.00] |
| none, heavy tails by anomaly | 40 | 0.0000 | 0.0029 [0.0000, 0.0073] | 0.23 | 0.054 (0.013) | 0.068 (0.005) | 0.247 (0.066) | 0.577 (0.055) | 0.17 [0.09, 0.32] |
| 20 years, heavy tails by anomaly | 40 | 0.0347 | 0.0427 [0.0291, 0.0579] | 0.00 | 0.048 (0.015) | 0.072 (0.006) | 0.250 (0.057) | 0.570 (0.069) | 1.00 [0.91, 1.00] |

The drift rate is recovered in order and in size, with a tendency to come out a little high. All other parameters are centred on their true values. In a third of the panels without drift the estimate is exactly zero, which a parameter on the boundary allows. A half-life of 50 years is told apart from none in nine panels out of ten. When single anomalies have heavy tails the Gaussian critical value is too small, with 17 percent of driftless panels above it, which is why the study draws its null distribution from resampled residuals.

The month weights earn their place in the rows with turbulent months. The filter treats each month's noise as Gaussian with its own size, and the estimates there are as sharp as in the Gaussian rows.

## Forecasts

Root B is the expected size of the $`z`$ statistic for a slope of zero when the drifting model is right (`docs/theory.md`, Section 4). Intervals for the slope come from 12-month blocks. Scores are per anomaly-month and multiplied by one thousand.

| Half-life | Median root B | Median slope | Slope above 0 | Slope above 1/2 | Joint score gain x1000 (s.e.) | Joint gain above 0 | Same, true parameters |
|---|---|---|---|---|---|---|---|
| none | 0.31 | 0.35 | 0.00 [0.00, 0.05] | 0.00 [0.00, 0.05] | -0.003 (0.002) | 0.01 [0.00, 0.07] | 0.000 |
| 50 years | 2.23 | 0.85 | 0.45 [0.31, 0.60] | 0.15 [0.07, 0.29] | 0.056 (0.012) | 0.15 [0.07, 0.29] | 0.076 |
| 20 years | 3.08 | 0.90 | 0.75 [0.60, 0.86] | 0.30 [0.18, 0.45] | 0.133 (0.020) | 0.30 [0.18, 0.45] | 0.197 |
| 7 years | 3.01 | 0.96 | 0.82 [0.68, 0.91] | 0.40 [0.26, 0.55] | 0.173 (0.020) | 0.42 [0.29, 0.58] | 0.309 |
| none, turbulent months | 0.23 | 0.37 | 0.00 [0.00, 0.09] | 0.00 [0.00, 0.09] | 0.001 (0.003) | 0.00 [0.00, 0.09] | 0.000 |
| 20 years, turbulent months | 4.18 | 0.91 | 0.82 [0.68, 0.91] | 0.30 [0.18, 0.45] | 0.193 (0.026) | 0.33 [0.20, 0.48] | 0.239 |
| none, heavy tails by anomaly | 0.58 | -0.46 | 0.07 [0.03, 0.20] | 0.03 [0.00, 0.13] | -0.005 (0.004) | 0.05 [0.01, 0.17] | 0.000 |
| 20 years, heavy tails by anomaly | 2.83 | 0.83 | 0.65 [0.50, 0.78] | 0.25 [0.14, 0.40] | 0.128 (0.020) | 0.28 [0.16, 0.43] | 0.173 |

Without drift the slope test supported H1 in 3 panels of 160, all three in the row with heavy tails by anomaly, against a nominal rate of 2.5 percent. With drift at a half-life of 20 years or less, support ranges from 0.65 to 0.82. The slope itself is centred slightly below one, which is what estimated and not known hyperparameters would produce. The test for a gain in accuracy, whether through a slope above one half or through the log score, succeeds in 25 to 42 percent of the same panels. That matches the theory, in which its test statistic is half as large.

## What the drift is worth

The gain can be computed exactly for a balanced panel with known hyperparameters. The table uses 40 years of history and the variances and correlations of the simulations. The right column applies the publication haircut to the month being forecast.

| Half-life (years) | Joint score x1000, loading 1 | Same, loading 0.42 |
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

The panels are drawn from the model that is fitted, apart from the tails of the noise. The figures therefore say how well the method works when its description of expected returns is right. They say nothing about whether real expected returns behave this way. Breaks, persistent volatility and correlations that change over time are left for the development study, where the noise structure can be taken from data.

The tables are produced by `scripts/simulation_study.py` and `scripts/simulation_report.py`. Each panel has its own random stream, so any single one can be drawn again.
