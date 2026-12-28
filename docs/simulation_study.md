# Simulation study

The study asks three things before any real return is read. Does the estimator recover the drift rate at the size of the real panel? Does the planned test stay quiet when there is no drift? And how often would it find drift that is there?

## Design

Each synthetic panel has the 212 anomalies of the documentation file, with their sample years, publication years and economic categories, over January 1963 to December 2025. Returns are drawn from the model in `docs/theory.md` with a common mean of 0.15 monthly Sharpe units, standard deviations of 0.05 for the market-wide and category parts and 0.07 for the individual part, and haircuts of 0.26 and 0.58, the declines reported by McLean and Pontiff (2016). Noise is correlated 0.5 within and 0.05 across categories. The drift rate takes four values, no drift and half-lives of 50, 20 and 7 years. Three kinds of noise are used: Gaussian, Student with five degrees of freedom and one scale for the whole month, and Student with a separate scale for each anomaly and month. These settings are plausible values chosen by hand. They are not estimates.

For each panel the noise, the static model and the drifting model are estimated on what a forecaster holds in January 2015, that is, the history of the 206 anomalies published by then. The two models then forecast every month of 2015 to 2025, with the noise estimated again and newly published anomalies added each January. Hyperparameters stay at their 2015 values here, where the study itself will estimate them again each year. All 360 pairs of fits converged. The optimiser was started from one drift rate per panel. On eight panels of the same size, starts from six rates between 0.001 and 1 agreed within 0.006 in log density, and a profile of the criterion found no higher point (`results/numerics.json`).

## Recovery

Standard deviations across panels are in parentheses and 95 percent Wilson intervals in square brackets. The critical value of the likelihood ratio, 1.80, is the 95th percentile of the first row, so the 0.05 there holds by construction. With 80 panels it is known only roughly. Resampling the panels puts it between 1.0 and 2.1.

| Half-life | Panels | True gamma | Median estimate [10%, 90%] | At zero | Cluster sd (true 0.05) | Own sd (true 0.07) | s (true 0.26) | p (true 0.58) | LR test rejects static |
|---|---|---|---|---|---|---|---|---|---|
| none | 80 | 0.0000 | 0.0001 [0.0000, 0.0033] | 0.45 | 0.046 (0.014) | 0.072 (0.005) | 0.257 (0.056) | 0.575 (0.052) | 0.05 [0.02, 0.12] |
| 50 years | 40 | 0.0139 | 0.0154 [0.0068, 0.0254] | 0.05 | 0.052 (0.012) | 0.070 (0.005) | 0.260 (0.061) | 0.574 (0.053) | 0.93 [0.80, 0.97] |
| 20 years | 40 | 0.0347 | 0.0392 [0.0256, 0.0515] | 0.00 | 0.049 (0.010) | 0.070 (0.005) | 0.271 (0.069) | 0.561 (0.054) | 1.00 [0.91, 1.00] |
| 7 years | 40 | 0.0990 | 0.1002 [0.0781, 0.1383] | 0.00 | 0.050 (0.011) | 0.071 (0.006) | 0.279 (0.077) | 0.591 (0.069) | 1.00 [0.91, 1.00] |
| none, turbulent months | 40 | 0.0000 | 0.0006 [0.0000, 0.0033] | 0.35 | 0.052 (0.011) | 0.069 (0.005) | 0.252 (0.037) | 0.581 (0.037) | 0.25 [0.14, 0.40] |
| 20 years, turbulent months | 40 | 0.0347 | 0.0362 [0.0269, 0.0464] | 0.00 | 0.053 (0.008) | 0.070 (0.004) | 0.264 (0.055) | 0.581 (0.045) | 1.00 [0.91, 1.00] |
| none, heavy tails by anomaly | 40 | 0.0000 | 0.0020 [0.0000, 0.0058] | 0.33 | 0.054 (0.013) | 0.068 (0.005) | 0.247 (0.067) | 0.578 (0.056) | 0.17 [0.09, 0.32] |
| 20 years, heavy tails by anomaly | 40 | 0.0347 | 0.0393 [0.0260, 0.0520] | 0.00 | 0.047 (0.014) | 0.071 (0.006) | 0.251 (0.056) | 0.573 (0.069) | 1.00 [0.91, 1.00] |

The drift rate is recovered in order and in size, and all other parameters are centred on their true values. Their spread is close to the smallest that the data allow. The standard deviations of 0.056 for $`s`$ and 0.052 for $`p`$ in the first row compare with bounds of 0.055 and 0.047 at the same dates (`docs/theory.md`, Section 6). In almost half of the panels without drift the estimate is exactly zero, which a parameter on the boundary allows. A half-life of 50 years is told apart from none in more than nine panels out of ten.

The critical value from Gaussian noise is too small for the other kinds. It is exceeded by 25 percent of driftless panels with turbulent months and by 17 percent of those with heavy tails by anomaly, whose own 95th percentiles are 4.0 and 3.4. A null distribution has to be drawn with noise like that of the data. This is why the study draws it from resampled residual months and puts every draw through the whole estimation.

## Forecasts

Root B is the expected size of the $`z`$ statistic for a slope of zero when the drifting model is right (`docs/theory.md`, Section 4). Slopes and score gains are tested with the yearly $`t`$ test at a one-sided level of 0.025. A set is bounded if the 95 percent confidence set for the slope is a finite interval. Scores are per anomaly-month and multiplied by one thousand.

| Half-life | Median root B | Median slope | Bounded set | Slope above 0 | Slope above 1/2 | Joint score gain x1000 (s.e.) | Joint gain above 0 | Same, true parameters |
|---|---|---|---|---|---|---|---|---|
| none | 0.02 | -0.06 | 0.74 | 0.00 [0.00, 0.05] | 0.00 [0.00, 0.05] | -0.002 (0.001) | 0.01 [0.00, 0.07] | 0.000 |
| 50 years | 1.97 | 0.89 | 1.00 | 0.33 [0.20, 0.48] | 0.12 [0.05, 0.26] | 0.055 (0.012) | 0.12 [0.05, 0.26] | 0.074 |
| 20 years | 2.82 | 0.94 | 1.00 | 0.62 [0.47, 0.76] | 0.17 [0.09, 0.32] | 0.134 (0.018) | 0.20 [0.10, 0.35] | 0.194 |
| 7 years | 2.81 | 1.01 | 1.00 | 0.75 [0.60, 0.86] | 0.33 [0.20, 0.48] | 0.169 (0.020) | 0.33 [0.20, 0.48] | 0.307 |
| none, turbulent months | 0.23 | 0.75 | 0.78 | 0.03 [0.00, 0.13] | 0.03 [0.00, 0.13] | 0.000 (0.003) | 0.03 [0.00, 0.13] | 0.000 |
| 20 years, turbulent months | 4.18 | 0.91 | 1.00 | 0.68 [0.52, 0.80] | 0.20 [0.10, 0.35] | 0.181 (0.025) | 0.20 [0.10, 0.35] | 0.227 |
| none, heavy tails by anomaly | 0.37 | -0.47 | 0.85 | 0.05 [0.01, 0.17] | 0.00 [0.00, 0.09] | -0.003 (0.003) | 0.05 [0.01, 0.17] | 0.000 |
| 20 years, heavy tails by anomaly | 2.68 | 0.88 | 1.00 | 0.50 [0.35, 0.65] | 0.17 [0.09, 0.32] | 0.127 (0.019) | 0.20 [0.10, 0.35] | 0.171 |

Without drift the test supported H1 in 3 panels of 160 and H2 in one, against a nominal rate of 2.5 percent. With drift at a half-life of 20 years or less it supported H1 in 50 to 75 percent of the panels and H2 in 17 to 33 percent. The gap between the two matches the theory, in which the second statistic is half as large. The slope is centred slightly below one, which is what estimated and not known hyperparameters would produce. The rates for H1 are below the 82 percent of `docs/inference_study.md`, where hyperparameters are known, the history is longer and every anomaly is present throughout.

In about a fifth of the panels without drift the confidence set is not a finite interval, because the estimated drift is zero or the revisions are tiny. That is the correct answer there. With drift every set was bounded.

Two secondary versions were run on the same panels. The moving-block bootstrap with blocks of 6 months supported H1 in 4 of the 160 driftless panels and in 62 to 82 percent of those with a half-life of 20 years or less. Weighting each month by its realised calmness gave H1 in 4 of the 160 and raised its support from 68 to 92 percent when months are turbulent. The weighted version stays secondary, because it needs noise that is symmetric given the weights.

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

The panels are drawn from the model that is fitted, apart from the tails of the noise. The figures therefore say how well the method works when its description of expected returns is right. They say nothing about whether real expected returns behave this way. With 40 panels a rate has a standard error of up to 0.08, which is enough to order the cells and not enough to certify the size of a test. Breaks, selection into publication, persistent volatility, changing correlations and yearly refits belong to the next phase of the work plan in `AUDIT.md`.

The tables are produced by `scripts/simulation_study.py` and `scripts/simulation_report.py`. Each panel has its own random stream, so any single one can be drawn again.
