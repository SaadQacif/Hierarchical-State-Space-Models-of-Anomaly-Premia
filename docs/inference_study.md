# Choice of the test for the revision slope

The confirmatory test concerns the mean of $`a_t - \beta_0 b_t`$ over 132 months, where $`a_t`$ and $`b_t`$ come from forecasts that react to past errors (`docs/theory.md`, Section 4). No theorem at hand covers this case exactly, so the test was chosen by its measured size. The candidates are a $`t`$ test on the eleven calendar-year averages (Ibragimov and Müller, 2010), the moving-block bootstrap (Künsch, 1989), the stationary bootstrap (Politis and Romano, 1994) and the dependent wild bootstrap (Shao, 2010), the last three with block or bandwidth lengths of 6, 12 and 24 months.

## Design

The panel is split into its independent modes (`docs/theory.md`, Section 3), with the categories of the 212 anomalies, category and market-wide standard deviations of 0.05, individual ones of 0.07 and noise correlations of 0.5 within and 0.05 across categories. The two forecasters learn on 52 years and are scored on the next eleven, in which expected returns carry the publication loading of 0.42. Both use fixed hyperparameters, so that eight thousand panels can be run for each of nine processes. The nine processes combine three questions. The truth has no drift, drift with a half-life of 20 years, or for 40 percent of the modes a single break at a random date. The drifting forecaster is right, revises too much, or hardly revises at all. The size of months is constant, independently turbulent with Student tails, or persistent with a monthly autocorrelation of 0.95 in log volatility.

The value tested in the size columns is the population slope, that is the ratio of averages over all eight thousand panels. In the process with small revisions the mean of the estimates is $`-0.122`$ while the population slope is $`-0.033`$, which shows the finite-sample bias of Proposition 8 at work.

## Result

The table gives the larger of the two one-sided rejection rates of the true slope at a nominal 2.5 percent. The standard error of an entry is about 0.002.

| Process | Yearly t | Moving 6 | Stationary 6 | Wild 6 | Moving 12 | Stationary 12 | Wild 12 | Moving 24 | Stationary 24 | Wild 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| no drift, calm | 0.024 | 0.030 | 0.034 | 0.031 | 0.041 | 0.045 | 0.037 | 0.058 | 0.068 | 0.051 |
| no drift, turbulent | 0.026 | 0.032 | 0.035 | 0.033 | 0.045 | 0.047 | 0.042 | 0.060 | 0.070 | 0.053 |
| no drift, persistent | 0.033 | 0.041 | 0.042 | 0.042 | 0.048 | 0.053 | 0.050 | 0.064 | 0.075 | 0.060 |
| no drift, small revisions | 0.039 | 0.046 | 0.048 | 0.048 | 0.054 | 0.059 | 0.056 | 0.073 | 0.085 | 0.067 |
| too fast a filter | 0.029 | 0.036 | 0.037 | 0.037 | 0.044 | 0.048 | 0.045 | 0.060 | 0.069 | 0.055 |
| drift, calm | 0.025 | 0.032 | 0.036 | 0.031 | 0.042 | 0.046 | 0.039 | 0.058 | 0.070 | 0.051 |
| drift, turbulent | 0.024 | 0.029 | 0.034 | 0.031 | 0.038 | 0.044 | 0.039 | 0.054 | 0.065 | 0.051 |
| drift, persistent | 0.038 | 0.047 | 0.050 | 0.050 | 0.056 | 0.061 | 0.055 | 0.077 | 0.087 | 0.069 |
| breaks, persistent | 0.034 | 0.039 | 0.043 | 0.041 | 0.047 | 0.051 | 0.046 | 0.062 | 0.073 | 0.057 |

The yearly $`t`$ test is the closest to its nominal level in every row. It is close to exact with calm or independently turbulent months and rejects up to 3.9 percent of the time when volatility is persistent. The bootstraps reject more often throughout, and more so with longer blocks. A likely reason is that eleven blocks of a year, or five of two years, estimate a long-run variance poorly, and unlike the $`t`$ test the bootstrap makes no allowance for that.

The better size has a price in power. With drift at a half-life of 20 years and hyperparameters known, the yearly test supports a slope above zero in 82 to 83 percent of the panels and the 12-month moving-block bootstrap in 89 to 90 percent. Part of that difference is the bootstrap's excess size. For a slope above one half the rates are 31 to 41 percent against 41 to 50 percent. The yearly $`t`$ test is the primary one. The moving-block bootstrap with 6-month blocks, the one closest to nominal size among the bootstraps in most rows, is reported beside it.

Under breaks, or with a filter that is too fast, the population slope is positive without the drifting model being right. The test then rejects a slope of zero in 35 to 40 percent of the panels, and it should, since the revisions do help. This is why a positive slope is read as evidence about forecasts and not about the process behind expected returns.

The full tables, with rejection rates for slopes of zero and one half under all ten methods, are in `results/inference.md`. They come from `scripts/inference_study.py` and `scripts/inference_report.py`.

## Limits

Hyperparameters and noise are given and not estimated here. The study with estimation, at the full size of the panel and with far fewer replications, is `docs/simulation_study.md`. The months of each panel share one volatility process, and correlations between anomalies do not change over time.
