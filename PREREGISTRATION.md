# Preregistration

Version 0.1, 28 December 2026. Draft, not frozen. No return of any anomaly has been downloaded or fitted. The figures in Section 7 come from synthetic panels.

## 1. Question

Published stock market anomalies earned high average returns in the samples that made them known. This study asks whether their expected returns drift, and whether a forecaster who models the drift, and estimates its rate from past data only, predicts later returns better than one who shrinks the same history under constant expected returns.

The unit of analysis is the long-short portfolio. Nothing here speaks about single stocks. No trading cost, capacity or implementation shortfall is modelled, so no result will be described as a tradable profit.

## 2. Data

Returns are the monthly long-short returns of the 212 predictors in the Open Source Asset Pricing release 2026.10 (Chen and Zimmermann, 2022), built as in the original papers and signed so that the original sample has a positive mean. The dataset card on Hugging Face gives the licence as CC BY 4.0. The files are read at run time from the branch of that release, their SHA-256 digests are recorded, and no return is stored in the repository. Sample years, publication years and economic categories come from the documentation file of the same project, pinned by digest in `src/anomdrift/metadata.py`. Factor returns from the Kenneth French data library enter one robustness check. That library does not allow redistribution in any form, so they too are only read at run time.

Months run from January 1963 to December 2025. Each return is divided by a volatility known a month earlier: the square root of an exponentially weighted average of past squared returns with decay 0.97 per month, the value RiskMetrics (1996) uses for monthly data, started on the first 24 months, which are then dropped. The constant is fixed by convention and not tuned. Differences in log score between methods are the same for scaled and unscaled returns, because every method uses the same scale. A month in which a series is missing contributes nothing for that series.

An anomaly may be forecast from the January after its year of publication, provided it then has at least 60 scaled months. Before that date a forecaster could not have known that this anomaly, among all those one might have tried, would be the one printed. Its appearance in the data set already reveals that its sample mean was high. The rule costs most of the early data: 13 of the 212 anomalies were published by the end of 1989, 84 by the end of 2004, 206 by the end of 2014, and only 28 percent of the anomaly-years between 1990 and 2009 fall after publication. Once an anomaly is admitted, its whole history is used, including the sample of the original paper, and the haircut $`s`$ carries the selection in that sample.

## 3. Periods

Development covers forecasts for 1990 to 2009. Every design choice still open is settled there. Validation covers 2010 to 2014 and is run once, to confirm that the code does what it says, after which nothing changes. The holdout covers January 2015 to December 2025, 132 months, and is run once after this document is frozen.

The holdout is unused by this study, but it is not unknown to its author. Work that uses the same data has reported that average anomaly returns after 2005 are much lower than before (Chen and Welch, 2026). The hypotheses are therefore about forecasts relative to a static model that has its own publication haircut and learns from the same decline, and not about the level of returns.

## 4. Models

The drifting model is defined in `docs/theory.md`, Section 1. Expected returns, in units of monthly Sharpe ratio, follow a stationary first-order process around a common mean with persistence $`\phi = e^{-\gamma}`$ per year. The prior covariance has a market-wide, a category and an individual part, and loadings lower the expected return by a share $`s`$ after the original sample and by $`p`$ after publication. The hyperparameters $`(v_c, v_o, \gamma, s, p)`$ maximise the marginal likelihood of the data known on the first of January of each forecast year. The market-wide variance is set equal to the category variance, because a single market-wide path cannot identify it. The categories are the 34 economic labels in the documentation file. They were assigned without using return correlations, which clusters estimated on the full sample would not satisfy. An anomaly labelled "other" is its own category.

The static model is the same with $`\gamma = 0`$. It keeps its haircuts, which makes it a harder opponent than shrinkage alone.

All methods receive the same description of noise, estimated each January from deviations around calendar-year means. It has a covariance matrix, with correlations shrunk towards one value within and one value across categories (Schäfer and Strimmer, 2005), and one weight per month that measures how turbulent the month was across all anomalies. The weights matter: without them a turbulent month looks like a movement in expected returns, and a model with drift is favoured even when there is none. Neither estimate depends on whether expected returns drift from year to year.

Six simpler rules complete the comparison: a zero forecast; the anomaly's own expanding mean; its original-sample mean cut by a decline estimated on all anomalies published so far, after McLean and Pontiff (2016); static shrinkage without haircuts; the average return of anomalies that pass the Benjamini and Hochberg (1995) procedure at a false discovery rate of 5 percent, with zero for the others; and static shrinkage on exponentially weighted history, after Marrow and Nagel (2024). The last has one tuning parameter, a half-life chosen on development data from ten values between 1 and 40 years. The drifting and static models have none.

## 5. Hypotheses

Let $`m^s_t`$ and $`m^d_t`$ be the static and drifting forecasts, $`d_t = m^d_t - m^s_t`$, $`e_t = y_t - m^s_t`$, and

```math
\beta = \frac{\sum_t \mathrm E\, d_t^\top C_t^{-1} e_t}{\sum_t \mathrm E\, d_t^\top C_t^{-1} d_t}.
```

A value of zero means that the revisions made by the drifting model carry no information. One means that they come true on average. One half is the break-even point at which using them in full leaves the weighted squared error unchanged (Proposition 5 of the theory notes).

**H1, primary.** On the holdout, $`\beta > 0`$. It is supported if the two-sided 95 percent interval of Section 6 lies above zero.

**H2, tested only if H1 is supported.** On the holdout, $`\beta > \tfrac12`$, that is, the drifting forecast has the lower weighted squared error. The fixed order keeps the error rate of the pair at 5 percent without a correction. The difference in joint log predictive density is reported beside it with the same kind of interval.

**H3.** For the average scaled return over the following twelve months, the drifting model has lower mean squared error than each of the six simpler rules. Six one-sided tests on the monthly series of differences, with Holm's correction.

**H4.** Expected returns drift: the likelihood ratio statistic of $`\gamma = 0`$ on all data known in January 2015 exceeds the 95th percentile of its simulated null distribution. The parameter is on the boundary under the null, so no $`\chi^2`$ table applies. The null distribution comes from 999 panels drawn from the fitted static model with the same dates and missing months. Their noise is made of whole months of standardised residuals drawn from the data, because in the simulations a null distribution from Gaussian noise let the test reject too often when single anomalies had heavy tails. This test needs no holdout data.

The estimate of $`\gamma`$ can be exactly zero. If it is zero in every holdout year, the two forecasts coincide, $`\beta`$ is not defined, and H1 counts as not supported.

Each outcome has a reading fixed in advance. If H1 is supported, drift is detectable in forecasts out of sample. If the interval for $`\beta`$ lies wholly below one half, modelling drift in this way does not improve on constant expected returns at a monthly frequency, and that is the finding. If the interval contains both zero and one half, the holdout does not decide the matter, and the report says so in those words and gives the smallest $`\beta`$ it could have detected.

## 6. Inference

For a given $`\beta_0`$ the monthly terms $`u_t = d_t^\top C_t^{-1}e_t - \beta_0\, d_t^\top C_t^{-1}d_t`$ are resampled in moving blocks of 12 months, 10,000 times, and the interval for $`\beta`$ is the set of $`\beta_0`$ for which the 95 percent interval of the mean of $`u_t`$ contains zero. Intervals with blocks of 6 and 24 months are reported beside it. The seed is 20150101. Months, not anomaly-months, are the resampling unit, since anomalies move together. A version of the slope that weights each month by its realised calmness is reported as a secondary figure. It needs symmetric noise to be valid, which the primary version does not.

## 7. Power

Power was measured on synthetic panels with the start dates, sample ends, publication years and categories of the 212 anomalies, a mean monthly Sharpe ratio of 0.15 in the original sample, standard deviations of 0.05 between categories and 0.07 between anomalies, and haircuts of 26 and 58 percent. These values were set by hand to be plausible and were not fitted to anything. Each panel was estimated on what is known in January 2015 and scored month by month to December 2025. Details and intervals are in `docs/simulation_study.md`.

| Half-life of deviations | Noise | Panels | H1 supported | H2 supported |
|---|---|---|---|---|
| no drift | three kinds | 160 | 0.02 | 0.01 |
| 50 years | Gaussian | 40 | 0.45 | 0.15 |
| 20 years | Gaussian | 40 | 0.75 | 0.30 |
| 7 years | Gaussian | 40 | 0.82 | 0.40 |
| 20 years | turbulent months | 40 | 0.82 | 0.30 |
| 20 years | heavy tails by anomaly | 40 | 0.65 | 0.25 |

The holdout can detect drift with a half-life of about twenty years or less in roughly two to four cases out of five, and it will often fail to show that using the drift lowers the error, even when it does. The reason is the haircut. An anomaly that keeps 42 percent of its expected return keeps 18 percent of the variance that a forecaster could track. This is known before the data are seen and is the reason for the order of H1 and H2 and for the third reading in Section 5. With 40 panels per row the standard error of an entry is up to 0.08.

## 8. Secondary analyses

Calibration of the predictive densities is reported through the probability integral transform and the coverage of 90 percent intervals. A further check refits the hyperparameters on a random 80 percent of the anomalies and forecasts the other 20 percent, on development data only.

To ask whether drift is concentrated after publication, $`\gamma`$ is estimated twice, once from original-sample months only and once from post-publication months only, and the difference is compared with its distribution in panels simulated with one common $`\gamma`$. One rate per stage inside a single model is not used, because the prior covariance would then not be guaranteed to stay positive semidefinite.

The ablations change one element at a time: no category term; $`v_g = 0`$ and $`v_g`$ free; no haircuts in either model; a random walk in place of the stationary process; drift in monthly steps; a diagonal noise covariance; returns adjusted for the five Fama and French (2015) factors; value-weighted decile portfolios in place of the original constructions. They are descriptive, and none can change the verdict on H1.

## 9. What will be reported

All hypotheses, whatever their sign. Every departure from this document, with its date and reason. The data release and the digests of the files used. The holdout is run once. If a defect is found afterwards, the first result stays in the report next to the corrected one.

## 10. Before this document can be frozen

The data pipeline and the six rules have to exist and pass their tests, the half-life of the exponential rule has to be chosen, and the noise model has to be checked against development data, since the power figures assume a correlation structure that was set by hand.

## References

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B* 57, 289-300.

Chen, A. Y. and Welch, I. (2026). What useful alphas? arXiv 2607.06502.

Chen, A. Y. and Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review* 11(2), 207-264.

Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1), 291-311.

Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1-22.

Jensen, T. I., Kelly, B. and Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance* 78(5), 2465-2518.

Marrow, B. and Nagel, S. (2024). Real-time discovery and tracking of return-based anomalies. Working paper, October 2024.

McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1), 5-32.

RiskMetrics (1996). *Technical Document*, 4th edition. J.P. Morgan and Reuters.

Schäfer, J. and Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Statistical Applications in Genetics and Molecular Biology* 4(1), article 32.

Shephard, N. G. and Harvey, A. C. (1990). On the probability of estimating a deterministic component in the local level model. *Journal of Time Series Analysis* 11(4), 339-347.

Smith, S. C. and Timmermann, A. (2022). Have risk premia vanished? *Journal of Financial Economics* 145(2), 553-576.
