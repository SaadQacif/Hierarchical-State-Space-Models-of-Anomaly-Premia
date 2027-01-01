# Preregistration

Version 1.0, 1 January 2027. Frozen. The file `FREEZE.json` records the digest of this document, of the returns and of the source code, and the holdout opens only for these three. Returns up to December 2009 have been used to settle the design, as Section 3 provides, and `docs/development_study.md` reports what they show. The validation period, 2010 to 2014, has been run once, and H4 has been tested on all data up to December 2014, both with version 0.5 of this document (commit 5cec38a) and reported in `docs/validation_study.md`. Nothing in the models, the estimators, the rules of comparison or the tests has changed since. Version 1.0 only settles which secondary analyses belong to this evaluation (Section 8) and records the checks made before the freeze (Section 10). No return from 2015 on has been read. The figures in Section 7 come from synthetic panels.

## 1. Question

Published stock market anomalies earned high average returns in the samples that made them known. This study asks whether their expected returns drift, and whether a forecaster who models the drift, and estimates its rate from past data only, predicts later returns better than one who shrinks the same history under constant expected returns.

The unit of analysis is the long-short portfolio. Nothing here speaks about single stocks. No trading cost, capacity or implementation shortfall is modelled, so no result will be described as a tradable profit.

## 2. Data

Returns are the monthly long-short returns of the 212 predictors in the Open Source Asset Pricing release 2026.10 (Chen and Zimmermann, 2022), built as in the original papers and signed so that the original sample has a positive mean. The dataset card on Hugging Face gives the licence as CC BY 4.0. The returns come from the file `PredictorPortsFull.parquet` of that release, rows with portfolio `LS`, in percent. It is read at run time, and no return is stored in the repository. Its SHA-256 digest, which begins with 76599d94 and equals the one that the publisher shows for the file, is recorded in `data_digests.json` and checked at every use. Sample years, publication years and economic categories come from the documentation file of the same project, pinned by digest in `src/anomdrift/metadata.py`. No other returns are used.

Months run from January 1963 to December 2025. Each return is divided by a volatility known a month earlier: the square root of an exponentially weighted average of past squared returns with decay 0.97 per month, the value RiskMetrics (1996) uses for monthly data, started on the first 24 months, which are then dropped. The mean is not subtracted, and a missing month leaves the variance as it was. The constant is fixed by convention and not tuned. Differences in log score between methods are the same for scaled and unscaled returns, because every method uses the same scale. A month in which a series is missing contributes nothing for that series.

An anomaly may be forecast from the January after its year of publication, provided it then has at least 60 scaled months. The code refuses to forecast an anomaly that fails either condition. Before that date a forecaster could not have known that this anomaly, among all those one might have tried, would be the one printed. Its appearance in the data set already reveals that its sample mean was high. The rule costs most of the early data: 13 of the 212 anomalies were published by the end of 1989, 84 by the end of 2004, 206 by the end of 2014, and only 28 percent of the anomaly-years between 1990 and 2009 fall after publication. Once an anomaly is admitted, its whole history is used, including the sample of the original paper, and the haircut $`s`$ carries the selection in that sample.

## 3. Periods

Development covers forecasts for 1990 to 2009. Every design choice still open is settled there. Validation covers 2010 to 2014 and is run once, to confirm that the code does what it says, after which nothing changes. The holdout covers January 2015 to December 2025, 132 months, and is run once after this document is frozen. The code enforces this. It refuses to read a month from 2015 on until a file records the digest of this document, and an edit of the document closes the holdout again. It also refuses to run the holdout a second time.

No outcome crosses from one period into the next. The monthly forecasts look one month ahead, and the forecasts of H3 are made on the first of January for the calendar year that begins, so every outcome ends in December of its own year. Estimation in a later period uses the returns of earlier ones, as a forecaster would, and no choice made in a later period returns to an earlier one.

The holdout is unused by this study, but it is not unknown to its author. Work that uses the same data has reported that average anomaly returns after 2005 are much lower than before (Chen and Welch, 2026). The hypotheses are therefore about forecasts relative to a static model that has its own publication haircut and learns from the same decline, and not about the level of returns.

## 4. Models

The drifting model is defined in `docs/theory.md`, Section 1. Expected returns, in units of monthly Sharpe ratio, follow a stationary first-order process around a common mean with persistence $`\phi = e^{-\gamma}`$ per year. The prior covariance has a market-wide, a category and an individual part, and loadings lower the expected return by a share $`s`$ after the original sample and by $`p`$ after publication. Both models also have a shock that is common to the months of one calendar year and gone by the next, with covariance $`\kappa C/12`$. It absorbs the excess variance that weak dependence between months adds to a yearly average, which would otherwise be read as fast drift. The hyperparameters $`(v_c, v_o, \gamma, s, p, \kappa)`$ maximise the marginal likelihood of the data known on the first of January of each forecast year. The market-wide variance is set equal to the category variance, because the data say almost nothing about it: without drift its information is bounded however many anomalies and years there are (Proposition 10 of the theory notes), and with drift one market-wide path has to supply it. This is an assumption, and two ablations drop it. The categories are the 34 economic labels in the documentation file. They were assigned without using return correlations, which clusters estimated on the full sample would not satisfy. An anomaly labelled "other" is its own category.

Each January the search for the maximum starts from the optimum of the January before. The first one starts from fixed values. The drifting search never ends below the static one, and both stop at a tolerance of $`10^{-5}`$ in log density.

The static model is the same with $`\gamma = 0`$. It keeps its haircuts and its yearly shocks, which makes it a harder opponent than shrinkage alone.

The two haircuts describe average declines after two dates. They are not a model of how papers are selected and carry no causal claim (Section 7 of the theory notes).

All methods receive the same description of noise, estimated each January from deviations around calendar-year means. It has a covariance matrix, one weight per month that measures how turbulent the month was across all anomalies, and a tail index. Covariances are computed pair by pair from the months both series share, and correlations are then shrunk towards one value within and one value across categories (Schäfer and Strimmer, 2005), which keeps the matrix positive definite. Last, all correlations are multiplied by $`1-\lambda`$, with the share $`\lambda`$ chosen each January among eight values between 0 and 0.5 by cross-validation over five sets of past years (Section 1.1 of the theory notes). Many anomalies are close variants of each other, and without this step the variance of the differences between them is understated. The tail index is estimated by maximum likelihood together with the weights. Pairwise estimation with shrinkage was chosen over the EM algorithm for missing data, whose error is at most six percent lower in the comparison of `results/covariance.md`, because it has no iteration to converge and no likelihood in which hundreds of yearly means are incidental parameters. The weights matter: without them a turbulent month looks like a movement in expected returns, and a model with drift is favoured even when there is none.

Six simpler rules complete the comparison. The first forecasts zero. The second uses the anomaly's own average over all months so far. The third takes the average of the original sample and keeps the share that published anomalies have kept so far, which is the slope through the origin of post-publication on original-sample averages, weighted by months, over the anomalies with at least twelve months of both (after McLean and Pontiff, 2016). The fourth is static shrinkage without haircuts. The fifth uses the own average for anomalies that pass the Benjamini and Hochberg (1995) procedure at a false discovery rate of 5 percent and zero for the others. The sixth is static shrinkage without haircuts on a history whose precision halves every few years, after Marrow and Nagel (2024). It has one tuning parameter, a half-life chosen on development data from ten values between 1 and 40 years as the one with the lowest average yearly squared error. The development data choose 2 years. This rule has no yearly shocks, since the discount takes their place. The drifting and static models have no tuning parameter. Every rule sees the same anomalies, months, month weights and noise covariance, and every average uses the month weights. The rules are in `src/anomdrift/baselines.py`.

## 5. Hypotheses

Let $`m^s_t`$ and $`m^d_t`$ be the static and drifting forecasts, $`d_t = m^d_t - m^s_t`$, $`e_t = y_t - m^s_t`$, and

```math
\beta = \frac{\sum_t \mathrm E\, d_t^\top C_t^{-1} e_t}{\sum_t \mathrm E\, d_t^\top C_t^{-1} d_t}.
```

A value of zero means that the revisions made by the drifting model carry no information. One means that they come true on average. One half is the break-even point at which using them in full leaves the weighted squared error unchanged (Proposition 7 of the theory notes). The estimate of the ratio is biased in finite samples, so every statement is tested on a moment and not on the estimate (Proposition 8).

**H1, primary.** On the holdout, $`\sum_t\mathrm E\,a_t > 0`$ with $`a_t = d_t^\top C_t^{-1}e_t`$, which is $`\beta > 0`$.

**H2.** On the holdout, $`\sum_t\mathrm E(a_t - \tfrac12 b_t) > 0`$ with $`b_t = d_t^\top C_t^{-1}d_t`$, which is $`\beta > \tfrac12`$: the drifting forecast has the lower weighted squared error. The difference in joint log predictive density is reported beside it with the same kind of test.

**H3.** For the average scaled return of a calendar year, forecast on its first of January, the drifting model has lower mean squared error than each of the six simpler rules. The eleven yearly differences do not overlap. Six one-sided $`t`$ tests with ten degrees of freedom, with Holm's correction.

**H4.** Expected returns drift within the model: the likelihood ratio statistic of $`\gamma = 0`$ on all data known in January 2015 has a $`p`$-value of at most 0.025 under its simulated null distribution and exceeds 3.84, the 97.5th percentile of the mixture of zero and $`\chi^2_1`$ that would apply if the noise were known. The parameter is on the boundary under the null and the criterion uses an estimated noise covariance, so no $`\chi^2`$ table applies by itself. The second condition is there because the simulated ratio is zero in most panels, which makes its upper percentile small and hard to measure. It can only lower the rate of false rejections. The null distribution comes from 199 panels drawn from the fitted static model, yearly shocks included, with the same dates and missing months, each put through the whole estimation, noise included. The $`p`$-value is $`(1+k)/200`$ with $`k`$ the number of null ratios at or above the observed one, which is a valid $`p`$-value for any number of draws when the null distribution is right (Davison and Hinkley, 1997, Section 4.2). Their noise is made of whole months of residuals from the data, scaled by month sizes that are drawn in blocks of twelve months, as described in Section 8 of the theory notes. Gaussian noise would not do, because in the simulations its critical value is too low when months are turbulent or single anomalies have heavy tails. This test needs no holdout data. It was done on 1 January 2027: the ratio is 286.9, the $`p`$-value 0.005, and H4 is supported.

**Error control.** The confirmatory claims are H1, H2, the six comparisons of H3, and H4. H4 is tested alone at the one-sided level of 0.025. H1, H2 and H3 form a fixed sequence at 0.025: H2 is tested only if H1 is supported, and H3 only if H2 is, with Holm's correction inside H3. A fixed sequence makes an error only if it rejects the first true null in its order, so the sequence as a whole errs with probability at most 0.025, and by Bonferroni's inequality the chance of any false confirmatory claim is at most 5 percent if each test has its stated size (Bretz, Maurer, Brannath and Posch, 2009). H3 stands last on purpose. If using the drift does not lower the error relative to the static model, a win over simpler rules is due to shrinkage and not to drift. Tests that the sequence does not reach are reported as descriptive. Everything in Section 8 is descriptive.

The estimate of $`\gamma`$ can be exactly zero. If it is zero in every holdout year, the two forecasts coincide, $`\beta`$ is not defined, and H1 counts as not supported.

Each outcome has a reading fixed in advance. If H1 is supported, the revisions that the drifting model makes predict part of the static model's errors out of sample. That is evidence about forecasts. Drift in expected returns would produce it, and so could a single break, a haircut of the wrong form or priced risk that changes slowly. The wording of the report will not go beyond this. If the confidence set for $`\beta`$ lies wholly below one half, modelling drift in this way does not improve on constant expected returns at a monthly frequency, and that is the finding. If the set contains both zero and one half, the holdout does not decide the matter, and the report says so in those words. An unbounded set is reported as such and means that the revisions were too small or too concentrated to be judged.

## 6. Inference

For a given $`\beta_0`$ the monthly terms $`x_t = a_t - \beta_0 b_t`$ are averaged within each of the eleven calendar years, and a $`t`$ test with ten degrees of freedom is applied to the eleven averages (Ibragimov and Müller, 2010). H1 uses $`\beta_0 = 0`$ and H2 uses $`\beta_0 = \tfrac12`$, each one-sided at 0.025. The decisions come from these two tests and not from the shape of an interval. The 95 percent confidence set for $`\beta`$ collects the values that the two-sided test does not reject. It is the solution of a quadratic inequality and may be an interval, the whole line or the line without an open interval (Proposition 9 of the theory notes).

The test leaves dependence inside a year unrestricted and allows years to differ in variance. It assumes that yearly averages are close to independent and Gaussian, which is not proved for forecasts that learn from an expanding sample. Its size was therefore measured against nine bootstrap variants in nine processes, and it was the closest to nominal in each, with one-sided rates between 0.022 and 0.039 for a nominal 0.025 (`docs/inference_study.md`). The highest rates occur when volatility is persistent, which real returns are, so a $`p`$-value just below 0.025 will be described as borderline. In the study with yearly estimation the 95 percent sets held the population slope in 91 percent of the panels with half-lives of 20 and 7 years, so a set that excludes one half by a small margin will be described in the same way.

A moving-block bootstrap of the same moments, with blocks of 6 months, 9,999 draws and seed 20150101, is reported beside the test. So is a version of the slope that weights each month by its realised calmness. That version needs symmetric noise to be valid, which the primary one does not. Neither changes a decision. Months, not anomaly-months, are the unit throughout, since anomalies move together.

## 7. Power

Power was measured on synthetic panels drawn from the model fitted to the returns up to 2009, with the dates of the 212 anomalies, whole months of real residuals and the full procedure planned for 2015 to 2025. Intervals in parentheses are exact 95 percent intervals. Details are in `docs/development_study.md`.

| Expected returns | Panels | H1 supported | H2 supported | H4 rejects | Median rate found |
|---|---|---|---|---|---|
| constant | 40 | 0.00 (0.00 to 0.09) | 0.00 (0.00 to 0.09) | 0.00 (0.00 to 0.09) | 0.000 |
| drift, half-life of 100 years | 20 | 1.00 (0.83 to 1.00) | 0.95 (0.75 to 1.00) | 1.00 (0.83 to 1.00) | 0.006 |
| drift at the estimated rate | 20 | 1.00 (0.83 to 1.00) | 1.00 (0.83 to 1.00) | 1.00 (0.83 to 1.00) | 0.031 |

The returns are less regular than these panels, whose confidence sets are about a third as wide as the one found in the returns. If the yearly terms of the holdout have the mean and variance of those of 1990 to 2009, H1 will be supported with probability 0.53 and H2 with probability 0.11. This is the figure to go by. The holdout can therefore well fail to decide, and it will usually fail to show that using the drift lowers the error, even when it does. This is known in advance and is the reason for the order of H1 and H2 and for the third reading in Section 5.

The behaviour under other processes was measured with version 0.4 of this specification, which has no yearly shock and no specific share, on synthetic panels with the start dates, sample ends, publication years and categories of the 212 anomalies, a mean monthly Sharpe ratio of 0.15 in the original sample, standard deviations of 0.05 between categories and 0.07 between anomalies, and haircuts of 26 and 58 percent. These values were set by hand to be plausible and were not fitted to anything. Noise and hyperparameters were estimated again on the first of January of each year from 2015 to 2025, as they will be on the real panel. There are 150 panels per process, so the standard error of an entry is at most 0.04. Details, intervals and all seventeen processes are in `docs/simulation_study.md`.

| Process | H1 supported | H2 supported | H4 rejects |
|---|---|---|---|
| six processes without drift, together | 0.013 | 0.011 | 0.030 |
| half-life of 50 years | 0.35 | 0.11 | 0.87 |
| half-life of 20 years | 0.63 | 0.16 | 1.00 |
| half-life of 7 years | 0.65 | 0.21 | 1.00 |
| persistent volatility, half-life 20 | 0.88 | 0.40 | 1.00 |
| half never drift, the rest at 20 or 5 years | 0.25 | 0.04 | 0.96 |
| little dispersion, half-life 20 | 0.11 | 0.07 | 0.23 |
| one break for 40 percent of series | 0.21 | 0.08 | 0.42 |
| common premium switches between two levels | 0.07 | 0.01 | 0.53 |
| decline spread over ten years | 0.07 | 0.03 | 0.20 |
| worst months unreported | 0.05 | 0.01 | 0.07 |
| published because t exceeds 1.96 | 0.01 | 0.01 | 0.03 |

H4 is much more powerful than H1, and the last rows show that it also rejects when the decline after publication is gradual, so a rejection of H4 alone will not be described as drift outside the model.

## 8. Secondary analyses

Everything in this section is descriptive. None of it can change the verdict on a hypothesis.

Calibration of the predictive densities is reported through the coverage of 90 percent intervals and through the squared distance of the returns from their forecast in units of the predictive covariance, divided by its dimension, whose target is one.

The variants change one element at a time, in both models: no category term; $`v_g = 0`$ and $`v_g`$ free; no haircuts; no yearly shocks; no specific share $`\lambda`$; neither of the two; a random walk with yearly variance $`2\gamma V`$ in place of the stationary process; uncorrelated noise. One more forecast stands for abrupt change. It is static shrinkage averaged over the date of a single common break, at which every deviation from the overall mean is drawn again from the prior. No break has prior probability one half, the rest is shared evenly over the dates with at least three years of data on each side, and the dates are weighted by their posterior probability given the static hyperparameters. All of them are in `src/anomdrift/ablations.py`, and `scripts/run_ablations.py` runs them after the main result, never before.

Four questions are outside this evaluation: whether the hyperparameters carry over to anomalies that were not used to estimate them, whether drift is concentrated after publication, and what happens with returns adjusted for the five factors of Fama and French (2015) or with value-weighted decile portfolios. No code for them existed at the freeze. Any later answer will be called exploratory.

## 9. What will be reported

All hypotheses, whatever their sign, in one document that is published in the repository with the result. A result that does not support a hypothesis is given the same place and the same detail as one that does, and a test that does not decide is called undecided in the words of Section 5. The machine-readable result, the monthly scores and the log of the run are stored with it. Every departure from this document is listed with its date and reason.

The holdout is run once. Every start and every end is written to `results/holdout_log.jsonl`, so a run that stops with an error is on record. Such a run may be repeated after the cause is removed, provided that no result was produced, and both attempts are reported. If a defect is found after the result, the first result stays in the report next to the corrected one.

## 10. Checks before the freeze

The following was verified on returns up to 2014 by `scripts/check_readiness.py`, with the record in `results/readiness.json`. When every raw return after June 2012 is replaced by an unrelated number before scaling, all monthly forecasts and scores up to that month are identical to the last bit, and so are the January forecasts of all eight methods. The same holds when the complete history of every anomaly that was not yet published is replaced. Returns scaled from a file that ends in 2009 equal the same rows of the longer panel. The January forecasts of both models agree to $`10^{-12}`$ with conditioning in one Gaussian vector of 4,945 returns, written without the filter. The stored results of the development and validation periods are reproduced exactly, and their $`p`$-values agree with those of a second program. The source code is the one that was committed before the validation run.

The evaluation was also rehearsed from start to finish on made-up returns for 2015 to 2025. It refuses to run without the freeze, with a changed source file, and a second time.

Two limits cannot be removed by any check. The returns come from the 2026 release, which was built from databases that have been revised since the months they describe, so a forecaster of 2015 would have held slightly different numbers. And the data set holds anomalies that its authors chose to replicate after the fact. The rule that an anomaly enters only after its year of publication removes the choice of a journal from the forecasts, and not the choice made by the authors of the data set.

## References

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B* 57, 289-300.

Bretz, F., Maurer, W., Brannath, W. and Posch, M. (2009). A graphical approach to sequentially rejective multiple test procedures. *Statistics in Medicine* 28(4), 586-604.

Chen, A. Y. and Welch, I. (2026). What useful alphas? arXiv 2607.06502.

Chen, A. Y. and Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review* 11(2), 207-264.

Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press.

Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1-22.

Ibragimov, R. and Müller, U. K. (2010). t-statistic based correlation and heterogeneity robust inference. *Journal of Business and Economic Statistics* 28(4), 453-468.

Marrow, B. and Nagel, S. (2024). Real-time discovery and tracking of return-based anomalies. Working paper, October 2024.

McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1), 5-32.

RiskMetrics (1996). *Technical Document*, 4th edition. J.P. Morgan and Reuters.

Schäfer, J. and Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Statistical Applications in Genetics and Molecular Biology* 4(1), article 32.
