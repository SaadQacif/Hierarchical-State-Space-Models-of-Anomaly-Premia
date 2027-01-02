# Technical audit

This is a living record of deficiencies in the mathematics, the statistics and the numerics of the study, what was done about each, and what remains. It is updated with every change that touches one of its entries. Severity is high if the defect could change a confirmatory conclusion, medium if it could change a reported figure or an interpretation, and low otherwise. Findings 1 to 20 rest on synthetic panels. Findings 21 to 23 come from returns up to December 2009, and the validation period, 2010 to 2014, was then run once without a change to the specification. The holdout was opened once, after the freeze. Findings 24 to 35 were added afterwards and leave the registered results as they are.

Last updated on 2 January 2027, after three reviews of the repository and the paper that followed the holdout run.

## Summary

| No. | Deficiency | Severity | State |
|---|---|---|---|
| 1 | Confidence set for the slope could include values that the test rejects | high | corrected |
| 2 | Planned bootstrap test rejects too often | high | replaced, measured |
| 3 | Unbiasedness claimed for a ratio with a random denominator | high | corrected |
| 4 | Noise covariance used only runs of months with one common mask | high | corrected |
| 5 | Level of the noise understated in small cross-sections with a fixed tail index | medium | corrected |
| 6 | Rule of 60 months of history stated and not enforced | medium | corrected |
| 7 | Non-finite hyperparameters and invalid weights accepted | medium | corrected |
| 8 | Fourth-power law for the information stated without its conditions | medium | corrected |
| 9 | Market-wide variance described as unidentified | medium | corrected |
| 10 | Haircuts open to a reading as selection or as causal effects | medium | corrected in the text, effect measured |
| 11 | Plug-in criterion described as an exact likelihood | medium | corrected |
| 12 | Static model not guaranteed to be nested in the numerical optimum | medium | corrected |
| 13 | No control of error across the four hypotheses | medium | corrected |
| 14 | No independent check of the filter at full size | low | corrected |
| 15 | Validity of the test under adaptive forecasts | medium | conditions proved, worst case certified, exact test added, remaining error measured |
| 16 | A search that starts at an optimum reported as not converged | low | corrected |
| 17 | Too few synthetic panels to certify size, and none from a wrong model | medium | corrected |
| 18 | Hyperparameters not estimated again each January in the simulations | medium | corrected |
| 19 | Gradient of the criterion by finite differences | low | corrected |
| 20 | Test of H4 specified and not implemented | medium | corrected, size measured |
| 21 | Excess variance of yearly averages read as drift | high | corrected, size measured |
| 22 | Variance of near-duplicate anomalies understated | high | corrected, calibration measured |
| 23 | Power measured with a noise structure set by hand | medium | measured again on the structure of the returns |
| 24 | Size measured mainly with an earlier specification | medium | measured with the frozen model |
| 25 | Revisions attributed to drift although other parameters are estimated separately | medium | corrected, effects separated |
| 26 | Lock file and development result frozen but not enforced | low | corrected |
| 27 | Holdout computed by one program only | low | reproduced by a second one |
| 28 | Noise covariance belongs to the next to last weights | low | effect measured, source left as frozen |
| 29 | Population slope of some simulations assumed to be zero | medium | corrected, estimated from separate panels |
| 30 | Raw simulation records outside the repository | low | archived with digests, checked on every push |
| 31 | Holdout described without the limit of a reconstructed data set | low | corrected in the text |
| 32 | Worst case of the yearly test computed without a bound on the numerical error | medium | corrected, certified upper bound |
| 33 | Comparison of a rerun accepted values that are not finite and a result compared with itself | high | corrected, each failure tested |
| 34 | Confidence set that is a single point returned as empty | low | corrected, recorded as an amendment |
| 35 | Claims about the optimum and the likelihood ratio stronger than the evidence | low | corrected in the text |

## Findings

### 1. Confidence set for the slope

The set was found by a root search outward from the estimate within fixed limits. When the test statistic is not monotone in $`\beta_0`$, which happens when revisions are small or concentrated in a few months, the search missed interior values that the test rejects and could return the whole line. In a stress design with concentrated revisions this happened in 505 of 4,000 panels.

The set is now computed exactly. For the yearly $`t`$ test it solves one quadratic inequality (Proposition 9 of `docs/theory.md`). For the bootstraps each draw changes the comparison at one value of $`\beta_0`$, so sorting those values gives every piece of the set. Neither method has an outer limit, and unbounded and disconnected sets are returned as such. H1 and H2 are decided by their own moment tests.

Evidence: `tests/test_inference.py` holds four of the panels that produced the contradiction, and checks membership in the set against a separately computed test on a grid of values for random and extreme inputs, including zero revisions, one month that dominates, and sets in two pieces.

### 2. Size of the planned test

The plan used a moving-block bootstrap with blocks of 12 months. With eight thousand panels for each of nine processes it rejects a true slope in 3.7 to 5.6 percent of cases on one side for a nominal 2.5 percent. Shorter blocks, the stationary bootstrap and the dependent wild bootstrap do better or worse by a little, and none reaches the nominal level in all processes.

The primary test is now a $`t`$ test on the eleven calendar-year averages (Ibragimov and Müller, 2010), with rates between 2.2 and 3.9 percent. The cost is power, which at a half-life of 20 years falls from about 0.89 to 0.82 for a slope above zero when hyperparameters are known.

Evidence: `results/inference.md`, `docs/inference_study.md`. Remaining: the rate of 3.9 percent under persistent volatility with small revisions is above nominal. It is stated in the preregistration.

### 3. Bias of the slope

The theory notes derived that the slope is centred on zero or one from the fact that each monthly term is a martingale difference. That holds for the moment and not for the ratio, because later revisions depend on earlier errors. In a two-month example with no information in the revisions the mean of the estimate is $`\tfrac12\mathrm E[e\tanh e] = 0.303`$.

Propositions 7 and 8 now separate the population ratio, the finite-sample bias, consistency and the limit law, each with its conditions. Consistency needs total revision to grow without bound, which is a real restriction when the estimated drift is near zero.

Evidence: `test_the_slope_is_biased_when_revisions_answer_past_errors` checks the example by quadrature and by simulation.

### 4. Covariance with missing months

Covariances were pooled over runs of months in one year with the same series present. If one series is missing in a different month each time, there are no such runs, and a panel with 192 observed months per series gave no degrees of freedom at all. With 40 percent of months missing at random no panel was usable, and with 10 percent the error was eight times that of the alternatives.

Four estimators were compared on the same panels: pairwise, pairwise with shrinkage, and EM for Gaussian data with missing months, by maximum and by restricted likelihood, with and without shrinkage. Pairwise estimates are unbiased (Proposition 2) and with shrinkage and an eigenvalue floor were positive definite in every panel. EM with restricted likelihood and shrinkage has an error lower by at most 6 percent. EM by maximum likelihood understates variances by 6 to 8 percent because yearly means are incidental parameters. The pairwise estimator with shrinkage is used as the simplest one that the comparison supports.

Evidence: `results/covariance.md`, `test_pooled_covariance_is_unbiased_with_missing_months_and_weights`, `test_covariance_survives_a_mask_that_changes_every_month`. On panels without gaps the new code reproduces the earlier estimate to within rounding. Remaining: months are assumed to be missing for reasons unrelated to that month's return, which has to be examined on the real panel.

### 5. Level of the noise

With a tail index fixed at five, month weights shrink too much when the cross-section is small and the noise is Gaussian, and the level of the noise was understated by 7 percent with 8 anomalies and 4 percent with 13. The tail index is now estimated by maximum likelihood together with the weights, which are normalised in each round.

Evidence: `test_noise_level_and_tail_in_a_small_cross_section`.

### 6. Eligibility

The preregistration admits an anomaly after publication and 60 months of history. The code checked only publication. `Panel.eligible` now applies both conditions, and history, noise estimation and scoring all use it. In the metadata the shortest span from the start of a sample to the January after publication is ten years, so results on synthetic panels, which have no gaps, do not depend on the rule.

Evidence: `test_sixty_months_of_history_are_required`.

### 7. Input checks

NaN and infinite hyperparameters passed the validity check, and so did an infinite weight, a year with months missing and a nearly singular noise covariance. `Hyper` now rejects values that are not finite. `Panel` checks shapes, whole-number years in order, complete interior years and finite positive weights. The noise covariance is rejected if it is not symmetric, not positive definite or has a condition number above one million. The filter refuses to move back in time.

Evidence: the rejection tests in `tests/test_numerics.py` and `tests/test_model.py`.

### 8. Information about drift

The statement that information grows as $`A^4`$ was given for known parameters and without the regime in which its constant holds. Proposition 5 now has the exact information for any number of years and separates two notions that are easily confused. The efficient information after eliminating unknown means equals that with known means, because mean and covariance scores of a Gaussian vector are uncorrelated. The information in contrasts that set the level of each series aside, as restricted likelihood does, is smaller. The law with constant $`1/45`$ needs the signal accumulated over the history to dominate the noise in the modes that matter, and it describes a neighbourhood of zero of order $`A^{-2}`$. Not knowing the variance, or using contrasts only, costs information of lower order.

Evidence: `test_drift_information_matches_its_matrix_definition` compares the closed forms with traces and Schur complements computed numerically, `test_information_with_unknown_means_is_the_efficient_one` inverts the full information matrix for rate, variance and mean, and `test_unknown_level_and_variance_cost_only_lower_order_information` checks the order. The option `free_mean` of `drift_information` in `src/anomdrift/theory.py` returns the information in the contrasts. Its description there keeps the wording of the frozen source, which is not edited.

### 9. Market-wide variance

The notes said that $`v_g`$ is not identified without drift. Under the proper prior on $`\mu`$ that is false, because $`v_g`$ changes the law of the data. What is true is that its information is bounded by $`\tfrac12(1+v_g)^{-2}`$ for any amount of data, so it cannot be estimated consistently and any fitted value reflects the prior. Proposition 10 states and proves both, and Section 6 separates structural non-identification, weak identification and reliance on a prior.

Evidence: `test_the_common_variance_cannot_be_learned_without_drift`.

### 10. Meaning of the haircuts

Section 7 of the notes states that the two haircuts are average proportional declines, derives the selection bias of a published mean under a $`t`$ hurdle, and shows that it depends strongly on the true mean, so a common haircut is not a selection model. Proposition 11 shows when a haircut can be told from a market-wide movement. The study of finding 17 has a process in which anomalies enter only if their $`t`$ statistic exceeds 1.96 and nothing decays. The estimated haircuts average 0.11 and 0.09 there, so selection alone accounts for a small part of declines of 0.26 and 0.58.

With publication granted only above a $`t`$ statistic of 1.96, H1 is supported in 1 percent of 139 synthetic panels and H4 rejects in 3 percent, so selection of this kind does not pass for drift.

Evidence: `test_selection_does_not_act_as_a_common_haircut`.

### 11. Plug-in criterion

Section 1.2 now says that the maximised function is an exact likelihood for a given noise covariance and given weights, and a plug-in criterion when these are estimated from the same returns. Proposition 3 gives what survives. The null distribution of the likelihood ratio has to be simulated with noise estimation included.

### 12. Nested optimisation

A static optimum that is missed inflates the likelihood ratio. `fit_nested` starts the drifting search at the static optimum, repeats the static search from the drifting one, and falls back to a start at zero drift, so the drifting criterion cannot end below the static one. Each fit reports its remaining slope, the spread over starting points and the parameters on a bound, and `drift_profile` gives the criterion along the drift rate.

Evidence: `test_drifting_optimum_is_never_below_the_static_one` and `results/numerics.json`. On eight full-size panels, four without drift and four with a half-life of 20 years, searches from six drift rates between 0.001 and 1 ended within $`2\times10^{-5}`$ of each other in log density. A profile over 14 rates, which reaches the maximum by another route, had one peak on each panel and never exceeded the reported optimum by more than $`2\times10^{-7}`$. Remaining: these are panels drawn from the model, and a real panel may have a less regular criterion.

### 13. Several hypotheses

H4 is tested alone at 0.025 one-sided. H1, H2 and the six comparisons of H3 form a fixed sequence at 0.025 with Holm's correction in the last step. The chance of any false confirmatory claim is at most 5 percent if each test has its size. The argument is in Section 5 of the preregistration.

### 14. Independent implementations

The compressed filter agrees with a density written out as one Gaussian vector on small panels and with a square-root filter that processes single months. At full size, 206 anomalies and 624 months, the two filters were compared for seven sets of hyperparameters, among them no drift, a rate of $`10^{-10}`$, the largest rate, variances of $`10^{-12}`$ and loadings of zero. Differences in the criterion agree to $`4\times10^{-10}`$, state means to $`2\times10^{-13}`$ and covariances to $`4\times10^{-14}`$ in relative norm. The subtractive update of the fast filter is therefore kept. It loses accuracy when the noise is nearly singular, with errors above $`10^{-4}`$ in the criterion at condition numbers beyond one million, which is why such a matrix is refused.

Evidence: `test_likelihood_equals_the_dense_gaussian_density`, `test_three_implementations_agree`, `test_fast_update_matches_the_square_root_filter_up_to_the_allowed_condition`, `results/numerics.json`.

### 15. Validity under adaptive forecasts

The forecasts of a holdout year use the returns of earlier holdout years, so the yearly terms are not independent, and Giacomini and White (2006) need a limited window. Section 9 of `docs/theory.md` separates three null hypotheses and has five results. Proposition 12 shows when a test built for yearly means of zero also controls means that only add up to zero: with equal scales always, with unequal ones not, and with the scales of this holdout nearly so, with a size of 2.5 percent. Proposition 14 shows that the yearly $`t`$ test remains valid if the size of later revisions is settled by the history before the evaluation. A long history does not bring this about. It settles hyperparameters that are estimated consistently, and a filter with a positive rate of drift keeps reacting to the latest years however long the history is. Proposition 16 gives the limit of that reaction and shows when it becomes harmless, which is when the memory of the filter is long compared with the evaluation or the cross-section is wide without a dominant direction. Proposition 15 drops all of these conditions and gives the sharp worst case over every way in which the size of a year's revision may depend on earlier errors. At the nominal critical value it is about 19 percent, so the test is not valid for every forecaster that learns. At the statistic of the holdout it is at most 0.013, so H1 is supported at its level under any reaction. Proposition 13 gives a sign test that needs symmetric errors only. In the holdout revision and error agree in sign in 86 of 132 months ($`p = 0.0003`$) and, for the revision of 1 January against the average of the year, in 9 of 11 years ($`p = 0.033`$). The propositions also state what the pattern of missing months has to satisfy. These results were added after the holdout run and are checks, not registered tests.

The simulations measure what these limits leave open. In the study of seventeen processes, run with version 0.4 of the specification, H1 is supported in 12 of 899 panels without drift, and the 95 percent sets hold the population slope in 95.9 percent of the panels over all processes. With half-lives of 20 and 7 years they hold it in 91.3 percent, so an interval that excludes one half by a small margin is described as borderline. Finding 24 has the rates for the frozen model.

Evidence: `tests/test_adaptive.py`, `results/adaptive_size.json`, `results/certified_bound.json`, `results/january_terms.json`, `results/sign_test.json`. Remaining: the null is that the static error is centred given the past, yearly terms are taken as normal given the sizes of the months, and the registered terms meet the setting of Proposition 15 up to the learning within a year.

### 16. Convergence flag

When the drifting optimum is at zero drift, the search is started once more at that point and its line search fails, because there is nowhere to go. In 7 of 360 synthetic panels this was reported as a failure to converge. A stop at the starting point now counts as converged if no feasible derivative of the criterion exceeds 0.05 in the scaled coordinates. The seven panels were run again and every estimate and score was identical.

Evidence: `test_drifting_optimum_is_never_below_the_static_one` requires convergence in panels with and without drift.

### 17. Reach of the simulation study

`scripts/process_study.py` runs the planned procedure from start to finish on seventeen processes with 150 panels each, ten of which violate the model. A rate of 2.5 percent has a standard error of 1.3 percentage points in one process and of 0.5 over the six processes without drift. Of 2,550 panels 2,538 were completed, and all their fits converged. In eleven panels with publication by a hurdle no market was found in which every anomaly could be published, and in one with switching correlations the noise estimate did not settle. The twelve are counted and enter no rate.

H1 is supported in 12 of the 899 completed panels without drift, or 1.3 percent, for a nominal 2.5. The preregistration rounds the number of panels to 900. A break, a switching premium and a decline that is gradual lead the test of H4 to reject, the last without any movement of the deviations it is meant to detect. The preregistration therefore limits what a rejection of H4 will be taken to mean. Remaining: the processes are chosen by hand, and power has to be computed again with the noise structure of the development data.

Evidence: `docs/simulation_study.md`, `results/processes.md`, `results/processes_panels.csv`.

### 18. Yearly refits

The empirical procedure estimates noise and hyperparameters again each January. The simulation study does the same, and it scores forecasts with the function that the empirical study uses.

### 19. Exact gradient

The fits used finite differences of a criterion of order one thousand. The gradient is now computed exactly by one backward pass, and at zero drift the criterion has a closed form. A year with missing months is reduced to one average without loss (Proposition 1), so gaps no longer multiply the filter steps. A nested fit on 206 anomalies takes about 3 seconds in place of 18, and searches from six starting rates agree to $`2\times10^{-5}`$ in log density where they agreed to $`6\times10^{-3}`$.

Evidence: `tests/test_criterion.py` compares the compressed criterion with the dense Gaussian density for random gaps, the gradient with differences for every parameter including on the bounds, and the closed form with the filter.

### 20. Null distribution for H4

`anomdrift.drift_test` draws null panels from the fitted static model and residual months, as described in Section 8 of `docs/theory.md`, and refits both models on each. While it was built, one error showed up and was removed. Residual months were drawn with replacement, and a year that received the same month twice looked as if it had a month without noise, which produced likelihood ratios in the thousands. No year now receives a month twice. Over the six processes without drift the test rejects in 3.0 percent of the panels at the planned level of 2.5 percent.

Evidence: `tests/test_processes.py` checks that null panels keep dates, gaps and variances, that completed months have the estimated covariance, and that strong drift is found.

### 21. Excess variance of yearly averages

In the returns up to 2009 the average of a year varies more than the spread of its months implies. Monthly returns of one anomaly have autocorrelations of about 0.10 at one month and 0.03 at two, and weak dependence of this size adds up over twelve months. A model that knows only independent months has one way to explain the excess, which is expected returns that change from year to year, so it overstates the rate of drift. Both models now have a yearly shock with covariance $`\kappa C/12`$, derived in Section 1 of the theory notes, and the null panels of H4 contain it. The estimated rate of drift in January 2010 is 0.030 with the shock.

Evidence: `test_compression_is_exact_for_any_pattern_of_missing_months` and `test_scores_with_yearly_shocks_are_conditional_densities` compare the criterion and the monthly forecasts with one Gaussian vector written out, `test_null_panels_carry_the_yearly_shocks` checks the null panels, and `docs/development_study.md` reports the fits with and without the shock. Remaining: the shock reproduces the variance of a yearly average exactly and the order of months only approximately, and it does not describe a seasonal pattern that returns in the same month of each year.

### 22. Near-duplicate anomalies

The correlations of published anomalies range from $`-0.88`$ to 0.99. The differences between near duplicates have little variance, the sample correlation understates it, and the joint forecasts are then too sure of themselves. A share of every variance is now assigned to the anomaly itself and chosen by cross-validation on past years. On forecasts for 1990 to 2009 the squared distance of the returns from their forecast, in units of the predictive covariance and divided by its dimension, is 0.93 with a target of 1, and 89.9 percent of the returns lie in their 90 percent intervals. Without the share the distance is 1.83 and the estimated rate of drift is about ten times as high.

The validation years, which played no part in the choice, agree: the slope is 0.62 with the share and $`-0.29`$ without it.

Evidence: `test_the_specific_share_grows_when_correlations_move`, `results/development.json`, `results/ablations_validation.json`. Remaining: the distance is above one in turbulent years and below one in calm ones, because the size of a coming month is taken to be average. This affects the densities and not the primary test, which compares whole years.

### 23. Power on the structure of the returns

Section 7 of the preregistration rested on correlations and dispersion chosen by hand. `scripts/calibrated_study.py` draws panels from the model fitted to the returns up to 2009, with real residual months. In 40 panels without drift no test rejects, and with drift at the estimated rate every test does. The simulated null of H4 is concentrated at zero, and its upper percentile alone would have rejected in 6 of the 40, so H4 also needs a ratio above 3.84. The spread of the yearly terms in the returns themselves is larger than in these panels. Extrapolating it to eleven years gives a probability of 0.53 for H1 and 0.11 for H2.

Evidence: `results/calibrated.md`, `docs/development_study.md`. Remaining: no rate in 40 panels can show a size below 0.09 with 95 percent confidence. Finding 24 extends the evidence on size.

### 24. Size of the frozen model

The evidence on size came mainly from panels run with version 0.4 of the specification, before the yearly shock and the specific share were added. `docs/calibration_study.md` measures the frozen model in two ways, with the parameters held fixed, so that the forecasts differ in every panel, and with everything estimated again each January. With the noise of the model and held parameters H1 is supported in 2.5 percent of 200 panels without drift and the sets cover in 95.0 percent, so learning from earlier holdout years does no visible harm. With volatility and correlations that move through the decades as in the returns it is supported in 9.0 percent, because the population slope is then 0.10 without any drift. Support for H1 is therefore read as information that the static forecast lacks, of which changing correlations can supply a little. Against a slope of 0.10 the holdout has a $`p`$-value of 0.008, and none of 600 panels without drift and with held parameters reaches its slope of 0.58.

With full estimation the study has 300 panels, a number fixed before the run by a target for its precision. H1 is supported in 3 of 110 panels with moving conditions, in 2 of 110 with informative missing years and in 1 of 40 with random months. The target was an upper limit below five percent, which would have needed at most one in 110, so the nominal rate is compatible with the figures and not pinned down. The revisions in these panels are less than a fiftieth of those of the holdout in the sum of $`b_t`$.

Evidence: `results/size.json`, `results/records`, `scripts/calibrated_size.py`, `scripts/final_size.py`, `tests/test_size_worlds.py`. Remaining: the panels assume the yearly shocks and the dates of the model.

### 25. What the revisions are due to

The text said that the difference between the two forecasts isolates drift. The two models share the form of the prior and of the haircuts and the same noise, but each is fitted on its own. In January 2015 the haircut after publication is 34 percent in the static fit and 24 percent in the drifting one, and variances and the yearly shock differ as well. The text now says so, and `scripts/revision_parts.py` separates the two effects with a third forecast that uses the parameters of the drifting fit and no drift. With parameters held, drift alone gives a slope of 0.72 in the holdout with a set from 0.46 to 1.00, and the step due to the parameters has a negative slope in all three periods. This analysis is exploratory.

Evidence: `results/revision_parts.json`, whose parts add up to the stored terms of every month.

### 26. Enforcement of the freeze

`FREEZE.json` recorded the digests of the locked versions and of the development result, and the guard of the holdout did not compare them. Both matched when the holdout was run. The guard now refuses the run if either differs, and `scripts/verify_freeze.py` checks in continuous integration that the preregistration, the lock file, the development result and the returns are the frozen ones, that the freeze precedes the run and the run its result, and that the log has one start and one end. The source that ran is the frozen one. The package in `src` differs from it in the one file that `AMENDMENTS.json` names (finding 34), and the check allows no other difference. The guard is a restriction in software and not custody of the data by a third party.

Evidence: `tests/test_freeze.py`, the log of continuous integration. The actions used there are pinned by commit.

### 27. Reproduction of the holdout

`replication/replicate.py` shares no code with the package and has no filter. From the published files it gives the same scaled returns, the same specific shares, the same likelihood ratios to nine digits and the same terms of the slope in all 132 months. It takes the hyperparameters from the stored result and checks them for 2015 by local perturbations, one parameter at a time. None raises the likelihood. A run of the frozen commit from a fresh clone with the locked versions repeats the stored result in every digit.

Evidence: `results/replication.json`. Remaining: both programs come from the same author, and the search for the hyperparameters was not written a second time, so a global optimum is supported by the several starting points of finding 12 and not proved.

### 28. Last step of the noise estimate

The iteration of the noise estimate stops when no weight of a month changes by more than one percent, and returns the covariance computed with the weights of the step before. For January 2015 an iteration carried to convergence changes the weights by at most 0.8 percent and the forecasts by at most 0.0002, where forecasts vary across anomalies with a standard deviation of 0.07. The source is left as it was frozen.

### 29. Population slope in simulations

The report of the size study set the population slope to zero where expected returns are constant and parameters are estimated again. A wrong covariance can leave the static errors predictable without drift, so that value is an assumption. Where the slope was estimated, the same panels served for it and for the coverage. Every world now has its slope estimated from the average moments of other panels, with a standard error, and the coverage is also given for a slope two standard errors away. The yearly moments of every panel are stored. Rejection of zero drift and support for H1 are reported in separate columns.

Evidence: `scripts/size_report.py`, `tests/test_size_worlds.py`. The conclusions for held parameters do not change. With full estimation the slope is poorly determined, because the revisions are minute.

### 30. Simulation records

The tables of the simulations rested on raw records that were not in the repository. `results/records` now holds them compressed, one row for each panel, with a manifest of SHA-256 digests, sizes, seeds, scripts and versions. Continuous integration restores them, checks the digests and computes the summaries again.

Evidence: `scripts/archive_records.py`, `tests/test_records.py`, the log of continuous integration. Remaining: the repository can be changed by its owner, so it is not an immutable archive.

### 31. Data vintage

The documents called the holdout out of sample. It is pseudo out of sample: all returns come from a release made in 2026 from databases that have been revised. Section 10 of the preregistration states this limit, and the README, the paper and `docs/holdout_study.md` now state it beside the result. The holdout was not evaluated again. The workflow `reproduce` runs the frozen commit from the publisher's file on a machine of GitHub when it is started by hand, and compares the outcome with the stored one. Its run of 2 January 2027 (run 53297314624, commit d55286b) downloaded the returns, whose digest agreed, and gave all 2,991 stored values again in every digit. The program that shares no code agreed as well.

Remaining: no earlier vintage was examined, and no one outside the project has repeated the study.

### 32. Certified worst case

The worst case of Proposition 15 was found by solving its recursion on a grid, with interpolation and quadrature, and the printed figure could lie on either side of the true one. `scripts/certified_bound.py` now gives an upper bound that holds on any grid. Interpolation is replaced by a step function above the solution, quadrature by exact sums of normal probabilities, and the search over the scale by a bound on the second derivative. Section 9.3 of `docs/theory.md` has the argument. The bound at the statistic of the holdout is 1.23 percent and a strategy attains 1.17 percent in simulation, so the figure is enclosed. The critical value that holds 2.5 percent under any reaction is now 3.21 with a bound of 2.47 percent.

Evidence: `results/certified_bound.json`, `tests/test_certified.py`, where the crossings are compared with direct evaluation, the bound of one step with numerical integration over the scale, the case of two years with a one-dimensional search, and the whole bound with simulated strategies. Remaining: rounding is covered by an allowance and an error analysis, not by interval arithmetic.

### 33. Comparison of reruns

`scripts/compare_holdout.py` is the program that decides whether a rerun repeats the holdout. It took the largest relative difference with a function that ignores values that are not numbers, so a result with such values passed, and a result compared with itself passed too. It now checks four things in order. The reference has the digests in `results/reference.json` and is the file of the commit that recorded the run. The other run is another run, with other files and another start. Its commit, source, returns, versions and log are right, whatever its numbers are. Both files have every expected field and row, every value is finite and of the right type, and the numbers agree to one part in a million. The comparison of the simulation summaries uses the same rules, and restoring the records refuses a manifest that omits a record or misstates its size or rows.

Evidence: `tests/test_compare.py` and `tests/test_records.py` have a test for every failure named here.

### 34. A confidence set of one point

When the quadratic inequality of Proposition 9 holds at a single value the set is that value, and the program returned an empty set. The case needs moments without any spread at one slope, which no stored result has. The package now returns the point. The frozen commit, its run and its result are untouched. `AMENDMENTS.json` names the changed file with both digests, `scripts/verify_freeze.py` refuses any other difference, and it recomputes the registered tests with the amended package from the stored monthly scores and finds the same values.

Evidence: `test_a_set_of_one_point_is_kept`, `test_terms_without_any_spread_give_the_slope_alone`, `tests/test_freeze.py`.

### 35. Claims about the optimum and the likelihood ratio

The text said that the second program confirms the hyperparameters as maxima. It moves one parameter at a time by two percent, which is a local check along the coordinates, and the text now says so. The null distribution of the likelihood ratio comes from panels simulated under the fitted static model. That calibrates the test and is not an exact guarantee in finite samples, which the paper now states. The abstract calls the holdout pseudo out-of-sample.

## Review before the freeze

Six conditions were examined on 1 January 2027, before the holdout was opened.

| Condition | Evidence | Verdict |
|---|---|---|
| Temporal integrity | With every raw return after June 2012 replaced, forecasts and scores up to that month are identical to the last bit, and so they are with the history of all 41 anomalies not yet published in 2011 replaced. Scaling uses the past only (`results/readiness.json`). | holds |
| Preregistration | Version 1.0 fixes hypotheses, estimators, eight methods, levels and the reading of every outcome. The run is refused if the document, the returns or the source differs from the frozen ones. | holds |
| Statistical rigour | Years are the unit of the test, so dependence inside a year and across anomalies is unrestricted. A fixed sequence with Holm's correction controls the error over the hypotheses. Without drift H1 was supported in 1.3 percent of 899 panels and in none of 40 with the noise of the returns. Finding 15 remains: no theorem covers forecasts that learn from an expanding sample. | holds, supported by simulation |
| Reproducibility | Digests of returns, document and source, pinned versions, fixed seeds, commit and time of the run are recorded. The development and validation results were reproduced without any difference. | holds |
| Validation | All 197 tests pass here and in continuous integration, every fit of both periods converged, and the full run was rehearsed on made-up returns. | holds |
| Integrity | Each start and end of a holdout run is logged, a second run is refused, and Section 9 of the preregistration commits the report to every outcome. | holds |

The returns come from a release built on revised databases and not from the files that existed at the time. This is stated as a limit in Section 10 of the preregistration.

## Checks at the time of writing

All 312 tests pass, locally on Python 3.13 and in continuous integration on 3.11 and 3.13, and the linter reports nothing. The studies with 8,000 replications per process, 30 panels per missing-data pattern, 200 panels per row of the identification table and the process study were all run on the present code for the parts they use, and their tables are in `results`.

## Commit identifiers

On 2 January 2027 the LaTeX sources of the paper were removed from the history of the repository, which holds the paper as `paper/main.pdf`. The commits from 585c505 (1 January 2027, 17:48 UTC) onwards therefore have new identifiers. Their authors, dates, messages and all other files are unchanged. The frozen source (1664cb9) and the commit of the freeze and of the holdout run (3556060) are older and keep their identifiers, and so does every other commit that a result file records. The commit cited in `docs/calibration_study.md` had the identifier 720647b before.

## Work plan

The order puts first what could overturn a later result. A phase is closed when its evidence is in this file.

| Phase | Content | Priority | State |
|---|---|---|---|
| 1 | Mathematics: slope, information, identification, criterion | 1 | done |
| 2 | Inference: exact sets, choice of test, error control | 1 | done |
| 3 | Missing data, eligibility, validation, numerics | 1 | done |
| 4 | Simulation: 150 panels for each of seventeen processes on the 212 anomalies, H4 with its simulated null, hyperparameters estimated again each January | 2 | done |
| 5 | Literature: position against work since 2024, claims of novelty checked one by one | 3 | done, `docs/literature.md` states how far each source was read |
| 6 | Data: release pinned by digest, transformations, missing-month report, no redistribution | 3 | done, file read and described through 2014 |
| 7 | The six simpler rules, each checked against a closed form or a second implementation | 3 | done |
| 8 | Development study on 1990 to 2009, validation on 2010 to 2014, freeze | 4 | done, version 1.0 frozen |
| 9 | Continuous integration, pinned environment, one command per table | 4 | type checks and test coverage run on every push, versions in `requirements.lock`, commands in `Makefile` |
| 10 | Holdout, once, and the article | 5 | done, paper in `paper/main.pdf` |

Phase 4 comes before any real return is read. The holdout was evaluated on 1 January 2027 under version 1.0 of the preregistration and is reported in `docs/holdout_study.md`.
