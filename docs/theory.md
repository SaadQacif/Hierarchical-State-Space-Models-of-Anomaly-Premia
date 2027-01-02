# Theory

This document states the model, derives the results the study leans on, and names what is not proved. A statement is either proved here, cited, or marked as a conjecture or as an assumption. Each section ends with the tests that check it.

## 1. Model

Let $`y_{it}`$ be the return of anomaly $`i`$ in month $`t`$ divided by a volatility known at the end of month $`t-1`$, so that expected values are monthly Sharpe ratios. Let $`a(t)`$ be the calendar year of month $`t`$, $`k(i)`$ the economic category of the anomaly, $`S_i`$ the last year of its original sample and $`P_i`$ its year of publication. The model is

```math
y_{it} = h_{it}\,\theta_{i,a(t)} + \xi_{i,a(t)} + \varepsilon_{it}, \qquad \xi_a \sim N(0, \tfrac{\kappa}{12}C), \qquad \varepsilon_t \sim N(0, C/w_t),
```

```math
\theta_a - \mu\mathbf 1 = \phi\,(\theta_{a-1} - \mu\mathbf 1) + \eta_a, \qquad \eta_a \sim N\big(0, (1-\phi^2)V\big), \qquad \theta_1 - \mu\mathbf 1 \sim N(0, V),
```

```math
V = v_g\mathbf 1\mathbf 1^\top + v_c BB^\top + v_o I, \qquad \phi = e^{-\gamma},
```

where $`B`$ is the matrix of category memberships and $`\mu \sim N(0, 1)`$, a prior that is wide next to monthly Sharpe ratios of a few tenths but is still a proper distribution. The loading $`h_{it}`$ equals one while the anomaly is in its original sample, $`1-s`$ between the end of the sample and publication, and $`1-p`$ after publication. The weight $`w_t`$ lets a whole month be calm or turbulent. The yearly shock $`\xi_a`$ is common to the months of one year, independent between years, and present in the static model as well as in the drifting one. It separates what lasts one year from what persists, and only the second is drift.

The covariance of the shock follows from weak dependence between months. Suppose that the noise of one year has unit weights and $`\operatorname{cov}(\varepsilon_t,\varepsilon_{t+k}) = \rho_kC`$. The average of its twelve months then has covariance

```math
\frac{C}{12}\,(1+\kappa), \qquad \kappa = 2\sum_{k=1}^{11}\Big(1-\frac{k}{12}\Big)\rho_k,
```

by counting the pairs of months at each distance. Small positive autocorrelations therefore inflate the variance of every yearly average by one common factor, and the shock with covariance $`\kappa C/12`$ reproduces it. Without the shock the same excess can be explained only by expected returns that change from year to year, which biases $`\gamma`$ upwards, because a stationary process with large $`\gamma`$ is a sequence of independent yearly shocks. The equivalence is exact for the variance of a yearly average, and an approximation for the order of months inside the year. A negative $`\kappa`$ is excluded.

The process is stationary with covariance $`V`$ at every date. An anomaly whose data begin in 1963 and one whose data begin in 1990 therefore face the same prior, and $`V`$ keeps its meaning over any length of history. A random walk would let the prior dispersion of expected returns grow without bound.

The drift takes one step each January. Within a year the monthly returns are then independent draws with a common mean, which gives an exact compression.

**Proposition 1 (compression).** Fix $`C`$ and the weights. In a year with months $`t = 1,\dots,n`$ let $`E_t`$ be the matrix that selects the series seen in month $`t`$, and let every series appear at least once. Define

```math
J = \sum_t w_t E_t^\top (E_tCE_t^\top)^{-1}E_t, \qquad \bar y = J^{-1}\sum_t w_t E_t^\top (E_tCE_t^\top)^{-1} y_t .
```

As a function of $`h\circ\theta`$ the density of the year is that of one observation $`\bar y\sim N(h\circ\theta, J^{-1})`$, times a factor that involves only $`C`$, the weights and the data. If the same series are present in every month, $`\bar y = \sum_tw_ty_t/W`$ and $`J^{-1} = C/W`$ with $`W = \sum_tw_t`$. With the yearly shock, $`h\circ\theta + \xi`$ takes the place of $`h\circ\theta`$, and the average has covariance $`J^{-1} + \tfrac{\kappa}{12}C`$ around $`h\circ\theta`$.

*Proof.* With $`\mu_h = h\circ\theta`$, which is constant within the year because stages change only in January, the exponent is $`-\tfrac12\sum_t w_t(y_t - E_t\mu_h)^\top(E_tCE_t^\top)^{-1}(y_t - E_t\mu_h)`$. It is a quadratic in $`\mu_h`$ with matrix $`J`$ and linear term $`J\bar y`$, so it equals $`-\tfrac12(\bar y-\mu_h)^\top J(\bar y-\mu_h)`$ plus a term free of $`\mu_h`$. $`J`$ is positive definite, since $`x^\top Jx = 0`$ forces $`E_tx = 0`$ for every $`t`$ and each series is seen at least once. The normalising constants of the months do not involve $`\mu_h`$. In the last case $`J = WC^{-1}`$. $`\square`$

The extra factor does not involve $`\theta`$, $`\phi`$, $`V`$, $`s`$, $`p`$ or $`\mu`$. For given $`C`$ and weights, hyperparameters can therefore be estimated from one average per year without loss, whatever months are missing, and one filter step per year replaces twelve. At $`\gamma = 0`$ all years share one vector of expected returns, their precisions add up, and the criterion has a closed form that needs no filter. A year without gaps enters it through the fixed matrix $`C^{-1}`$ times a scalar that depends on $`\kappa`$, and a year with gaps through one generalised eigendecomposition that is computed once. The gradient is exact in both cases, by the smoothing recursions of de Jong (1989) and the score formula of Koopman and Shephard (1992).

### 1.1 Noise

**Proposition 2 (pairwise covariance).** Fix the weights and a pattern of missing months that does not depend on the noise. For a pair $`(i,j)`$ and a year in which both are observed in the months $`T`$, with $`|T| \ge 2`$, let $`\bar y_i`$ and $`\bar y_j`$ be the $`w`$-weighted averages over $`T`$. Then

```math
\mathrm E\sum_{t\in T} w_t\,(y_{it}-\bar y_i)(y_{jt}-\bar y_j) = (|T|-1)\,C_{ij}
```

whatever the expected returns of that year are.

*Proof.* Expected returns are constant over $`T`$ and cancel. The sum equals $`\sum_t w_t\varepsilon_{it}\varepsilon_{jt} - W_T\bar\varepsilon_i\bar\varepsilon_j`$. The first part has mean $`|T|\,C_{ij}`$ because $`\mathrm E\,\varepsilon_{it}\varepsilon_{jt} = C_{ij}/w_t`$, and the second has mean $`C_{ij}`$ because $`\bar\varepsilon_i\bar\varepsilon_j`$ has mean $`\sum_t w_t^2 (C_{ij}/w_t)/W_T^2 = C_{ij}/W_T`$. $`\square`$

Summing over years and dividing by the summed degrees of freedom gives an unbiased estimate of each entry. The entries use different months, so the matrix need not be positive definite. It is shrunk towards one correlation within and one across categories with the intensity of Schäfer and Strimmer (2005), and its eigenvalues are floored at 0.02 on the correlation scale.

One more step concerns the smallest eigenvalues. Many anomalies are close variants of each other, so their correlation matrix has directions with almost no variance, namely the differences between near duplicates. Sample eigenvalues are spread further apart than the true ones, the more so the more series there are per month, and the smallest are the most understated. Correlations that change over the years have the same effect, since an average over the past then misses part of the variance to come. A forecaster who uses them gives great weight to small differences between similar portfolios. All correlations are therefore multiplied by $`1-\lambda`$, which assigns a share $`\lambda`$ of every variance to the anomaly itself. The share is chosen each January from eight values between 0 and 0.5 by cross-validation: the past years are split into five sets of consecutive years, and the chosen share is the one under which the Student density of the deviations in the set left out, with the covariance estimated on the others, is highest in total. It uses deviations from yearly averages only, so it says nothing about expected returns. The same estimate is shared by all methods. Maximum likelihood with yearly means as parameters would not do here. With complete data its covariance is $`11/12`$ of the unbiased one, the incidental-parameter bias of Neyman and Scott (1948), and `results/covariance.md` compares it with the alternatives.

The weights are there because Gaussian noise of constant size is a dangerous assumption for this question. If all anomalies are turbulent in the same month, the average of that year moves far from the other years, and a model that knows only constant noise can explain the movement only by drift. Student noise with $`\nu`$ degrees of freedom is Gaussian noise whose precision $`w_t`$ has a gamma distribution with mean one and shape $`\nu/2`$. Given $`C`$, $`\nu`$ and the noise $`e_t`$ of the $`m`$ series present, the posterior mean of $`w_t`$ is $`(\nu + m)/(\nu + e_t^\top C^{-1}e_t)`$. With $`m`$ near two hundred the cross-section measures the size of the month almost directly. The estimator alternates between $`C`$, $`\nu`$ and the weights, with deviations from yearly averages in place of $`e_t`$ and with weights divided by their average in each round (Liu, Rubin and Wu, 1998). For the next month, whose size is unknown, the predictive covariance is $`C`$ scaled to the average variance of the past, estimated without weights.

### 1.2 What kind of likelihood this is

For given $`C`$ and weights the filter computes the exact Gaussian density of the returns, with $`\mu`$ and all expected returns integrated out. In use, $`C`$, $`\nu`$ and the weights are functions of the same returns. What is maximised is then a plug-in criterion $`\ell(\psi; \hat C(y), \hat w(y))`$ in the hyperparameters $`\psi`$, and not a likelihood. The score need not have mean zero, second derivatives need not measure sampling variance, and a likelihood ratio need not have the law that theory gives for a likelihood. Two facts limit the damage.

**Proposition 3 (separation).** (i) If the true weights are used and all series share the same months in each year, the within-year deviations, and hence any estimate of $`C`$ built from them, are independent of the yearly averages under Gaussian noise. (ii) If the noise of a year is distributed symmetrically given its weights and the estimated weights $`\hat w`$ are unchanged when all deviations of the year change sign, the average $`\sum_t\hat w_t y_t/\sum_t\hat w_t`$ is centred on $`h\circ\theta`$ in every year in which its mean exists.

*Proof.* (i) $`\operatorname{cov}(\bar y, y_t) = \frac{w_t}{W}\cdot\frac{C}{w_t} = \frac CW = \operatorname{var}(\bar y)`$, so $`\operatorname{cov}(\bar y, d_t) = 0`$, and jointly Gaussian variables without correlation are independent. (ii) Let $`e_t = y_t - h\circ\theta`$. Changing the sign of all $`e_t`$ of the year leaves their joint law unchanged and changes the sign of the deviations, so $`\hat w`$ is unchanged and the error $`\sum\hat w_t e_t/\sum\hat w_t`$ changes sign. Its law is symmetric around zero. $`\square`$

Under (i) the criterion treats $`\hat C`$ as if it were the truth but does not reuse the information in the averages. With different months for different series the independence holds only pair by pair, and with estimated weights only the centring of (ii) remains. The null distribution of the likelihood ratio is therefore simulated with the whole procedure, noise estimation included, and not read from a table.

Tests: `test_likelihood_equals_the_dense_gaussian_density`, `test_compression_is_exact_for_any_pattern_of_missing_months`, `test_gradient_matches_differences`, `test_static_closed_form_agrees_with_the_filter`, `test_scores_with_yearly_shocks_are_conditional_densities`, `test_the_specific_share_grows_when_correlations_move`, `test_weighted_months_match_the_dense_density`, `test_three_implementations_agree`, `test_pooled_covariance_is_unbiased_with_missing_months_and_weights`, `test_covariance_survives_a_mask_that_changes_every_month`, `test_noise_level_and_tail_in_a_small_cross_section`, `test_yearly_averages_are_independent_of_the_deviations`.

## 2. What the model nests

**Proposition 4.** (i) With $`\gamma = 0`$ and $`s = p = 0`$ the posterior mean of the expected returns in a balanced panel of $`T`$ months with weights of one is $`\Omega(\Omega + C/T)^{-1}\bar y`$ with $`\Omega = V + \mathbf 1\mathbf 1^\top`$, the static hierarchical shrinkage estimator of the kind used by Jensen, Kelly and Pedersen (2023). (ii) With $`\gamma = 0`$ and $`s, p`$ free it is that estimator with a publication haircut. (iii) As $`\gamma \to \infty`$ the past carries no information about the deviations from $`\mu`$, and on 1 January every anomaly in the same stage receives the same forecast.

*Proof.* For (i), $`\gamma = 0`$ makes $`\theta`$ constant with prior covariance $`\Omega`$ and mean zero, and $`\bar y`$ is sufficient by Proposition 1 applied to all $`T`$ months. The formula is the Gaussian conditional mean. (ii) is the same statement with loadings. For (iii), $`\phi^2 V \to 0`$ removes the carried-over covariance between years. $`\square`$

The maximised criterion of the drifting model cannot be below that of the static model, because the static model is the point $`\gamma = 0`$ of its parameter space. The code enforces this and also repeats the static search from the drifting optimum, since a static optimum that was missed would inflate the difference.

**Exponential weights.** Take one series with a random-walk mean, $`q`$ the ratio of the monthly drift variance to the noise variance. The steady-state Kalman gain is $`K = \tfrac12(\sqrt{q^2+4q} - q)`$ and the filter weights the past by $`(1-K)^{j}`$ at lag $`j`$. Weighting by $`e^{-\delta j}`$ is therefore the choice $`q = K^2/(1-K)`$ with $`K = 1 - e^{-\delta}`$. Marrow and Nagel (2024) report $`\delta`$ near $`0.008`$ per month for portfolios formed on past returns, which maps to $`q \approx 6.4\times10^{-5}`$. They choose $`\delta`$ by past squared forecast error and note that a marginal likelihood is unavailable to them because drift is not part of their model. The mapping is exact for one series in steady state only. With shrinkage across anomalies the two procedures differ.

Tests: `test_static_limit_is_the_closed_form_shrinkage_posterior`, `test_small_drift_converges_to_the_static_model`, `test_drifting_optimum_is_never_below_the_static_one`, `test_steady_state_weights_are_exponential`.

## 3. How much drift can be seen, and what it is worth

Consider a balanced panel over $`A \ge 2`$ years with $`h = 1`$, weights of one and $`C`$ known, and set $`\sigma^2 = 1/12`$. Drift covariance and prior covariance are proportional, so one change of basis handles both. Let $`U`$ solve the generalised eigenproblem $`VU = CU\Lambda`$ with $`U^\top C U = I`$. The transformed yearly averages $`x_{ja} = (U^\top\bar y_a)_j`$ are independent across $`j`$ given $`\mu`$, with

```math
x_{ja} = m_j + z_{ja} + e_{ja}, \qquad \operatorname{cov}(z_{ja}, z_{jb}) = \lambda_j e^{-\gamma|a-b|}, \qquad e_{ja}\sim N(0,\sigma^2),
```

where $`m = \mu\,U^\top\mathbf 1`$. A panel of correlated anomalies is thus a collection of scalar series that differ in their signal variance $`\lambda_j`$ and their mean.

**Proposition 5 (information about drift).** Let $`r_j = \lambda_j/\sigma^2`$. The Fisher information about $`\gamma`$ at $`\gamma = 0`$, from the right, is for known $`m_j`$ and $`\lambda_j`$

```math
I_A = \frac{A^2-1}{2}\sum_j r_j^2\left[\frac{2A^2+7}{45} + \frac{A^2-4}{90\,(1+Ar_j)} + \frac{A^2-1}{9\,(1+Ar_j)^2}\right].
```

(i) If every $`\lambda_j`$ is unknown, the efficient information about $`\gamma`$ is $`I_A`$ without the third term. Unknown means $`m_j`$ do not change it, whether the $`\lambda_j`$ are known or not. (ii) The information about $`\gamma`$ in the contrasts $`x_{ja} - \bar x_j`$ alone, which are all that a procedure can use whose result does not change when a constant is added to a mode, is $`I_A`$ without the second and the third term. Beyond the factor $`r_j^2`$ it does not depend on the variances.

*Proof.* The covariance of the $`A`$ values of mode $`j`$ is $`\Omega_\gamma = \lambda_j(e^{-\gamma|a-b|}) + \sigma^2 I`$, with right derivative $`-\lambda_j D`$ at zero, $`D_{ab} = |a-b|`$. For a Gaussian vector with known mean the information about a covariance parameter is $`\tfrac12\operatorname{tr}[(\Omega^{-1}\dot\Omega)^2]`$. With $`J = \mathbf 1\mathbf 1^\top/A`$ and $`M = I - J`$, $`\sigma^2\Omega_0^{-1} = M + \rho J`$ where $`\rho = 1/(1+Ar_j)`$. Hence

```math
\operatorname{tr}[(\sigma^2\Omega_0^{-1}D)^2] = \operatorname{tr}(MDMD) + 2\rho\operatorname{tr}(MDJD) + \rho^2\operatorname{tr}(JDJD).
```

The three traces follow from $`\operatorname{tr}D^2 = A^2(A^2-1)/6`$, $`\mathbf 1^\top D\mathbf 1 = A(A^2-1)/3`$ and $`\mathbf 1^\top D^2\mathbf 1 = A(A^2-1)(7A^2-8)/60`$, which are sums of powers of integers. They are $`(A^2-1)(2A^2+7)/45`$, $`(A^2-1)(A^2-4)/180`$ and $`(A^2-1)^2/9`$. This gives $`I_A`$.

The derivative of $`\Omega`$ in $`\lambda_j`$ is $`AJ`$. Its own information is $`\tfrac12 A^2\rho^2/\sigma^4`$ and the cross information with $`\gamma`$ is $`-\tfrac12\lambda_j\rho^2 A(A^2-1)/(3\sigma^4)`$. The square of the second over the first is $`\tfrac12 r_j^2\rho^2(A^2-1)^2/9`$, which is the third term. The score for a mean $`m_j`$ is linear in the Gaussian vector $`x_j - m_j`$ and the scores for $`\gamma`$ and $`\lambda_j`$ are centred quadratic forms in it. Third moments of a centred Gaussian vector vanish, so the two kinds are uncorrelated and eliminating $`m_j`$ removes nothing. This is (i). For (ii), the contrasts $`Mx_j`$ are the maximal invariant under the addition of constants. Their covariance at $`\gamma = 0`$ is $`\sigma^2M`$, which does not involve $`\lambda_j`$, and its derivative is $`-\lambda_jMDM`$. The information is $`\tfrac12r_j^2\operatorname{tr}(MDMD)`$. $`\square`$

The two statements answer different questions. Efficient information describes what a large number of modes with known or separately estimated means allows. The contrasts describe an analysis that refuses to use the level of a series, as restricted likelihood does, and they give up the covariance between level and contrasts that drift creates. For $`A = 3`$ and $`r_j = 1`$ the three figures are 2.500 with everything known, 2.278 with $`\lambda_j`$ unknown and 2.222 from the contrasts.

**Corollary (order).** For fixed $`r_j > 0`$ all three versions are asymptotically $`\frac{A^4}{45}\sum_j r_j^2`$ as $`A\to\infty`$. The constant $`1/45`$ needs $`Ar_j \to \infty`$ in the modes that matter. If instead $`Ar_j \to c_j`$ stays bounded, the known-parameter information keeps the order $`A^4r_j^2`$ and its constant becomes $`\frac1{45}\big[1 + \frac{1}{4(1+c_j)} + \frac{5}{2(1+c_j)^2}\big]`$, up to $`1/12`$ at $`c_j = 0`$. The law describes the information at $`\gamma = 0`$ and says how a short distance from zero, of the order $`A^{-2}`$, is detected. It is not a rate of convergence for a fixed positive $`\gamma`$, where the information grows in proportion to $`A`$, as for any stationary Gaussian process with a smooth spectral density.

Two consequences matter for design. Pooling is essential, because a single series says little: in the local-level model the maximum likelihood estimate of the drift variance is exactly zero with positive probability even when the truth is not (Shephard and Harvey, 1990). And not knowing the level of expected returns costs no information about a small drift, while not knowing their size, or setting the level aside altogether, costs terms of lower order in $`Ar_j`$. The bound extends to the model as it stands. The contrasts are a function of the data, and their law at $`\gamma = 0`$ does not depend on $`\mu`$, $`v_g`$, $`v_c`$ or $`v_o`$. The efficient information with all of these unknown is therefore at least $`\frac{(A^2-1)(2A^2+7)}{90}\sum_j r_j^2`$. Haircuts and unbalanced dates break the argument, and Section 6 treats them numerically.

**Proposition 6 (value of drift).** Let $`P^s_j`$ and $`P^d_j`$ be the posterior variances of $`z_{j,A+1}`$ claimed by the static and by the drifting forecaster, each knowing $`\lambda_j`$ and $`m_j`$, and $`R^s_j`$ the actual mean squared error of the static one when the truth drifts at rate $`\gamma`$. The expected gain in joint log score for the first month of year $`A+1`$ is

```math
G = \frac12\sum_j\left[\log\frac{1+P^s_j}{1+P^d_j} + \frac{1+R^s_j}{1+P^s_j} - 1\right] \;\ge\; 0 .
```

*Proof.* In the eigenbasis the monthly noise has unit variance and modes are independent, and the Jacobian of the change of basis cancels in the difference. For each mode the predictive density is Gaussian with variance $`1+P`$, the expected squared error is $`1+P^d_j`$ for the drifting forecaster, whose model is correct, and $`1+R^s_j`$ for the static one. Taking expectations of the log densities gives the bracket. The drifting forecaster reports the true conditional density, so $`G`$ is the expected Kullback-Leibler divergence of the static forecast from it and cannot be negative. $`\square`$

If the forecast month carries a loading $`h`$ while the history carries one, $`P^s_j`$, $`P^d_j`$ and $`R^s_j`$ are each multiplied by $`h^2`$. After a haircut of 58 percent the factor is $`0.42^2 \approx 0.18`$, so the value of tracking an anomaly falls much faster than its return does.

Tests: `test_modes_split_a_balanced_panel_into_scalar_models`, `test_drift_information_matches_its_matrix_definition`, `test_information_is_the_variance_of_the_score`, `test_information_approaches_its_fourth_power_law`, `test_the_constant_of_the_fourth_power_law_depends_on_the_accumulated_signal`, `test_unknown_level_and_variance_cost_only_lower_order_information`, `test_expected_gain_matches_simulation`.

## 4. The slope of realised returns on forecast revisions

A log score difference mixes two questions: whether the drifting forecast contains information that the static one lacks, and whether using it in full lowers the error. One slope separates them. Let $`m^s_t`$ and $`m^d_t`$ be the static and drifting forecasts of $`y_t`$, $`d_t = m^d_t - m^s_t`$, $`e_t = y_t - m^s_t`$, and

```math
a_t = d_t^\top C_t^{-1} e_t, \qquad b_t = d_t^\top C_t^{-1} d_t \ge 0 .
```

Let $`\mathcal F_{t-1}`$ be the information used for the forecasts of month $`t`$, so that $`d_t`$, $`C_t`$ and $`b_t`$ are known given $`\mathcal F_{t-1}`$. Vectors and matrices are restricted to the anomalies with a return in month $`t`$. The set of these is taken to be known given $`\mathcal F_{t-1}`$, or to be independent of $`y_t`$ given $`\mathcal F_{t-1}`$, in which case it is added to the conditioning. Without this assumption the errors that are seen would be a selection, and their conditional mean need not be zero when the forecast is right. The holdout has 26,941 returns and no gap inside a series. Twelve series stop within a year, seven of them after January 2023 and five in the autumn of 2025, and the dates they share suggest that the source data end there. The estimand and its estimate over $`T`$ evaluation months are

```math
\beta_T = \frac{\sum_t \mathrm E\,a_t}{\sum_t\mathrm E\,b_t}, \qquad \hat\beta_T = \frac{\sum_t a_t}{\sum_t b_t} .
```

**Proposition 7 (identification).** Assume $`\mathrm E|a_t|`$ and $`\mathrm E\,b_t`$ are finite and $`\sum_t\mathrm E\,b_t > 0`$. (i) In any sample with $`\sum_t b_t > 0`$, the drifting forecast has the lower $`C^{-1}`$-weighted squared error if and only if $`\hat\beta_T > \tfrac12`$, and it has the lower expected weighted squared error if and only if $`\beta_T > \tfrac12`$. (ii) If the static forecast is the conditional mean of $`y_t`$, then $`\mathrm E[a_t\mid\mathcal F_{t-1}] = 0`$ and $`\beta_T = 0`$. If the drifting forecast is the conditional mean, then $`\mathrm E[a_t\mid\mathcal F_{t-1}] = b_t`$ and $`\beta_T = 1`$. (iii) $`\beta_T`$ minimises $`\sum_t \mathrm E\,\lVert e_t - \beta d_t\rVert^2_{C_t^{-1}}`$.

*Proof.* (i) $`y_t - m^d_t = e_t - d_t`$, so the static weighted error minus the drifting one is $`\sum_t(2a_t - b_t)`$, which is $`2(\hat\beta_T - \tfrac12)\sum_t b_t`$. The second statement is the same with expectations. (ii) $`d_t`$ and $`C_t`$ are functions of $`\mathcal F_{t-1}`$ and the conditional mean of $`e_t`$ is zero in the first case and $`d_t`$ in the second. (iii) The criterion is a quadratic in $`\beta`$ with derivative $`2\beta\sum\mathrm E\,b_t - 2\sum\mathrm E\,a_t`$. $`\square`$

These are statements about the population ratio. They do not make $`\hat\beta_T`$ unbiased.

**Proposition 8 (bias, consistency, limit law).** Suppose $`\mathrm E[e_t\mid\mathcal F_{t-1}] = \beta d_t`$ for a fixed $`\beta`$, and let $`\xi_t = a_t - \beta b_t`$, $`M_T = \sum_{t\le T}\xi_t`$ and $`B_T = \sum_{t\le T}b_t`$. (i) $`M_T`$ is a martingale and $`\hat\beta_T - \beta = M_T/B_T`$, with mean $`\operatorname{cov}(M_T, 1/B_T)`$ when that exists. It is zero if the whole path of $`(d_t, C_t)`$ is independent of the errors $`e_t - \beta d_t`$, and in general it is not zero, because later revisions react to earlier errors. (ii) If $`\operatorname{var}(y_t\mid\mathcal F_{t-1}) \preceq \kappa C_t`$ for a constant $`\kappa`$, then $`\hat\beta_T \to \beta`$ almost surely on the event $`B_T\to\infty`$. (iii) If in addition there are constants $`s_T\to\infty`$ with $`s_T^{-2}\sum_t\mathrm E[\xi_t^2\mid\mathcal F_{t-1}] \to 1`$ in probability and $`s_T^{-2}\sum_t\mathrm E[\xi_t^2\,1\{|\xi_t| > \epsilon s_T\}\mid\mathcal F_{t-1}] \to 0`$ in probability for every $`\epsilon > 0`$, then $`M_T\big/\big(\sum_t\xi_t^2\big)^{1/2}`$ converges in law to $`N(0,1)`$.

*Proof.* (i) $`\mathrm E[\xi_t\mid\mathcal F_{t-1}] = d_t^\top C_t^{-1}\beta d_t - \beta b_t = 0`$, and $`\hat\beta_T - \beta = \sum(a_t - \beta b_t)/B_T`$. Since $`\mathrm E\,M_T = 0`$, $`\mathrm E[M_T/B_T] = \operatorname{cov}(M_T, 1/B_T)`$. Under the independence named, conditioning on the whole path of $`(d_t, C_t)`$ fixes $`B_T`$ and leaves $`M_T`$ with mean zero. For the general case take one series with $`C = 1`$, two months, $`\beta = 0`$, independent standard normal errors, $`d_1 = 1`$ and $`d_2 = e^{-e_1}`$. The second term of the numerator has conditional mean zero, so

```math
\mathrm E\,\hat\beta_2 = \mathrm E\,\frac{e_1}{1+e^{-2e_1}} = \tfrac12\,\mathrm E[e_1\tanh e_1] \approx 0.303,
```

although $`\mathrm E\,a_1 = \mathrm E\,a_2 = 0`$. (ii) Let $`\langle M\rangle_T = \sum_t\mathrm E[\xi_t^2\mid\mathcal F_{t-1}] = \sum_t d_t^\top C_t^{-1}\operatorname{var}(y_t\mid\mathcal F_{t-1})C_t^{-1}d_t \le \kappa B_T`$. A square-integrable martingale converges almost surely where $`\langle M\rangle_\infty < \infty`$, and $`M_T/\langle M\rangle_T\to0`$ almost surely where $`\langle M\rangle_\infty = \infty`$ (Hall and Heyde, 1980, Chapter 2). On $`B_T\to\infty`$ the first case gives $`M_T/B_T\to0`$ at once and the second gives $`|M_T|/B_T \le \kappa\,|M_T|/\langle M\rangle_T \to 0`$. (iii) is the martingale central limit theorem, with the sum of squares in place of the conditional variance (Hall and Heyde, 1980, Chapter 3). $`\square`$

The condition $`B_T\to\infty`$ is not a formality. If the estimated drift is close to zero, the revisions are tiny, $`B_T`$ stays small and the slope is weakly identified, as in a ratio of two means with a small denominator. A confidence set that is always bounded cannot then have its stated coverage (Dufour, 1997). Everything below is therefore about the moments $`a_t - \beta_0b_t`$, which are well behaved for any size of revision, and not about the ratio.

**Power.** Suppose the drifting forecast is the conditional mean, the conditional covariance of $`y_t`$ is $`C_t`$ and $`b_t`$ is close to its expectation. Then $`\sum_t a_t`$ has mean and variance near $`B = \sum_t\mathrm E\,b_t`$, the $`z`$ statistic for $`\beta = 0`$ is centred near $`\sqrt B`$ and the one for $`\beta = \tfrac12`$ near $`\tfrac12\sqrt B`$. A test of equal accuracy between nested forecasts has about half the $`z`$ statistic of a test for added information. The point is that of Clark and West (2007), in a form where the slope itself has a scale: zero means that revisions carry nothing, one that they come true on average, and one half is where using them in full breaks even. This paragraph is a guide to design and not a basis for inference.

### 4.1 Tests and confidence sets

H1 states $`\sum\mathrm E\,a_t > 0`$ and H2 states $`\sum\mathrm E(a_t - \tfrac12b_t) > 0`$. Each is decided by a one-sided test on its own moment. Since $`b_t\ge0`$, H2 implies H1, and the null of H1 is contained in the null of H2.

The test groups the months into the $`q = 11`$ calendar years of the holdout, averages $`x_t = a_t - \beta_0b_t`$ within each year and applies a $`t`$ test with $`q-1`$ degrees of freedom to the eleven averages. Ibragimov and Müller (2010) show that this is valid, for two-sided levels up to 8.3 percent, whenever the group averages are asymptotically independent and Gaussian with a common mean, even if their variances differ. Dependence inside a year is unrestricted. The years are natural groups here, because hyperparameters change on 1 January.

**Proposition 9 (shape of the set).** Let $`\bar a_g`$, $`\bar b_g`$ be the averages of year $`g`$, $`\bar a`$, $`\bar b`$ their means, $`S`$ their sample covariance matrix and $`c`$ the two-sided critical value. The values $`\beta_0`$ that the two-sided test does not reject are the solutions of

```math
\big(q\bar b^2 - c^2S_{bb}\big)\beta_0^2 - 2\big(q\bar a\bar b - c^2S_{ab}\big)\beta_0 + \big(q\bar a^2 - c^2S_{aa}\big) \le 0 .
```

The set is a bounded interval that contains $`\hat\beta_T`$ if the mean of $`b`$ is itself significantly different from zero, $`q\bar b^2 > c^2S_{bb}`$. If the inequality is reversed it is the whole line or the complement of a bounded open interval.

*Proof.* The test keeps $`\beta_0`$ if $`q(\bar a - \beta_0\bar b)^2 \le c^2(S_{aa} - 2\beta_0S_{ab} + \beta_0^2S_{bb})`$. Expanding gives the inequality. At $`\beta_0 = \bar a/\bar b`$ the left side of the test is zero, so the set is not empty and contains the estimate. A quadratic with positive leading coefficient that is non-positive somewhere is non-positive on a bounded interval, and one with negative leading coefficient is non-positive on the whole line or outside an open interval. $`\square`$

This is the construction of Fieller (1954). An unbounded set is a finding: the revisions were too small, or too concentrated in a few years, to say what they are worth.

The bootstrap used as a second opinion also has an exact inversion. For draw $`k`$, with bootstrap deviations $`A_k`$ and $`B_k`$ of the two means, comparing the deviation of $`a - \beta_0b`$ with its observed mean is the sign of $`(A_k-\bar a) - \beta_0(B_k-\bar b)`$, which is linear in $`\beta_0`$ and changes at one point. The $`p`$-value is a step function of $`\beta_0`$ with at most one step per draw. Sorting the steps yields the complete set of values that are not rejected, which can have several pieces, without a search and without an outer limit.

**What is proved and what is not.** The theorem of Ibragimov and Müller needs yearly averages that are independent and Gaussian in the limit. Under Proposition 8 the yearly sums of $`\xi_t`$ are uncorrelated. They are not independent, since revisions depend on past errors. Section 9 separates the null hypotheses that the test may be asked to control, gives a condition under which it remains valid for forecasts that learn, and bounds its error when the condition fails. For block bootstraps, consistency for the mean of a dependent and moderately heterogeneous series is known (Künsch, 1989; Politis and Romano, 1994; Gonçalves and White, 2002; Shao, 2010), under conditions on memory and on the constancy of the mean that forecasts from an expanding sample are not known to satisfy. Giacomini and White (2006) obtain tests for estimated forecasts by assuming that forecasts use a limited window of the past, which is not the case here either. How near the $`t`$ test comes to its nominal level in this procedure is measured by simulation. `docs/inference_study.md` reports it for nine processes, where it is the closest in every one, and `docs/calibration_study.md` for the frozen model.

Tests: `test_the_set_is_bounded_exactly_when_the_revisions_are_significant` and the rest of `tests/test_inference.py`, `test_slope_terms_are_the_change_in_weighted_error`, `test_the_slope_is_biased_when_revisions_answer_past_errors`.

## 5. No information from the future

The forecast for month $`t`$ of year $`a`$ uses the returns, through month $`t-1`$, of anomalies published in or before year $`a-1`$ with at least 60 months of history on the first of January, a noise estimate and hyperparameters computed on that day, and publication metadata of those same anomalies. This holds by construction. It is tested in two ways: rewriting every return from a date onward leaves all earlier scores bit-identical, and rewriting the history of an anomaly that is not yet published changes nothing before its publication.

One channel cannot be closed. The data are a reconstruction of each anomaly made in 2026, with the CRSP file of that year, and not the numbers an investor held at the time. The evaluation is therefore pseudo out of sample: it respects the order of months and of publications within one release, and it does not use the vintages that existed at each date. Results are conditional on the recorded data release.

Tests: `test_forecasts_do_not_use_the_future`, `test_unpublished_anomalies_do_not_leak`, `test_sixty_months_of_history_are_required`.

## 6. What the data can and cannot identify

Three situations have to be kept apart. A parameter is structurally unidentified if two of its values give the same law of the data. It is weakly identified if the laws differ but the information stays small however much data arrive, or is small in the sample at hand. And an estimate can be settled by the prior and not by the data.

**Proposition 10 (the market-wide variance without drift).** Let $`\gamma = 0`$. Under a flat prior on $`\mu`$, $`v_g`$ is structurally unidentified. Under $`\mu\sim N(0,\tau^2)`$ it is identified, but the Fisher information about it is at most $`\tfrac12(\tau^2+v_g)^{-2}`$ for every number of anomalies, categories and years, so no estimator of $`v_g`$ is consistent.

*Proof.* With $`\gamma = 0`$ the market-wide deviation is one draw $`g\sim N(0,v_g)`$, and returns depend on $`\mu`$ and $`g`$ only through $`c = \mu+g`$. Given $`c`$ the law of the data does not involve $`v_g`$. Under a flat prior on $`\mu`$, $`c`$ is flat for every $`v_g`$, so $`v_g`$ does not enter. Under the normal prior $`c\sim N(0,\tau^2+v_g)`$, whose variance changes with $`v_g`$. The information about a parameter that enters only through the law of $`c`$ is at most the information in $`c`$ itself, and for one normal draw with variance $`u`$ that is $`1/(2u^2)`$. For the last claim, the joint law of $`c`$ and the data under $`v_g`$ and under $`v_g'`$ differ only in the factor for $`c`$, so the laws of the data for two values of $`v_g`$ are mutually absolutely continuous in the limit of infinite data as well. A consistent estimator would separate them with probability tending to one, which is impossible. $`\square`$

With $`\tau = 1`$ and $`v_g = 0.0025`$ the bound gives a standard deviation of at least 1.42 for an unbiased estimate, more than five hundred times the parameter. Whatever a fit reports for $`v_g`$ at $`\gamma = 0`$ comes from the prior scale of $`\mu`$. With $`\gamma > 0`$ the market-wide path moves and contributes information that grows with the number of years, at the rate of one series and not of two hundred. The study ties $`v_g`$ to $`v_c`$. That is an assumption, namely that the market-wide deviation is one more draw from the distribution of category deviations, and the cases $`v_g = 0`$ and $`v_g`$ free are ablations.

The same argument applies to $`v_c`$ and $`v_o`$ at $`\gamma = 0`$, whose information is bounded by that of as many draws as there are categories and anomalies.

**Proposition 11 (haircut or common movement).** Suppose first that all anomalies are published in the same year $`\tau`$. (i) If publication lowered every expected return by the same amount $`\pi`$, in place of the same share, the information about $`\pi`$ would stay bounded as the number of anomalies grows, for any $`v_g > 0`$ and $`\gamma > 0`$. (ii) Let the haircut be proportional with $`p < 1`$, let $`v_o > 0`$, let $`C`$ be known, and let the noise left after subtracting category averages be independent across categories. Then $`p`$ is consistently estimated as the number of categories with at least two anomalies grows, from the change in the dispersion of expected returns. Suppose now that in some year $`a`$ published and unpublished anomalies coexist. (iii) If the average noise of each group vanishes as the number of categories grows, the ratio of the two average returns tends to $`1-p`$, provided $`\mu+g_a \ne 0`$.

*Proof.* (i) Give the statistician more than the data, namely the path $`(\mu + g_a - \pi 1\{a > \tau\})_a`$. Given this path the data do not involve $`\pi`$. The path is a Gaussian vector of fixed length with a non-singular covariance and a mean that is linear in $`\pi`$, so its information about $`\pi`$ is a finite number that does not depend on the number of anomalies. (ii) Within a category and a year, deviations of yearly averages from their category average have a mean sum of squares equal to $`h^2v_o`$ times the degrees of freedom plus a known noise term, and these sums are independent across categories. By the law of large numbers $`v_o`$ is recovered from years before $`\tau`$ and $`(1-p)^2v_o`$ from years after it, and $`1-p > 0`$ fixes the sign of the root. (iii) Averages of category and individual deviations vanish by the law of large numbers and those of noise by assumption, which leaves $`\mu+g_a`$ for one group and $`(1-p)(\mu+g_a)`$ for the other. $`\square`$

The assumption in (iii) fails if noise has a component common to all anomalies, as it does with the correlation of 0.05 across categories used in the simulations. The ratio then settles down only as years accumulate.

So a decline that hits all published anomalies at once can be told from a market-wide movement only through staggered dates or through the assumption that a haircut is proportional. Both sources are at work in the real panel, and the second is an assumption about functional form that the data cannot confirm.

**Numbers for the real dates.** The table gives lower bounds for standard deviations of unbiased estimates at the start dates, sample ends, publication years and categories of the 206 anomalies known in January 2015, with the noise known. The first figure in a cell treats all other parameters as known and the second treats them as unknown. `scripts/identification_study.py` computes them from the covariance of the score over simulated panels.

| Half-life | True $`\gamma`$ | $`\gamma`$ | $`v_c`$ (true 0.0025) | $`v_o`$ (true 0.0049) | $`s`$ (true 0.26) | $`p`$ (true 0.58) | $`v_g`$ if free (true 0.0025) |
|---|---|---|---|---|---|---|---|
| none | 0.0000 | 0.0025, 0.0026 | 0.0012, 0.0012 | 0.0007, 0.0008 | 0.052, 0.055 | 0.044, 0.047 | at least 1.42 |
| 50 years | 0.0139 | 0.0054, 0.0057 | 0.0011, 0.0011 | 0.0007, 0.0007 | 0.058, 0.061 | 0.051, 0.056 | 0.0046 |
| 20 years | 0.0347 | 0.0092, 0.0093 | 0.0011, 0.0011 | 0.0007, 0.0007 | 0.054, 0.059 | 0.056, 0.061 | 0.0030 |
| 7 years | 0.0990 | 0.0214, 0.0222 | 0.0010, 0.0010 | 0.0007, 0.0007 | 0.060, 0.063 | 0.061, 0.064 | 0.0023 |

With 200 panels per row the figures carry a relative error of about 5 percent. The mean of the score over these panels is zero within three standard errors for every parameter, as it must be at the truth, except for $`v_g`$ without drift, where the panels fix $`\mu`$ at 0.15 while the model draws it from its prior. That entry is therefore the bound of Proposition 10. The other parameters cost each other little. No pair of $`\gamma`$, $`s`$ and $`p`$ has a correlation above 0.4, and the staggered dates separate the haircuts from drift well. The variance $`v_g`$ is different. Even with drift its bound is about as large as its true value or larger, which is weak identification at the size of the real panel and the reason for tying it to $`v_c`$.

## 7. What the haircuts are not

The parameters $`s`$ and $`p`$ are average proportional declines after two dates. They are not a model of selection and not an estimate of a causal effect.

A model of selection would say that a paper appears because its sample mean passed some hurdle. The sample mean of a published anomaly then exceeds its expected return by an amount that depends on the expected return itself. If returns have unit variance, the sample has $`T`$ months and publication requires a $`t`$ statistic above $`c`$, the excess is

```math
\mathrm E[\bar y \mid \bar y\sqrt T > c] - \theta = \frac{1}{\sqrt T}\,\frac{\varphi(c - \theta\sqrt T)}{1 - \Phi(c - \theta\sqrt T)} .
```

With $`T = 240`$ and $`c = 1.96`$ the share of the published mean that is due to selection is 41 percent for an expected Sharpe ratio of 0.10, 20 percent for 0.15 and 0.2 percent for 0.30. A common $`s`$ averages over such differences, and shrinkage towards the category and the market takes up part of the rest. Conditional on publication the in-sample noise is also no longer Gaussian with mean zero, so the Gaussian density of the original samples is an approximation. How much this matters for the drift rate is a question for simulation, and one of the processes of the simulation study publishes only the anomalies whose $`t`$ statistic exceeds 1.96.

The step from $`1-s`$ to $`1-p`$ happens in the January after publication. Anything else that changed for the same anomalies at about that time, such as cheaper trading, is included in it. McLean and Pontiff (2016) discuss the evidence for a causal reading. This study makes none.

**What a positive slope would mean.** $`\beta_T > 0`$ says that revisions of the drifting model predicted part of the static model's errors in the evaluation period. That is evidence about forecasts, conditional on the two models. It is what drifting expected returns would produce, and it is also what a wrong haircut, a single break or slow changes in risk that are priced correctly would produce. It does not show that the drift is mispricing, that it comes from arbitrage, or that it could be traded on.

Tests: `test_selection_does_not_act_as_a_common_haircut`, `test_the_common_variance_cannot_be_learned_without_drift`.

## 8. Open points

The parameter $`\gamma = 0`$ lies on the boundary of its space and the criterion is a plug-in, so the likelihood ratio does not have a $`\chi^2_1`$ law. Its null distribution is simulated. A null panel takes its expected returns and its yearly shocks from the fitted static model. Its noise is made of whole residual months, divided by their estimated size and drawn at random, which keeps the dependence across anomalies and the tails of each one, and of month sizes drawn in blocks of twelve consecutive months, which keeps volatility persistent. Where a month is placed at a date with more anomalies than it had, the missing entries come from their Gaussian law given the entries it has. Each null panel then goes through the whole estimation, noise included. The validity of this bootstrap is not proved. Its rejection rate under processes with and without drift is measured in `docs/simulation_study.md`. It does not preserve correlations that change over time.

The plug-in predictive densities ignore uncertainty about hyperparameters and noise and treat the size of the coming month as average. Their coverage is an empirical question.

Optimality of the drifting forecaster is relative to the model. If expected returns move by rare large breaks, as in Smith and Timmermann (2022), the filter remains the best linear one for the matching autocovariance and loses its claim to a correct density.

## 9. Tests for forecasts that learn from an expanding sample

The forecasts of a holdout year use the returns of the holdout years before it, and the hyperparameters are estimated again each January. Revisions therefore react to earlier errors, and the yearly terms of the slope are not independent. This section says what is being tested, when the yearly $`t`$ test controls it, and how wrong the test can be when it does not.

### 9.1 Three null hypotheses

Write $`X_g`$ for the average of $`a_t - \beta_0b_t`$ over year $`g = 1,\dots,q`$, and $`\mathcal F_g`$ for what is known at the end of that year.

```math
\begin{aligned}
\text{conditional:}\quad & \mathrm E[a_t - \beta_0b_t\mid\mathcal F_{t-1}] = 0 \ \text{ for every month},\\
\text{yearly:}\quad & \mathrm E X_g = 0 \ \text{ for every year},\\
\text{aggregate:}\quad & \textstyle\sum_g\mathrm E X_g = 0 .
\end{aligned}
```

Each implies the next. With years of equal length the aggregate null is $`\beta_T = \beta_0`$ and nothing more, since $`\beta_T`$ is a ratio of sums. The conditional null at $`\beta_0 = 0`$ says that the static forecast is right as far as the revision can tell, in every month. H1 was registered as a statement about the aggregate moment, and its $`t`$ test rests on a theorem for the yearly null, in which all group averages have the same mean. The gap between the two can be measured.

**Proposition 12 (means that only add up to zero).** Let $`X_1,\dots,X_q`$ be independent with $`X_g\sim N(\mu_g,\sigma_g^2)`$ and $`\sum_g\mu_g\le0`$. If all $`\sigma_g`$ are equal, the one-sided $`t`$ test rejects with probability at most its level, whatever the $`\mu_g`$. If they are not equal, this is false in general.

*Proof.* Let $`\sigma_g = \sigma`$. The mean $`\bar X`$ is normal with mean at most zero and variance $`\sigma^2/q`$ and is independent of the sum of squared deviations, which is $`\sigma^2`$ times a noncentral chi-squared variable with $`q-1`$ degrees of freedom. The noncentral variable is stochastically larger than the central one, so given any positive value of $`\bar X`$ the statistic exceeds $`c > 0`$ with a probability no larger than under $`\mu = 0`$, and a lower mean of $`\bar X`$ lowers the probability again. For the second claim let $`\sigma_g = 0`$ and $`\mu_g = m > 0`$ for $`g < q`$, $`\mu_q = -(q-1)m`$ and $`\sigma_q = qm`$. With $`X_q = m(1+\delta)`$ the statistic is $`(q+\delta)/|\delta|`$, which grows without bound as $`\delta\to0`$. For $`q = 11`$ it exceeds 2.23 if $`-3.41 < \delta < 8.96`$, which has a probability of 0.21, and with means of zero in all years it never exceeds one. $`\square`$

The error depends on how unequal the years are. With the scales of the holdout, taken as the square roots of the yearly averages of $`b_t`$, a search over means that add up to zero finds a largest size of 2.5 percent at the nominal 2.5. If one year has three times the scale of the ten others it is 4.0 percent. In this holdout, then, the test controls the aggregate null about as well as the yearly one.

### 9.2 An exact test from signs

**Proposition 13 (sign test).** Let $`X_1,\dots,X_n`$ be adapted to $`\mathcal F_1\subset\dots\subset\mathcal F_n`$ with $`\Pr(X_s > 0\mid\mathcal F_{s-1}) \le \tfrac12`$ almost surely for every $`s`$. Then the number $`N`$ of positive terms is stochastically no larger than a binomial variable with $`n`$ trials and probability one half, and $`\Pr(\mathrm{Bin}(n,\tfrac12)\ge N)`$ is a valid $`p`$-value for every $`n`$.

*Proof.* Let $`U_1,\dots,U_n`$ be independent uniform variables, independent of everything else, and $`q_s = \Pr(X_s > 0\mid\mathcal F_{s-1}) \le \tfrac12`$. Set $`B_s = 1`$ if $`X_s > 0`$, and if $`X_s\le0`$ set $`B_s = 1\{U_s \le (\tfrac12 - q_s)/(1-q_s)\}`$. Given $`\mathcal F_{s-1}`$ and $`U_1,\dots,U_{s-1}`$, $`B_s`$ equals one with probability $`q_s + (1-q_s)\frac{1/2-q_s}{1-q_s} = \tfrac12`$. The $`B_s`$ are therefore independent fair coins, and $`1\{X_s>0\}\le B_s`$. $`\square`$

The condition holds for the terms of the slope in two cases. Take first months. If the error $`e_t - \beta d_t`$ is distributed symmetrically around zero given $`\mathcal F_{t-1}`$ and the anomalies that are present, then $`a_t - \beta_0b_t`$ is a linear form of it with known coefficients, plus $`(\beta-\beta_0)b_t`$, so its conditional median is not positive whenever $`\beta\le\beta_0`$. The size of the month, its tails and the dependence across anomalies are free, and so is the way in which the forecaster chose $`d_t`$. Now take years. Let the revision be the one of 1 January, held fixed for the year, and the error that of the average of the year. The term is again a linear form with coefficients known on 1 January. Symmetry of the yearly error given what is known on that day is enough, and dependence between the months of the year is free as well. The monthly version uses more terms and needs the static forecast to be right month by month. The yearly version needs less and has little power with eleven years.

With a constant slope $`\beta`$ the monthly test also gives exact confidence sets. The term $`a_t - \beta_0b_t`$ is positive if and only if $`a_t/b_t > \beta_0`$, so a set for $`\beta`$ lies between two order statistics of the ratios $`a_t/b_t`$, as for a median.

### 9.3 The yearly t test

**Proposition 14 (scales settled in advance).** Let the vector of yearly averages $`X_{g,m}`$, $`g = 1,\dots,q`$, depend on an index $`m`$ that grows, and let there be scales $`\tau_m > 0`$ with

```math
\tau_m^{-1}(X_{1,m},\dots,X_{q,m}) \Rightarrow (\sigma_1Z_1,\dots,\sigma_qZ_q),
```

where $`Z_1,\dots,Z_q`$ are independent standard normal and $`(\sigma_1,\dots,\sigma_q)`$ is positive and independent of them. Then the two-sided $`t`$ test on the $`q`$ averages has an asymptotic size of at most its level, for levels up to 8.3 percent. The convergence holds if $`X_{g,m} = \sum_{t\in g}\xi_{t,m}`$ for a martingale difference array that satisfies the conditional Lindeberg condition and for which $`\tau_m^{-2}\sum_{t\in g}\mathrm E[\xi_{t,m}^2\mid\mathcal F_{t-1}] \to \sigma_g^2`$ in probability, where every $`\sigma_g`$ is known before the first year of the evaluation and the $`\sigma`$-fields are nested in $`m`$.

*Proof.* The $`t`$ statistic is a function of the vector that does not change with its scale and is continuous where the averages are not all equal, which has probability one in the limit. Given $`(\sigma_g)`$ the limit is a vector of independent centred normal variables with unequal variances. For these the two-sided $`t`$ test does not exceed its level up to 8.3 percent (Bakirov and Székely, 2005, as used by Ibragimov and Müller, 2010). Averaging over $`(\sigma_g)`$ keeps the bound. For the second statement the martingale central limit theorem holds stably when the limit of the conditional variance is a random variable measurable with respect to the past (Hall and Heyde, 1980, Theorem 3.2 and its corollary). Applied to every linear combination of the yearly sums it gives the joint limit, with Gaussian variables that are independent of the $`\sigma`$-field known at the start and hence of $`(\sigma_g)`$. $`\square`$

The condition says where learning can do harm. It is not the dependence of forecasts on the past as such, but a dependence of the *size* of later revisions on the errors of earlier holdout years. Two parts of a forecast have to be told apart. Hyperparameters are estimated from the whole history, and if they are consistent and regular, one more year moves them by an amount of order one over the number of years. The state is different. A filter with a positive rate of drift discounts old data, so it goes on reacting to the latest year however long the history is.

**Proposition 16 (when the scales settle).** (i) Let one series be $`y_a = \theta + \varepsilon_a`$ with $`\varepsilon_a\sim N(0,\sigma^2)`$ independent, and let the drifting forecaster know $`\mu`$, $`\sigma^2`$, $`\lambda > 0`$ and $`\gamma > 0`$. Let $`\phi = e^{-\gamma}`$, and let $`K\in(0,1)`$ be the steady-state gain, which solves $`P = \phi^2(1-K)P + (1-\phi^2)\lambda`$ and $`K = P/(P+\sigma^2)`$. Given the history before the evaluation, the variance of the revision after $`h`$ years of evaluation tends, as the length of the history grows, to

```math
\phi^2K^2\sigma^2\sum_{j=0}^{h-1}\{\phi(1-K)\}^{2j} > 0 .
```

(ii) Let the revision of 1 January of year $`g`$ be $`d_g`$, let its yearly term have the conditional variance $`s_g^2 = d_g^\top Q_gd_g`$, and suppose that given $`\mathcal F_0`$, the information at the start of the evaluation, $`d_g\sim N(m_g,R_g)`$ with $`Q_g`$ and $`R_g`$ known. Put $`M_g = Q_g^{1/2}R_gQ_g^{1/2}`$ and $`\sigma_g^2 = \mathrm E[s_g^2\mid\mathcal F_0] = m_g^\top Q_gm_g + \operatorname{tr}M_g`$. Then

```math
\frac{\operatorname{var}(s_g^2\mid\mathcal F_0)}{\sigma_g^4} \le \frac{4\,\lVert M_g\rVert}{\sigma_g^2} .
```

(iii) If the right side tends to zero for every $`g\le q`$, the ratios $`\sigma_g/\sigma_h`$ stay bounded and the yearly terms are $`X_g = s_gZ_g`$ with $`Z_g`$ standard normal and independent of $`\mathcal F_{g-1}`$, the yearly $`t`$ test has an asymptotic size of at most its level.

*Proof.* (i) In steady state the drifting forecast of the deviation from $`\mu`$ obeys $`u_{a+1} = \phi(1-K)u_a + \phi K(y_a-\mu)`$. Its dependence on the last $`h`$ errors is $`\phi K\sum_{j<h}\{\phi(1-K)\}^j\varepsilon_{a-j}`$, with the variance stated. The gain of the filter converges to $`K`$ from any starting variance. The static forecast is a posterior mean that gives each year a weight of order one over the number of years, so its dependence on the same errors vanishes. (ii) For a Gaussian vector, $`\operatorname{var}(d^\top Qd) = 2\operatorname{tr}M^2 + 4m^\top Q^{1/2}MQ^{1/2}m`$, and both $`\operatorname{tr}M^2\le\lVert M\rVert\operatorname{tr}M`$ and $`m^\top Q^{1/2}MQ^{1/2}m\le\lVert M\rVert\,m^\top Qm`$. (iii) By Chebyshev's inequality $`s_g/\sigma_g\to1`$ in probability, so $`X_g/\sigma_g - Z_g\to0`$. The $`Z_g`$ are independent of each other and of $`\mathcal F_0`$, to which the $`\sigma_g`$ belong. Divide by the largest $`\sigma_g`$ and pass to subsequences along which the ratios converge. The limit has the form of Proposition 14. $`\square`$

So a long history settles the scales of neither forecaster's revisions as long as the rate of drift is positive and fixed. Two things do. One is a memory that is long compared with the evaluation. If the rate tends to zero, $`K`$ does too, and the evaluation years have a vanishing share in the revision. The other is a wide cross-section in which no single direction dominates, since $`s_g^2`$ is then an average over many errors. With a half-life of 25 years and eleven years of evaluation the first is not a good description here, and the frozen model relies on the second, whose size is measured at the end of this section. With a finite panel both are approximations. The next result needs neither.

**Proposition 15 (any reaction).** Let $`X_g = s_gZ_g`$ for $`g = 1,\dots,q`$, where $`Z_g`$ is standard normal and independent of $`\mathcal F_{g-1}`$ and $`s_g\ge0`$ is known given $`\mathcal F_{g-1}`$ or given $`\mathcal F_{g-1}`$ and a further variable of which $`Z_g`$ is independent. Let $`c > 0`$ and $`\ell = c\sqrt{q/(q-1+c^2)}`$, and define on the real line $`W_0(u) = 1\{u > \ell\}`$ and

```math
W_{k+1}(u) = \sup_{r\ge0}\,\mathrm E\,W_k\!\left(\frac{u+rZ}{\sqrt{1+r^2Z^2}}\right),\qquad Z\sim N(0,1).
```

Then the $`t`$ statistic $`T`$ of the $`q`$ terms satisfies $`\Pr(T > c)\le\tfrac12\{W_{q-1}(1)+W_{q-1}(-1)\}`$, and no smaller bound holds for all such $`(s_g)`$.

*Proof.* Let $`S_g`$ and $`V_g`$ be the sum and the sum of squares of the first $`g`$ terms. Since $`(q-1)\,\widehat{\mathrm{var}} = V_q - S_q^2/q`$, $`T > c`$ holds if and only if $`U_q = S_q/\sqrt{V_q} > \ell`$. If $`V_g > 0`$ and the next scale is $`s = r\sqrt{V_g}`$, then $`U_{g+1} = (U_g+rZ)/\sqrt{1+r^2Z^2}`$. By induction from the last year, $`\Pr(U_q > \ell\mid\mathcal F_g)\le W_{q-g}(U_g)`$, where a scale that depends on a further independent variable is an average over values of $`r`$ and cannot exceed the supremum. The first term that is not zero gives $`U = \pm1`$ with probability one half each. If that happens later than in the first year fewer steps are left, and $`W_k\le W_{k+1}`$ because $`r = 0`$ is allowed. Scales that come within any $`\epsilon`$ of each supremum are a function of $`U_g`$ and $`V_g`$ and are therefore admissible, which gives sharpness. $`\square`$

**Certified values.** The recursion has one dimension, and `scripts/certified_bound.py` bounds its solution from above with every numerical error on the safe side. Each $`W_k`$ is nondecreasing, because the map inside the expectation is increasing in $`u`$, so the step function that takes the value at the right end of every cell of a grid lies above it. With $`x = rZ = \tan\alpha`$ the next ratio is $`\sqrt{1+u^2}\,\sin(\alpha+\arctan u)`$, which exceeds a threshold on one interval of $`x`$ or outside of one. The expectation of a step function is therefore a finite sum of normal probabilities and needs no quadrature. For the supremum, let $`g(s)`$ be the expectation at $`r = e^s`$. Differentiating the density of $`x`$ twice gives

```math
g''(s) = \mathrm E\big[W_k\,(Z^4-4Z^2+1)\big],\qquad |g''(s)|\le\tfrac12(\sup W_k-\inf W_k)\,\mathrm E|Z^4-4Z^2+1|,
```

since $`\mathrm E(Z^4-4Z^2+1) = 0`$. Between two points of a grid in $`s`$ with step $`\eta`$ the supremum exceeds the larger value by at most $`\eta^2/8`$ times this bound. Below and above the grid each probability is replaced by its supremum over $`r`$. An allowance of $`10^{-9}`$ per step covers rounding, which is smaller by several orders of magnitude. The result is an upper bound on any grid and falls as the grid is refined. Simulating a strategy gives a lower bound, up to simulation error, so the two enclose the worst case.

| Statistic | Critical value | Nominal tail | Certified upper bound | Rate attained by a strategy, 95 percent interval |
|---|---|---|---|---|
| Nominal critical value | 2.228 | 0.0250 | 0.1966 | 0.1893 (0.1889 to 0.1897) |
| Critical value for any reaction | 3.210 | 0.0047 | 0.0247 | 0.0238 (0.0237 to 0.0240) |
| Registered statistic of the holdout | 3.552 | 0.0026 | 0.0123 | 0.0117 (0.0116 to 0.0118) |
| Statistic with the revision of 1 January held | 4.139 | 0.0010 | 0.0039 | 0.0037 (0.0036 to 0.0037) |

The answer has two sides. At the nominal critical value the worst case is about 19 percent in place of 2.5, so the yearly $`t`$ test is not valid for every forecaster that learns, and the nominal $`p`$-value of H1 is conditional on a limited reaction. At the statistic of the holdout the worst case is at most 0.013. Even a forecaster who chose the size of each year's revision in the most harmful way, knowing all earlier errors, would reach the observed statistic with a probability of about 1.2 percent. A critical value of 3.21 has a certified level of 2.5 percent under any reaction. It supports H1, and the slopes that it keeps run from 0.06 to 1.21. H1 is thus supported without a condition on the scales, by a smaller margin than the nominal figures suggest.

What remains assumed is the conditional null, that the term of a year is centred and normal given its past. Normality is asked of a weighted sum over some two hundred anomalies and twelve months, given the sizes of the months, so turbulent years and persistent volatility are allowed as long as they do not predict the sign of the errors. The scale of a year may depend on anything. One point needs care. The registered terms let both forecasts learn within the year, so their law given 1 January is not exactly normal. With the forecasts of 1 January held until December it is, under the conditional null with normal errors. That version of the statistic has a slope of 0.66 and a $`p`$-value of 0.0010, with a worst case of at most 0.004 (`scripts/january_terms.py`). In simulations the two versions have a correlation of 0.98.

**The reaction of the frozen model.** How much do the scales react in fact? The returns up to 2014 and the parameters of January 2015 are taken as given, and the years from 2015 to 2025 are drawn from the predictive law of the static model, in which the static forecast is right and both forecasts keep learning. Over 100,000 draws the scale of a later year varies around its median with a standard deviation of 5 to 6 percent, and in 2025 it stays between 0.83 and 1.24 times the median in 998 of 1,000 draws. If scales that are equal at the start may move by a factor of 1.2 in either direction, the worst case of the nominal test is 3.1 percent. The test itself rejects in 2.4 percent of the draws (standard error 0.05). The cross-section thus does in this panel what Proposition 16 describes, and for the frozen model the cost of learning is small. These draws hold the parameters, and `docs/calibration_study.md` reports panels in which everything is estimated again each January.

The results of this section were added after the holdout run. They examine the registered test and decide no hypothesis.

Tests: `test_sign_test_is_exact_for_forecasts_that_react`, `test_sign_intervals_cover`, `test_the_t_test_tolerates_scales_that_react`, `test_the_worst_case_is_attained_and_not_exceeded`, `tests/test_certified.py`, `test_a_long_history_does_not_settle_the_revision`, `test_a_wide_cross_section_settles_the_scale`, `test_means_that_add_up_to_zero_can_inflate_the_size`, `test_information_with_unknown_means_is_the_efficient_one`.

## References

Bakirov, N. K. and Székely, G. J. (2005). Student's t-test for Gaussian scale mixtures. *Zapiski Nauchnyh Seminarov POMI* 328, 5-19.

Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1), 291-311.

de Jong, P. (1989). Smoothing and interpolation with the state-space model. *Journal of the American Statistical Association* 84(408), 1085-1088.

Dufour, J.-M. (1997). Some impossibility theorems in econometrics with applications to structural and dynamic models. *Econometrica* 65(6), 1365-1388.

Fieller, E. C. (1954). Some problems in interval estimation. *Journal of the Royal Statistical Society B* 16(2), 175-185.

Giacomini, R. and White, H. (2006). Tests of conditional predictive ability. *Econometrica* 74(6), 1545-1578.

Gonçalves, S. and White, H. (2002). The bootstrap of the mean for dependent heterogeneous arrays. *Econometric Theory* 18(6), 1367-1384.

Hall, P. and Heyde, C. C. (1980). *Martingale Limit Theory and Its Application*. Academic Press.

Ibragimov, R. and Müller, U. K. (2010). t-statistic based correlation and heterogeneity robust inference. *Journal of Business and Economic Statistics* 28(4), 453-468.

Jensen, T. I., Kelly, B. and Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance* 78(5), 2465-2518.

Koopman, S. J. and Shephard, N. (1992). Exact score for time series models in state space form. *Biometrika* 79(4), 823-826.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217-1241.

Liu, C., Rubin, D. B. and Wu, Y. N. (1998). Parameter expansion to accelerate EM: the PX-EM algorithm. *Biometrika* 85(4), 755-770.

Marrow, B. and Nagel, S. (2024). Real-time discovery and tracking of return-based anomalies. Working paper, October 2024.

McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1), 5-32.

Neyman, J. and Scott, E. L. (1948). Consistent estimates based on partially consistent observations. *Econometrica* 16(1), 1-32.

Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428), 1303-1313.

Schäfer, J. and Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Statistical Applications in Genetics and Molecular Biology* 4(1), article 32.

Shao, X. (2010). The dependent wild bootstrap. *Journal of the American Statistical Association* 105(489), 218-235.

Shephard, N. G. and Harvey, A. C. (1990). On the probability of estimating a deterministic component in the local level model. *Journal of Time Series Analysis* 11(4), 339-347.

Smith, S. C. and Timmermann, A. (2022). Have risk premia vanished? *Journal of Financial Economics* 145(2), 553-576.
