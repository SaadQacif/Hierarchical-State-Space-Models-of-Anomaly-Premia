# Theory

This document states the model, derives the results the study leans on, and names what is not proved. Each numbered result is checked by a test, named at the end of its section.

## 1. Model

Let $`y_{it}`$ be the return of anomaly $`i`$ in month $`t`$ divided by a volatility known at the end of month $`t-1`$, so that expected values are monthly Sharpe ratios. Let $`a(t)`$ be the calendar year of month $`t`$, $`k(i)`$ the economic category of the anomaly, $`S_i`$ the last year of its original sample and $`P_i`$ its year of publication. The model is

```math
y_{it} = h_{it}\,\theta_{i,a(t)} + \varepsilon_{it}, \qquad \varepsilon_t \sim N(0, C/w_t),
```

```math
\theta_a - \mu\mathbf 1 = \phi\,(\theta_{a-1} - \mu\mathbf 1) + \eta_a, \qquad \eta_a \sim N\big(0, (1-\phi^2)V\big), \qquad \theta_1 - \mu\mathbf 1 \sim N(0, V),
```

```math
V = v_g\mathbf 1\mathbf 1^\top + v_c BB^\top + v_o I, \qquad \phi = e^{-\gamma},
```

where $`B`$ is the matrix of category memberships and $`\mu \sim N(0, 1)`$, a prior so wide in Sharpe units that it acts as flat. The loading $`h_{it}`$ equals one while the anomaly is in its original sample, $`1-s`$ between the end of the sample and publication, and $`1-p`$ after publication. The interval between sample end and publication identifies the part of the decline that comes from selecting impressive samples, because no reader could yet have traded on the paper. The further decline from $`1-s`$ to $`1-p`$ is what publication adds. This is the logic of McLean and Pontiff (2016), written as a loading on the state, so that the model stays linear and Gaussian once $`s`$ and $`p`$ are given.

The weight $`w_t`$ lets a whole month be calm or turbulent. Section 1.1 explains why it is needed and how it is estimated.

The process is stationary with covariance $`V`$ at every date. An anomaly whose data begin in 1963 and one whose data begin in 1990 therefore face the same prior, and $`V`$ keeps its meaning over any length of history. A random walk would let the prior dispersion of expected returns grow without bound.

The drift takes one step each January. Within a year the monthly returns are then independent draws with a common mean, which gives an exact compression.

**Proposition 1 (compression).** Let $`n`$ consecutive months of one year have the same $`m`$ series present, with loadings $`h`$ and weights $`w_1,\dots,w_n`$. Write $`W = \sum_t w_t`$, $`\bar y = \sum_t w_t y_t/W`$ and $`d_t = y_t - \bar y`$. Then

```math
\prod_{t=1}^{n} N\!\left(y_t; h\circ\theta, \tfrac{1}{w_t} C\right) = N\!\left(\bar y; h\circ\theta, \tfrac1W C\right)\, (2\pi)^{-\frac{(n-1)m}{2}}\, |C|^{-\frac{n-1}{2}}\, \Big(\tfrac{\prod_t w_t}{W}\Big)^{\frac m2}\, \exp\!\Big(-\tfrac12\sum_{t} w_t\, d_t^\top C^{-1} d_t\Big).
```

*Proof.* Expand $`y_t - h\circ\theta = d_t + (\bar y - h\circ\theta)`$ in the quadratic form. The cross terms vanish because $`\sum_t w_t d_t = 0`$, which leaves $`W(\bar y - h\circ\theta)^\top C^{-1}(\bar y - h\circ\theta)`$ and the weighted sum over deviations. Collecting the powers of $`2\pi`$, $`|C|`$, $`w_t`$ and $`W`$ gives the constants. $`\square`$

The factor beside the density of $`\bar y`$ does not involve $`\theta`$, $`\phi`$, $`V`$, $`s`$, $`p`$ or $`\mu`$. Given $`C`$ and the weights, hyperparameters can be estimated from yearly averages without loss, which cuts the number of filtering steps by twelve.

### 1.1 Noise

With fixed weights, $`\sum_t w_t d_t d_t^\top/(n-1)`$ is unbiased for $`C`$ whatever path the expected returns take from year to year, because $`\theta`$ cancels from $`d_t`$. Noise can therefore be estimated without touching the question under study, and all methods share one estimate.

The weights are there because Gaussian noise of constant size is a dangerous assumption for this question. If all anomalies are turbulent in the same month, the average of that year moves far from the other years, and a model that knows only constant noise can explain the movement only by drift. Student noise can be written as Gaussian noise whose precision $`w_t`$ is random. Given $`C`$ and a prior with $`\nu`$ degrees of freedom, the posterior mean of $`w_t`$ is $`(\nu + m)/(\nu + e_t^\top C^{-1}e_t)`$. With $`m`$ near two hundred the cross-section measures the size of the month almost directly and the choice $`\nu = 5`$ hardly matters. The estimator alternates between $`C`$ given the weights and the weights given $`C`$, with deviations from the year's average in place of $`e_t`$. Only $`C/w_t`$ is identified, so the weights are scaled to average one. For the next month, whose size is unknown, the predictive covariance uses the past average of $`1/w_t`$.

Tests: `test_likelihood_equals_the_dense_gaussian_density`, `test_prediction_equals_dense_conditioning`, `test_month_by_month_updates_match_the_compressed_year`, `test_weighted_months_match_the_dense_density`, `test_pooled_covariance_ignores_yearly_expected_returns`, `test_month_weights_recover_a_common_scale`.

## 2. What the model nests

**Proposition 2.** (i) With $`\gamma = 0`$ and $`s = p = 0`$ the posterior mean of the expected returns in a balanced panel of $`T`$ months is $`\Omega(\Omega + C/T)^{-1}\bar y`$ with $`\Omega = V + \mathbf 1\mathbf 1^\top`$, the static hierarchical shrinkage estimator of the kind used by Jensen, Kelly and Pedersen (2023). (ii) With $`\gamma = 0`$ and $`s, p`$ free it is that estimator with a publication haircut. (iii) As $`\gamma \to \infty`$ the past carries no information about the deviations from $`\mu`$, and on 1 January every anomaly in the same stage receives the same forecast.

*Proof.* For (i), $`\gamma = 0`$ makes $`\theta`$ constant with prior covariance $`\Omega`$ and mean zero, and $`\bar y`$ is sufficient by Proposition 1 applied to all $`T`$ months, here with weights of one. The formula is the Gaussian conditional mean. (ii) is the same statement with loadings. For (iii), $`\phi^2 V \to 0`$ removes the carried-over covariance between years. $`\square`$

**Exponential weights.** Take one series with a random-walk mean, $`q`$ the ratio of the monthly drift variance to the noise variance. The steady-state Kalman gain is $`K = \tfrac12(\sqrt{q^2+4q} - q)`$ and the filter weights the past by $`(1-K)^{j}`$ at lag $`j`$. Weighting by $`e^{-\delta j}`$ is therefore the choice $`q = K^2/(1-K)`$ with $`K = 1 - e^{-\delta}`$. Marrow and Nagel (2024) report $`\delta`$ near $`0.008`$ per month for portfolios formed on past returns, which maps to $`q \approx 6.4\times10^{-5}`$. They choose $`\delta`$ by past squared forecast error and note that a marginal likelihood is unavailable to them because drift is not part of their model. Here it is part of the model, so its rate has a likelihood. The mapping is exact for one series in steady state only. With shrinkage across anomalies the two procedures differ.

Tests: `test_static_limit_is_the_closed_form_shrinkage_posterior`, `test_small_drift_converges_to_the_static_model`, `test_steady_state_weights_are_exponential`.

## 3. How much drift can be seen, and what it is worth

Consider a balanced panel over $`A`$ years with $`h = 1`$ and $`\mu`$ known, and set $`\sigma^2 = 1/12`$. Drift covariance and prior covariance are proportional, so one change of basis handles both. Let $`W`$ solve the generalised eigenproblem $`VW = CW\Lambda`$ with $`W^\top C W = I`$. The transformed yearly averages $`x_{ja} = (W^\top\bar y_a)_j`$ are independent across $`j`$, with

```math
x_{ja} = z_{ja} + e_{ja}, \qquad \operatorname{cov}(z_{ja}, z_{jb}) = \lambda_j e^{-\gamma|a-b|}, \qquad e_{ja}\sim N(0,\sigma^2).
```

A panel of correlated anomalies is thus a collection of scalar series that differ only in their signal variance $`\lambda_j`$.

**Proposition 3 (information about drift).** The Fisher information about $`\gamma`$ at $`\gamma = 0`$, with the other parameters known, is

```math
I_A = \frac12\sum_j \operatorname{tr}\big[(\Omega_j^{-1}\lambda_j D)^2\big], \qquad \Omega_j = \lambda_j\mathbf 1\mathbf 1^\top + \sigma^2 I, \qquad D_{ab} = |a-b|,
```

and $`I_A \big/ \big(\tfrac{A^4}{45}\sum_j \lambda_j^2/\sigma^4\big) \to 1`$ as $`A \to \infty`$.

*Proof.* The covariance of mode $`j`$ is differentiable at zero from the right with derivative $`-\lambda_j D`$, and the information about a covariance parameter in a centred Gaussian vector is $`\tfrac12\operatorname{tr}[(\Omega^{-1}\dot\Omega)^2]`$. This gives the first claim, with independence across modes giving the sum. For the limit, $`\sigma^2\Omega_j^{-1} = I - w_A\mathbf 1\mathbf 1^\top/A`$ with $`w_A = A\lambda_j/(A\lambda_j+\sigma^2) \to 1`$, so $`\sigma^2\Omega_j^{-1}`$ tends to the projection $`M`$ that removes means. Since $`|a-b| = a + b - 2\min(a,b)`$, we have $`MDM = -2MKM`$ with $`K_{ab} = \min(a,b)`$. The matrix $`MKM`$ is the covariance of demeaned partial sums of unit noise. Scaled by $`A^{-2}`$, its eigenvalues converge to $`(\pi\ell)^{-2}`$, $`\ell = 1, 2, \dots`$, those of demeaned Brownian motion, and they are dominated by a summable sequence, so $`\operatorname{tr}[(MKM)^2] \sim A^4\sum_\ell(\pi\ell)^{-4} = A^4/90`$. Hence $`\operatorname{tr}[(MDM)^2] \sim 4A^4/90`$ and the information is $`\tfrac12(\lambda_j/\sigma^2)^2\cdot 4A^4/90`$. It remains to bound the effect of $`1 - w_A = O(1/A)`$. Write $`\sigma^2\Omega_j^{-1} = M + (1-w_A)J`$ with $`J = \mathbf 1\mathbf 1^\top/A`$. The products in the trace that contain $`J`$ involve $`\lVert D\rVert_F^2 = O(A^4)`$ times at least one factor $`1-w_A`$, hence are $`O(A^3)`$. $`\square`$

Two consequences matter for design. Precision about the drift rate grows with the square of the number of years, against the square root for the number of independent anomalies. And a single series says little, which is the reason to pool: in the local-level model the maximum likelihood estimate of the drift variance is exactly zero with positive probability even when the truth is not (Shephard and Harvey, 1990).

**Proposition 4 (value of drift).** Let $`P^s_j`$ and $`P^d_j`$ be the posterior variances of $`z_{j,A+1}`$ claimed by the static and by the drifting forecaster, each knowing $`\lambda_j`$, and $`R^s_j`$ the actual mean squared error of the static one when the truth drifts at rate $`\gamma`$. The expected gain in joint log score for the first month of year $`A+1`$ is

```math
G = \frac12\sum_j\left[\log\frac{1+P^s_j}{1+P^d_j} + \frac{1+R^s_j}{1+P^s_j} - 1\right] \;\ge\; 0 .
```

*Proof.* In the eigenbasis the monthly noise, with weights of one, has unit variance and modes are independent, and the Jacobian of the change of basis cancels in the difference. For each mode the predictive density is Gaussian with variance $`1+P`$, the expected squared error is $`1+P^d_j`$ for the drifting forecaster, whose model is correct, and $`1+R^s_j`$ for the static one. Taking expectations of the log densities gives the bracket. It is an expected Kullback-Leibler divergence, hence not negative. $`\square`$

If the forecast month carries a loading $`h`$ while the history carries one, $`P^s_j`$, $`P^d_j`$ and $`R^s_j`$ are each multiplied by $`h^2`$. After a haircut of 58 percent the factor is $`0.42^2 \approx 0.18`$, so the value of tracking an anomaly falls much faster than its return does. The table in `docs/simulation_study.md` evaluates the gain at the dimensions of the real panel.

Tests: `test_modes_split_a_balanced_panel_into_scalar_models`, `test_information_is_the_variance_of_the_score`, `test_information_approaches_its_fourth_power_law`, `test_expected_gain_matches_simulation`.

## 4. The slope of realised returns on forecast revisions

A log score difference mixes two questions: whether the drifting forecast contains information that the static one lacks, and whether using it in full lowers the error. One regression slope separates them. Let $`m^s_t`$ and $`m^d_t`$ be the static and drifting forecasts of $`y_t`$, $`d_t = m^d_t - m^s_t`$ and $`e_t = y_t - m^s_t`$. Define

```math
\hat\beta = \frac{\sum_t d_t^\top C_t^{-1} e_t}{\sum_t d_t^\top C_t^{-1} d_t}, \qquad B = \sum_t d_t^\top C_t^{-1} d_t .
```

**Proposition 5.** (i) The drifting forecast has the lower $`C^{-1}`$-weighted squared error over the evaluation months if and only if $`\hat\beta > \tfrac12`$. (ii) If the static forecast is the conditional mean of $`y_t`$, each term of the numerator has conditional mean zero. If the drifting forecast is the conditional mean, each term of the numerator has conditional mean $`d_t^\top C_t^{-1} d_t`$, so that $`\hat\beta`$ is centred on one. (iii) Suppose the drifting forecast is the conditional mean, the conditional covariance of $`y_t`$ is $`C_t`$, and the revisions are treated as given. Then the $`z`$ statistic for $`\beta = 0`$ is centred on $`\sqrt B`$ and the one for $`\beta = \tfrac12`$, which is the comparison of weighted errors, on $`\tfrac12\sqrt B`$.

*Proof.* For (i), $`(y_t - m^d_t) = e_t - d_t`$, so the static weighted error minus the drifting one is $`\sum_t (2d_t^\top C_t^{-1}e_t - d_t^\top C_t^{-1}d_t) = 2B(\hat\beta - \tfrac12)`$. For (ii), $`d_t`$ and $`C_t`$ are functions of the past, and the conditional mean of $`e_t`$ is zero in the first case and $`d_t`$ in the second. For (iii), $`\sum_t d_t^\top C_t^{-1}e_t`$ then has mean $`B`$ and variance $`B`$, and $`\hat\beta`$ has standard deviation $`1/\sqrt B`$ around one. $`\square`$

A test of equal accuracy between nested forecasts therefore has half the $`z`$ statistic of a test for added information. The point is that of Clark and West (2007), here in a form where the slope itself has a scale: zero means that forecast revisions carry nothing, one means that they come true on average, and one half is where using them in full breaks even. The quantity $`B`$ does not involve the outcomes of the month it scores, and $`1/\sqrt B`$ says how sharp the test can be.

In the data the conditional covariance is $`C_t`$, scaled by the size of the month, plus posterior variance, and $`C_t`$ is estimated, so (iii) is a guide to design and not the basis of inference. Intervals come from a block bootstrap of $`d_t^\top C_t^{-1}e_t - \beta_0\, d_t^\top C_t^{-1}d_t`$.

Test: `test_slope_terms_are_the_change_in_weighted_error`.

## 5. No information from the future

The forecast for month $`t`$ of year $`a`$ uses the returns of anomalies published in or before year $`a-1`$, through month $`t-1`$, a noise covariance and hyperparameters computed on the first of January of year $`a`$, and publication metadata of those same anomalies. This holds by construction. It is tested in two ways: rewriting every return from a date onward leaves all earlier scores bit-identical, and rewriting the history of an anomaly that is not yet published changes nothing before its publication.

One channel cannot be closed. The data are today's reconstruction of each anomaly, with today's CRSP file, and not the numbers an investor held at the time. Results are conditional on the recorded data release.

Tests: `test_forecasts_do_not_use_the_future`, `test_unpublished_anomalies_do_not_leak`.

## 6. What is not identified or not proved

The market-wide variance $`v_g`$ belongs to a single path, and with $`\gamma = 0`$ it is not identified at all, since $`\mu`$ absorbs the only draw. It is tied to $`v_c`$ in the primary model, and the cases $`v_g = 0`$ and $`v_g`$ free are ablations.

A market-wide decline that arrives while many anomalies are being published can be read either as a publication effect $`p`$ or as a movement of the common deviation. Staggered publication dates separate the two only to the extent that anomalies published at different times share the calendar. The study makes no causal claim about publication.

At $`\gamma = 0`$ the parameter lies on the boundary of its space, so the likelihood ratio does not have a $`\chi^2_1`$ law. Its null distribution is simulated.

Proposition 3 takes the variances and $`\mu`$ as known and the panel as balanced. No closed form is given for the unbalanced panel with estimated hyperparameters. The simulation study measures that case.

The plug-in predictive densities ignore uncertainty about hyperparameters and about $`C`$, and treat the size of the coming month as average. Whether this matters at these dimensions is an empirical question, answered by coverage in the simulations and on development data.

Optimality of the drifting forecaster is relative to the model. If expected returns move by rare large breaks, as in Smith and Timmermann (2022), the filter remains the best linear one for the matching autocovariance and loses its claim to a correct density.
