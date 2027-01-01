# Related work

This note places the study among earlier ones and says what is and is not new in it. The last column of the table states how far each source was read, so that a reader knows how much weight a line can carry.

## The question in one paragraph

Three findings are well established. Average returns of published anomalies are lower after publication (McLean and Pontiff, 2016). Shrinking noisy sample means towards a common prior is better than testing them one at a time (Chen and Zimmermann, 2020; Jensen, Kelly and Pedersen, 2023). And premia are not constant over decades (Haddad, Kozak and Santosh, 2020; Smith and Timmermann, 2022). The study asks whether the third finding, put inside the second, helps a forecaster who already allows for the first. The comparison is between two versions of one hierarchical model that differ in a single parameter, the yearly rate at which expected returns drift.

## Comparison

| Work | What expected returns do | How shrinkage or decay is set | Evaluation | Difference from this study | Read |
|---|---|---|---|---|---|
| McLean and Pontiff (2016) | Two steps down, after the sample and after publication | Pooled regression with two dummies | In sample, 97 predictors | Here the two steps are nuisance parameters of both models, estimated in real time, and are given no causal reading | an earlier version with 82 characteristics nearly in full, the published figures from the abstract |
| Chen and Zimmermann (2020) | Constant | Student prior centred at zero and a model of publication by $`t`$ hurdle | In sample and after publication | Models selection, which this study does not. Has no drift | working paper, main text |
| Chinco, Neuhierl and Weber (2021) | Constant, zero prior mean | Prior variance estimated from discovered predictors | Trading out of sample from 1979, each predictor from its publication on | Same rule for when an anomaly enters. Its slopes are forecast month by month with an autoregression. Has no latent drift and no categories | working paper, main text |
| Jensen, Kelly and Pedersen (2023) | Constant | Hierarchical empirical Bayes by theme and region | In sample, across countries, and by yearly re-estimation | The static model here is of this kind, with haircuts added. Decay is the expected result of learning about a constant alpha there | main text |
| Haddad, Kozak and Santosh (2020) | Move with valuation ratios | Regression on the ratios of leading components | Out of sample | Uses predictors of premia. Here only past returns are used | working paper, main text |
| Falck, Rej and Thesmar (2022) | Cut after publication, by an amount that depends on traits of the anomaly | Cross-sectional regression of the share kept | After publication, 72 anomalies | Explains differences in the cut. Here one cut is shared, which finding 10 of `AUDIT.md` lists as a limit | in full |
| Penasse (2022) | Fall while an anomaly is arbitraged away | Theory of returns during decay | Theory with an application | Realised returns are high while expected returns fall, an effect that a drifting mean cannot represent | abstract |
| Smith and Timmermann (2022) | Jump at a few common dates | Bayesian panel with unknown breaks | In sample, forecasts in an appendix | Breaks in place of drift, at the level of stocks. Their Bayes factor prefers breaks to coefficients that follow a random walk, a comparison that is not made here. A process with breaks is in the simulations, and a static forecast averaged over one break is among the variants | working paper, without its appendix |
| Smith (2022) | Jump, together with the set of characteristics that matter | Bayesian selection with breaks | Portfolios out of sample | Selects characteristics and does not track published portfolios | abstract |
| Marrow and Nagel (2024) | Constant in the model, with old data discounted | Discount rate chosen by past squared error | Real time, portfolios on past returns | Closest in aim. Drift is not part of their likelihood, as they say themselves, so its rate has no estimate by likelihood and no test there. Their weights have a half-life of about 7.5 years. Their portfolios are generated and not published ones | in full |
| Qiu (2026) | Drift, with jumps | Kalman filter with fixed state variance against a switching model | Predictive regressions on model disagreement, for factors and 212 anomaly portfolios | Studies the disagreement of two models and does not compare static with drifting shrinkage as forecasts | in full |
| Gonçalves, Loudis and Ogden (2026) | Constant after publication | Weights set at publication | Real-time alphas, 177 anomalies of the same data source | Shows that real-time alphas are near zero on average, which is a reason to claim no trading value here | version of February 2025 in full |
| Feng and He (2022) | Move with observed characteristics and macroeconomic variables | Hierarchical prior across assets | Out of sample from 1999 | Shares the hierarchical prior. Time variation comes from observed variables and not from a latent state with a rate to estimate | working paper, main text |
| Cui, Feng, Ma and Su (2025) | Trend with breaks | Regression with piecewise constant coefficients | Out-of-sample timing of slope factors | Detects regimes of single factors. Has no shrinkage across published anomalies | abstract |

## What the study adds

It adds a comparison. The works above, as far as they were read, do not report a likelihood-based estimate of a drift rate inside hierarchical shrinkage of published anomalies, judged in real time against the same model without drift. That sentence rests on searches in December 2026 and January 2027 over the sources named here and those they cite, and on the parts that were read. It is a statement about that search and not a proof of priority.

The contribution lies in the integration, the theoretical characterisation and the preregistered empirical evaluation of hierarchical dynamic shrinkage for published anomaly premia. The components are established, and `docs/theory.md` cites their sources: the filter, the score, the shrinkage of covariances, the $`t`$ test on groups and the inversion of a test for a ratio. The closed form for the information about a small drift rate, the bound for the market-wide variance, and the conditions for tests of forecasts that learn were derived for this model. Related results on small variances in local-level models go back at least to Shephard and Harvey (1990).

An empirical result of a methodological kind stands beside the comparison. The estimated rate of drift is more than ten times as high if near-duplicate anomalies are left to the usual shrinkage of correlations, and the revisions then carry no information. Apparent variation of expected returns over time can thus be produced by a misspecified noise covariance.

## Methods from other fields

For comparing forecasts of nested models the study follows the point of Clark and West (2007), that the larger model is penalised for estimating parameters that are zero, and tests a moment that isolates added information. For dependence over eleven years it uses few groups with a $`t`$ test (Ibragimov and Müller, 2010) in place of a long-run variance. For weak identification of the slope it reports sets that may be unbounded (Fieller, 1954; Dufour, 1997). For many correlated noise series it uses shrinkage of pairwise correlations (Schäfer and Strimmer, 2005), after a comparison with the EM algorithm.

## References

Works cited in `docs/theory.md` are listed there. The others are these.

Chen, A. Y. and Zimmermann, T. (2020). Publication bias and the cross-section of stock returns. *Review of Asset Pricing Studies* 10(2), 249-289.

Chinco, A., Neuhierl, A. and Weber, M. (2021). Estimating the anomaly base rate. *Journal of Financial Economics* 140(1), 101-126.

Cui, L., Feng, G., Ma, J. and Su, Y. (2025). Breaks and trends in factor premia. Working paper, June 2025.

Falck, A., Rej, A. and Thesmar, D. (2022). When do systematic strategies decay? *Quantitative Finance* 22(11), 1955-1969.

Feng, G. and He, J. (2022). Factor investing: a Bayesian hierarchical approach. *Journal of Econometrics* 230(1), 183-200.

Gonçalves, A. S., Loudis, J. A. and Ogden, R. E. (2026). Real time investor alphas and the survival of the anomaly zoo. Working paper, July 2026.

Haddad, V., Kozak, S. and Santosh, S. (2020). Factor timing. *Review of Financial Studies* 33(5), 1980-2018.

Penasse, J. (2022). Understanding alpha decay. *Management Science* 68(5), 3966-3973.

Qiu, Y. (2026). Mislearning of factor risk premia under structural breaks. arXiv 2603.21672.

Smith, S. C. (2022). Time-variation, multiple testing, and the factor zoo. *International Review of Financial Analysis* 84, 102394.
