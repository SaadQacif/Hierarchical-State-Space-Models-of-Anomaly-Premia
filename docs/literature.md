# Related work

This note places the study among earlier ones and says what is and is not new in it. The last column of the table states how far each source was read, so that a reader knows how much weight a line can carry.

## The question in one paragraph

Three findings are well established. Average returns of published anomalies are lower after publication (McLean and Pontiff, 2016). Shrinking noisy sample means towards a common prior is better than testing them one at a time (Chen and Zimmermann, 2020; Jensen, Kelly and Pedersen, 2023). And premia are not constant over decades (Haddad, Kozak and Santosh, 2020; Smith and Timmermann, 2022). The study asks whether the third finding, put inside the second, helps a forecaster who already allows for the first. The comparison is between two versions of one hierarchical model that differ in a single parameter, the yearly rate at which expected returns drift.

## Comparison

| Work | What expected returns do | How shrinkage or decay is set | Evaluation | Difference from this study | Read |
|---|---|---|---|---|---|
| McLean and Pontiff (2016) | Two steps down, after the sample and after publication | Pooled regression with two dummies | In sample, 97 predictors | Here the two steps are nuisance parameters of both models, estimated in real time, and are given no causal reading | figures from secondary sources |
| Chen and Zimmermann (2020) | Constant | Normal prior and a model of publication by $`t`$ hurdle | In sample and after publication | Models selection, which this study does not. Has no drift | abstract |
| Chinco, Neuhierl and Weber (2021) | Constant, zero prior mean | Prior variance estimated from discovered predictors | Trading out of sample from 1979, each predictor from its publication on | Same rule for when an anomaly enters. Has no drift and no categories | in part |
| Jensen, Kelly and Pedersen (2023) | Constant | Hierarchical empirical Bayes by theme and region | In sample, across countries, and by yearly re-estimation | The static model here is of this kind, with haircuts added | in part |
| Haddad, Kozak and Santosh (2020) | Move with valuation ratios | Regression on the ratios of leading components | Out of sample | Uses predictors of premia. Here only past returns are used | abstract |
| Falck, Rej and Thesmar (2022) | Cut after publication, by an amount that depends on traits of the anomaly | Cross-sectional regression of the share kept | After publication, 72 anomalies | Explains differences in the cut. Here one cut is shared, which finding 10 of `AUDIT.md` lists as a limit | in part |
| Penasse (2022) | Fall while an anomaly is arbitraged away | Theory of returns during decay | Theory with an application | Realised returns are high while expected returns fall, an effect that a drifting mean cannot represent | abstract |
| Smith and Timmermann (2022) | Jump at a few common dates | Bayesian panel with unknown breaks | In sample, forecasts in an appendix | Breaks in place of drift, at the level of stocks. A process with breaks is in the simulations | in part |
| Smith (2022) | Jump, together with the set of characteristics that matter | Bayesian selection with breaks | Portfolios out of sample | Selects characteristics and does not track published portfolios | abstract |
| Marrow and Nagel (2024) | Constant in the model, with old data discounted | Discount rate chosen by past squared error | Real time, portfolios on past returns | Closest in aim. Drift is not part of their likelihood, so its rate has no estimate and no test there. Their portfolios are generated and not published ones | in part |
| Qiu (2026) | Drift, with jumps | Kalman filter with fixed state variance against a switching model | Predictive regressions on model disagreement | Uses filters on factors, and does not compare static with drifting shrinkage as forecasts | in part |
| Gonçalves, Loudis and Ogden (2026) | Constant after publication | Weights set at publication | Real-time alphas, 177 anomalies of the same data source | Shows that real-time alphas are near zero on average, which is a reason to claim no trading value here | in part |

## What the study adds

It adds a comparison. The works above, as far as they were read, do not report a likelihood-based estimate of a drift rate inside hierarchical shrinkage of published anomalies, judged in real time against the same model without drift. That sentence rests on a search in December 2026 over the sources named here and those they cite, and on the parts that were read. It is a statement about that search and not a proof of priority.

None of the methods is new. The filter, the score, the shrinkage of covariances, the $`t`$ test on groups and the inversion of a test for a ratio are standard, and `docs/theory.md` cites their sources. The closed form for the information about a small drift rate and the bound for the market-wide variance are elementary calculations for this model. They may exist elsewhere in the literature on local-level models, where related results on small variances go back at least to Shephard and Harvey (1990).

## Methods from other fields

For comparing forecasts of nested models the study follows the point of Clark and West (2007), that the larger model is penalised for estimating parameters that are zero, and tests a moment that isolates added information. For dependence over eleven years it uses few groups with a $`t`$ test (Ibragimov and Müller, 2010) in place of a long-run variance. For weak identification of the slope it reports sets that may be unbounded (Fieller, 1954; Dufour, 1997). For many correlated noise series it uses shrinkage of pairwise correlations (Schäfer and Strimmer, 2005), after a comparison with the EM algorithm.

## References

Works cited in `docs/theory.md` are listed there. The others are these.

Chen, A. Y. and Zimmermann, T. (2020). Publication bias and the cross-section of stock returns. *Review of Asset Pricing Studies* 10(2), 249-289.

Chinco, A., Neuhierl, A. and Weber, M. (2021). Estimating the anomaly base rate. *Journal of Financial Economics* 140(1), 101-126.

Falck, A., Rej, A. and Thesmar, D. (2022). When do systematic strategies decay? *Quantitative Finance* 22(11), 1955-1969.

Gonçalves, A. S., Loudis, J. A. and Ogden, R. E. (2026). Real time investor alphas and the survival of the anomaly zoo. Working paper, July 2026.

Haddad, V., Kozak, S. and Santosh, S. (2020). Factor timing. *Review of Financial Studies* 33(5), 1980-2018.

Penasse, J. (2022). Understanding alpha decay. *Management Science* 68(5), 3966-3973.

Qiu, Y. (2026). Mislearning of factor risk premia under structural breaks. arXiv 2603.21672.

Smith, S. C. (2022). Time-variation, multiple testing, and the factor zoo. *International Review of Financial Analysis* 84, 102394.
