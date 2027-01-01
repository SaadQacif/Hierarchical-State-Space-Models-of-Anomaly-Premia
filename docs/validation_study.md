# Validation study

The years 2010 to 2014 were evaluated once, on 1 January 2027, after the design had been settled on the years before and committed (5cec38a). The purpose is to confirm that the procedure does what it says on data that played no part in its choice. Nothing in the specification changed afterwards. With five calendar years the tests have four degrees of freedom, and the period is not part of the confirmatory claims.

## Forecasts

Between 165 and 198 published anomalies are forecast in each year. The estimated rate of drift lies between 0.027 and 0.032, which is a half-life of 22 to 26 years and agrees with the value of 0.028 to 0.033 estimated in the last years of the development period.

The slope of realised returns on the revisions of the drifting model is 0.62, with a 95 percent set from 0.40 to 0.83 and a one-sided $`p`$-value of 0.001 against zero. The development years gave 0.69. Against the break-even value of one half the $`p`$-value is 0.10. The moving-block bootstrap gives the same slope with a set from 0.39 to 0.84. The version weighted by calm months gives 0.73 with a set from 0.51 to 1.02. In the terms of the preregistration H1 would be supported and H2 would not.

The difference in joint log predictive density is 0.0007 per return and month in favour of the drifting model, with a one-sided $`p`$-value of 0.01.

| Forecast of the yearly average | Mean squared error | $`p`$-value |
|---|---|---|
| drifting model | 0.0556 | |
| static model | 0.0560 | |
| average kept since publication | 0.0565 | 0.29 |
| static, discounted with a half-life of 2 years | 0.0580 | 0.29 |
| static without haircuts | 0.0608 | 0.14 |
| own average | 0.0654 | 0.14 |
| own average of discoveries, zero otherwise | 0.0656 | 0.14 |
| zero | 0.0683 | 0.13 |

The drifting model has the lowest error, and with five years no comparison is significant after Holm's correction. The discounted rule, which led in the development years, is fourth here.

These years were calm. The squared distance of the returns from their forecast is 0.50 with a target of one, and 96 percent of the returns lie in their 90 percent intervals. The predictive densities take the size of a coming month to be the average of the past, so they are too wide in calm years, as they are too narrow in turbulent ones. The primary test compares whole years and does not use the size of a month.

## Variants

The variants were run after the main result and are descriptive.

| Version | Slope | 95 percent set | Rate in 2014 | Error, static | Error, drifting | Distance |
|---|---|---|---|---|---|---|
| as in the study | 0.62 | 0.40 to 0.83 | 0.027 | 0.0560 | 0.0556 | 0.50 |
| no category term | 0.65 | 0.40 to 0.87 | 0.026 | 0.0561 | 0.0559 | 0.50 |
| no market-wide variance | 0.61 | 0.25 to 0.98 | 0.031 | 0.0560 | 0.0554 | 0.50 |
| free market-wide variance | 0.62 | 0.41 to 0.82 | 0.026 | 0.0560 | 0.0558 | 0.50 |
| no haircuts | 0.73 | 0.62 to 0.85 | 0.028 | 0.0608 | 0.0558 | 0.50 |
| no yearly shocks | 0.64 | 0.31 to 0.98 | 0.039 | 0.0561 | 0.0563 | 0.50 |
| random walk | 0.57 | 0.23 to 0.81 | 0.028 | 0.0560 | 0.0558 | 0.50 |
| no specific share | -0.29 | -0.47 to -0.09 | 0.374 | 0.0566 | 0.0590 | 1.33 |
| neither shocks nor share | 0.07 | -0.07 to 0.22 | 0.436 | 0.0577 | 0.0589 | 1.33 |
| uncorrelated noise | 0.07 | -0.32 to 0.68 | 0.486 | 0.0569 | 0.0610 | 0.56 |

The seven versions that keep the noise of the study have slopes between 0.57 and 0.73 and sets that exclude zero. In the three that change it, the slope is close to zero or negative. The specific share was introduced because of the development years, and these years confirm it: without it the estimated rate is above 0.37, the revisions carry no information, and the drifting model forecasts worse than the static one. A reader who doubts one element of this study should look at the noise first.

## Likelihood ratio test

On everything known in January 2015, with 206 anomalies, the likelihood ratio of zero drift is 286.9. The largest of the 199 ratios simulated without drift is 3.9 and most are zero, so the $`p`$-value is 0.005, the smallest that 199 draws allow. H4 is supported. The estimated rate is 0.026 per year, a half-life of 26 years, and the haircuts are 0.16 after the sample and 0.24 after publication, against 0.24 and 0.34 in the static model.

The ratio is large, and it is still smaller than in the panels simulated with drift at the rate estimated in 2009, where its median is 981. Real premia therefore drift less regularly than the model says. A rejection of constant expected returns inside this model is also what a gradual decline after publication or a single break can produce (Section 5 of the preregistration), so it is not read as proof of a stationary drift.

## Conclusion

The procedure ran without intervention, every fit converged, and the results agree with the development years in the slope, in the rate of drift and in the order of H1 and H2. The improvement in accuracy is small: the mean squared error of a yearly average falls by 0.8 percent relative to the static model. What the two periods support is that the revisions of the drifting model point in the right direction and are too large by about a third.
