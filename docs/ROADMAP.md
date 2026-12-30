# Roadmap

The order of work and the state of each phase are in the work plan at the end of [AUDIT.md](../AUDIT.md). The table lists the points at which the study itself moves forward.

| Step | Content | State |
|---|---|---|
| 1 | Model, exact filter, noise estimator, marginal likelihood, real-time scoring, theory notes | done |
| 2 | Tests for the slope, covariance with missing months, numerical checks | done |
| 3 | Preregistration draft and first simulation study of recovery, size and power | done |
| 4 | Full simulation study: wrong models, selection, yearly refits, null distribution for H4 | running |
| 5 | Data pipeline: release 2026.10 read at run time, digests, volatility scaling, eligibility, missing-data report | code done, waits for the real file |
| 6 | The six simpler rules, each tested against a closed form or an independent implementation | done |
| 7 | Development study, 1990 to 2009: half-life of the exponential rule, check of the noise model, calibration, ablations, power recomputed with the estimated noise structure | |
| 8 | Validation run, 2010 to 2014, once; test of H4 on data to 2014 | |
| 9 | Freeze of the preregistration | |
| 10 | Holdout run, 2015 to 2025, once | |
| 11 | Report | |
