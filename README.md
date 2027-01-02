# Hierarchical State-Space Models of Anomaly Premia

This study uses a panel of 212 published equity anomalies. Their average returns fell after publication, and the usual way to estimate what is left treats each expected return as a constant to be shrunk. This repository asks whether expected returns drift, and whether a forecaster who estimates the rate of drift from past data alone predicts later returns better.

The model is a hierarchical state-space model for volatility-scaled long-short returns. Expected returns follow a stationary process around a common mean, share market-wide and category-level movements, and lose a share of their size after the original sample and again after publication. Constant expected returns are the special case of zero drift, so the comparison is between two versions of one likelihood that differ in a single parameter. Both versions contain shocks that last one calendar year, so that only movements that persist count as drift.

The design has been settled on forecasts for 1990 to 2009, which are reported in [docs/development_study.md](docs/development_study.md). The validation period, 2010 to 2014, was then run once and is reported in [docs/validation_study.md](docs/validation_study.md). The months from 2015 to 2025 were the holdout, a pseudo out-of-sample test. They were evaluated once, after the design had been frozen, and the result is in [docs/holdout_study.md](docs/holdout_study.md).

The primary hypothesis is supported. The revisions made by the drifting model predict part of the errors of the static model, with a slope of 0.58 and a 95 percent confidence set from 0.21 to 1.00 ($`p = 0.003`$), where zero means no information and one means revisions of the right size. The development and validation periods gave 0.69 and 0.62. Whether using the revisions in full improves accuracy is not decided. The mean squared error of a yearly forecast is 2.2 percent lower than with constant expected returns, which is not significant. The forecasts keep learning during the holdout. If yearly terms are normal given the past, the $`p`$-value is at most 0.013 however the revisions react to earlier errors, a bound that includes the numerical error of its computation. The finding is conditional on a noise covariance that accounts for near-duplicate anomalies. Without that step the estimated rate of drift is more than ten times as high and the revisions carry no information, so apparent variation of expected returns can be an artefact of a misspecified covariance. Correlations that move through time can also produce a slope of about 0.1 without any drift, which the result exceeds ($`p = 0.008`$).

The paper is in [paper/main.pdf](paper/main.pdf). The design is in [PREREGISTRATION.md](PREREGISTRATION.md), version 1.0. The derivations are in [docs/theory.md](docs/theory.md). The synthetic results are in [docs/simulation_study.md](docs/simulation_study.md) for seventeen processes, in [docs/inference_study.md](docs/inference_study.md) for the test and in [docs/calibration_study.md](docs/calibration_study.md) for the size of the frozen model. A second program in `replication` shares no code with the package and reproduces the holdout from the published files. The workflow `reproduce`, started by hand on GitHub, downloads the returns from their publisher, runs the frozen commit on a fresh machine and compares the outcome with the stored one. Its run of 2 January 2027 gave every value again in every digit. The records of all synthetic panels are in `results/records` with their digests, seeds and versions, and every push restores them and computes the summaries again. [docs/literature.md](docs/literature.md) compares the study with earlier work. [AUDIT.md](AUDIT.md) records each known deficiency with its correction and its evidence, and holds the work plan.

## Running it

```bash
python -m pip install -e ".[dev]"
python -m pytest
python scripts/prepare_data.py
python scripts/run_study.py development
python scripts/run_ablations.py development
python scripts/calibrated_study.py --panels 80
python scripts/calibrated_report.py
python scripts/run_study.py validation
python scripts/run_drift_test.py
python scripts/check_readiness.py
python scripts/run_study.py holdout
python scripts/run_ablations.py holdout
make exploratory
make size
make replication
make verify
make records
make paper
python scripts/process_study.py --panels 200
python scripts/process_report.py
python scripts/inference_study.py --replications 8000
python scripts/inference_report.py
python scripts/covariance_study.py
python scripts/identification_study.py
python scripts/numerics_study.py
```

The first commands read the returns, which `prepare_data.py` downloads and checks against the recorded digest. The process study is the long one, about a minute per panel and core for 3,400 panels, and the studies that estimate everything again take two to four minutes per panel. Both use every core, may be stopped at any time, and go on from where they were when the same command is given again. Each script writes its table to `results`. The paper is provided as a PDF. `make paper` writes its tables and figures from the stored results, and `scripts/check_paper.py` compares the numbers in its text and every row of its tables with them, for which it needs `pdftotext`. The study scripts download the public documentation file of the Open Source Asset Pricing project, which holds sample and publication years but no returns, and check its digest.

## Data and terms

Anomaly returns come from [Open Source Asset Pricing](https://www.openassetpricing.com) (Chen and Zimmermann, 2022), whose [dataset card](https://huggingface.co/datasets/OpenSourceAP/CrossSection) states a CC BY 4.0 licence. No return is stored here. This project is not connected with its providers.

All results are conditional on one release of reconstructed returns, made in 2026 from databases that have been revised since the months they describe. The holdout is a pseudo out-of-sample test within that release and not a prospective experiment with the files that existed at each date. Results concern portfolio returns before trading costs and are not evidence of a tradable profit.

The code and the documents of this repository are released under the [Apache License 2.0](LICENSE). A copy or a modified version has to keep the copyright notice and the [NOTICE](NOTICE) file, and has to state what was changed. The returns keep the terms of their providers.
