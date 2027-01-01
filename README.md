# Hierarchical State-Space Models of Anomaly Premia

Two hundred or so stock market anomalies have been published. Their average returns fell after publication, and the usual way to estimate what is left treats each expected return as a constant to be shrunk. This repository asks whether expected returns drift, and whether a forecaster who estimates the rate of drift from past data alone predicts later returns better.

The model is a hierarchical state-space model for volatility-scaled long-short returns. Expected returns follow a stationary process around a common mean, share market-wide and category-level movements, and lose a share of their size after the original sample and again after publication. Constant expected returns are the special case of zero drift, so the comparison is between two versions of one likelihood that differ in a single parameter. Both versions contain shocks that last one calendar year, so that only movements that persist count as drift.

The design has been settled on forecasts for 1990 to 2009, which are reported in [docs/development_study.md](docs/development_study.md). The validation period, 2010 to 2014, was then run once and is reported in [docs/validation_study.md](docs/validation_study.md). In both periods the revisions made by the drifting model predict part of the errors of the static model, with a slope of 0.69 and 0.62 where zero means no information and one means revisions of the right size, and the gain in accuracy is small. The months from 2015 on are the holdout. They have not been read, and the code refuses to read them until the preregistration is frozen. The design is in [PREREGISTRATION.md](PREREGISTRATION.md), which is a draft. The derivations are in [docs/theory.md](docs/theory.md). The synthetic results are in [docs/simulation_study.md](docs/simulation_study.md) for seventeen processes and in [docs/inference_study.md](docs/inference_study.md) for the test. [docs/literature.md](docs/literature.md) compares the study with earlier work. [AUDIT.md](AUDIT.md) records each known deficiency with its correction and its evidence, and holds the work plan.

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
python scripts/process_study.py --panels 200
python scripts/process_report.py
python scripts/inference_study.py --replications 8000
python scripts/inference_report.py
python scripts/covariance_study.py
python scripts/identification_study.py
python scripts/numerics_study.py
```

The first commands read the returns, which `prepare_data.py` downloads and checks against the recorded digest. The process study is the long one, about a minute per panel and core for 3,400 panels, and the calibrated study takes about two minutes per panel. Both use every core, may be stopped at any time, and go on from where they were when the same command is given again. Each script writes its table to `results`. The study scripts download the public documentation file of the Open Source Asset Pricing project, which holds sample and publication years but no returns, and check its digest.

## Data and terms

Anomaly returns come from [Open Source Asset Pricing](https://www.openassetpricing.com) (Chen and Zimmermann, 2022), whose [dataset card](https://huggingface.co/datasets/OpenSourceAP/CrossSection) states a CC BY 4.0 licence. Factor returns come from the [Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), which does not allow redistribution. No return from either source is stored here. This project is not connected with the providers of either.

Results concern portfolio returns before trading costs and are not evidence of a tradable profit.

The code and the documents of this repository are released under the [Apache License 2.0](LICENSE). A copy or a modified version has to keep the copyright notice and the [NOTICE](NOTICE) file, and has to state what was changed. The returns keep the terms of their providers.
