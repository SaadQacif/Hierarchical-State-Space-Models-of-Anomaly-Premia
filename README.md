# Hierarchical State-Space Models of Anomaly Premia

Two hundred or so stock market anomalies have been published. Their average returns fell after publication, and the usual way to estimate what is left treats each expected return as a constant to be shrunk. This repository asks whether expected returns drift, and whether a forecaster who estimates the rate of drift from past data alone predicts later returns better.

The model is a hierarchical state-space model for volatility-scaled long-short returns. Expected returns follow a stationary process around a common mean, share market-wide and category-level movements, and lose a share of their size after the original sample and again after publication. Constant expected returns are the special case of zero drift, so the comparison is between two versions of one likelihood that differ in a single parameter.

The study is at the stage before data. The filter, the estimator, the real-time scoring and the inference are written and tested, and their behaviour is measured on synthetic panels with the dates of the real one. No anomaly return has been downloaded. The pipeline that will read the returns, the simpler rules of comparison and the command that evaluates a period are written and tested on made-up files, and the months from 2015 on are locked in the code until the preregistration is frozen. The design is in [PREREGISTRATION.md](PREREGISTRATION.md), which is a draft. The derivations are in [docs/theory.md](docs/theory.md). The synthetic results are in [docs/simulation_study.md](docs/simulation_study.md) for the whole procedure and in [docs/inference_study.md](docs/inference_study.md) for the test. [docs/literature.md](docs/literature.md) compares the study with earlier work. [AUDIT.md](AUDIT.md) records each known deficiency with its correction and its evidence, and holds the work plan.

## Running it

```bash
python -m pip install -e ".[dev]"
python -m pytest
python scripts/simulation_study.py --cell drift20 --first 0 --count 20
python scripts/simulation_report.py
python scripts/process_study.py --panels 200
python scripts/process_report.py
python scripts/inference_study.py --replications 8000
python scripts/inference_report.py
python scripts/covariance_study.py
python scripts/identification_study.py
python scripts/numerics_study.py
```

The process study is the long one, about thirty seconds per panel and core for 3,400 panels. It uses every core, may be stopped at any time, and goes on from where it was when the same command is given again. Each script writes its table to `results`. The study scripts download the public documentation file of the Open Source Asset Pricing project, which holds sample and publication years but no returns, and check its digest.

## Data and terms

Anomaly returns come from [Open Source Asset Pricing](https://www.openassetpricing.com) (Chen and Zimmermann, 2022), whose [dataset card](https://huggingface.co/datasets/OpenSourceAP/CrossSection) states a CC BY 4.0 licence. Factor returns come from the [Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), which does not allow redistribution. No return from either source is stored here. This project is not connected with the providers of either.

Results concern portfolio returns before trading costs and are not evidence of a tradable profit.

The code is released under the MIT licence.
