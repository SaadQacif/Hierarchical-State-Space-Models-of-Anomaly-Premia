# Dynamic Shrinkage of Published Anomalies

Two hundred or so stock market anomalies have been published. Their average returns fell after publication, and the usual way to estimate what is left treats each expected return as a constant to be shrunk. This repository asks whether expected returns drift, and whether a forecaster who estimates the rate of drift from past data alone predicts later returns better.

The model is a hierarchical state-space model for volatility-scaled long-short returns. Expected returns follow a stationary process around a common mean, share market-wide and category-level movements, and lose a share of their size after the original sample and again after publication. Constant expected returns are the special case of zero drift, so the comparison is between two versions of one likelihood that differ in a single parameter.

The study is at the stage before data. The filter, the estimator, the real-time scoring and the inference are written and tested, and their behaviour is measured on synthetic panels with the dates of the real one. No anomaly return has been downloaded. The design is in [PREREGISTRATION.md](PREREGISTRATION.md), which is a draft. The derivations are in [docs/theory.md](docs/theory.md), the synthetic results in [docs/simulation_study.md](docs/simulation_study.md), and the order of work in [docs/ROADMAP.md](docs/ROADMAP.md).

## Running it

```bash
python -m pip install -e ".[dev]"
python -m pytest
python scripts/simulation_study.py --cell drift20 --first 0 --count 20
python scripts/simulation_report.py
```

The simulation script downloads the public documentation file of the Open Source Asset Pricing project, which holds sample and publication years but no returns, and checks its digest.

## Data and terms

Anomaly returns come from [Open Source Asset Pricing](https://www.openassetpricing.com) (Chen and Zimmermann, 2022), whose [dataset card](https://huggingface.co/datasets/OpenSourceAP/CrossSection) states a CC BY 4.0 licence. Factor returns come from the [Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), which does not allow redistribution. No return from either source is stored here. This project is not connected with the providers of either.

Results concern portfolio returns before trading costs and are not evidence of a tradable profit.

The code is released under the MIT licence.
