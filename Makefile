# One target per stored result. The long ones resume where they stopped.
export PYTHONPATH := src
export OMP_NUM_THREADS := 1
PY := python
WORKERS ?= 4

.PHONY: check test identification covariance numerics inference processes data development validation calibrated drift-test readiness size exploratory replication verify records paper

check:
	ruff check . && ruff format --check . && mypy

test:
	$(PY) -m pytest -q --cov --cov-report=term-missing

identification:
	$(PY) scripts/identification_study.py

covariance:
	$(PY) scripts/covariance_study.py

numerics:
	$(PY) scripts/numerics_study.py

inference:
	$(PY) scripts/inference_study.py
	$(PY) scripts/inference_report.py

processes:
	$(PY) scripts/process_study.py --panels 200 --workers $(WORKERS)
	$(PY) scripts/process_report.py

data:
	$(PY) scripts/prepare_data.py

development: data
	$(PY) scripts/run_study.py development
	$(PY) scripts/run_ablations.py development --workers $(WORKERS)

calibrated:
	$(PY) scripts/calibrated_study.py --panels 80 --workers $(WORKERS)
	$(PY) scripts/calibrated_report.py

drift-test:
	$(PY) scripts/run_drift_test.py --workers $(WORKERS)

validation:
	$(PY) scripts/run_study.py validation
	$(PY) scripts/run_ablations.py validation --workers $(WORKERS)

readiness:
	$(PY) scripts/check_readiness.py --workers $(WORKERS)

size:
	$(PY) scripts/final_size.py --workers $(WORKERS)
	$(PY) scripts/calibrated_size.py --workers $(WORKERS)
	$(PY) scripts/size_report.py

exploratory:
	$(PY) scripts/forecast_paths.py
	$(PY) scripts/revision_parts.py
	$(PY) scripts/sign_test.py
	$(PY) scripts/january_terms.py
	$(PY) scripts/adaptive_size.py
	$(PY) scripts/certified_bound.py --workers $(WORKERS)

replication:
	$(PY) replication/replicate.py

verify:
	$(PY) scripts/verify_freeze.py
	$(PY) scripts/compare_holdout.py --reference

records:
	$(PY) scripts/archive_records.py unpack
	$(PY) scripts/process_report.py
	$(PY) scripts/calibrated_report.py
	$(PY) scripts/inference_report.py
	$(PY) scripts/size_report.py

paper:
	$(PY) scripts/paper_tables.py
	$(PY) scripts/paper_figures.py
	$(PY) scripts/check_paper.py
