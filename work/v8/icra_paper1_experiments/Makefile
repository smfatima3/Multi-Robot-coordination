.PHONY: setup test p0 phase-a phase-b phase-c aggregate figures env

setup:
	python -m pip install -U pip
	python -m pip install -r requirements.txt
	python -m pip install -e .

test:
	bash scripts/check_package.sh

p0:
	python experiments/p0_validate.py --require-rware

phase-a:
	bash scripts/run_phase_a.sh

phase-b:
	bash scripts/run_phase_b.sh

phase-c:
	bash scripts/run_phase_c.sh

aggregate:
	python analysis/aggregate_results.py --root results --output results/all_evaluations.csv

figures:
	python analysis/make_figures.py --output-dir paper/figures

env:
	bash scripts/capture_environment.sh
