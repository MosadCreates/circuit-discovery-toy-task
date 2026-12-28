.PHONY: train analyse check-run report check test site serve-docs clean setup setup-cpu setup-linux

# Rebuild every table, figure and document from saved results.
report:
	python src/report.py

check:
	python src/report.py --check

# Every run needs its own name: make train RUN=my-seed0
train: check-run
	python src/training/train.py --config configs/training/default.yaml --run_name $(RUN)

analyse: check-run
	python src/run_analysis.py --run $(RUN)

check-run:
	$(if $(RUN),,$(error Set a run name, e.g. make $(MAKECMDGOALS) RUN=my-seed0))

test:
	pytest tests/ -v --tb=short

site: check
	mkdocs build --clean --strict -d site

serve-docs:
	mkdocs serve

# Removes only what can be rebuilt. Results and checkpoints are never touched.
clean:
	python -c "import shutil, pathlib; shutil.rmtree('site', ignore_errors=True); [shutil.rmtree(p, ignore_errors=True) for d in ('src', 'tests') for p in pathlib.Path(d).rglob('__pycache__')]"

setup:
	powershell -ExecutionPolicy Bypass -File setup.ps1

setup-cpu:
	powershell -ExecutionPolicy Bypass -File setup.ps1 -CPU

setup-linux:
	./setup.sh
