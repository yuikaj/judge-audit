PYTHON ?= .venv/bin/python

.PHONY: help install test demo free paid cross-model figures all clean-cache

help:
	@echo "judge-audit"
	@echo ""
	@echo "  make install   editable install with dev extras"
	@echo "  make test      run the test suite"
	@echo "  make demo      the two experiments that cost nothing (~2 min)"
	@echo "  make free      alias for demo"
	@echo "  make paid      the live-judge experiments (~\$$20 of model usage)"
	@echo "  make figures   re-render README figures from reports/*.json"
	@echo "  make all       everything, then figures"
	@echo ""
	@echo "Judgments are cached per replicate, so re-running 'paid' after the"
	@echo "first time costs nothing unless items or replicates change."

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

# Experiments 1 and 2 read only public datasets: no model calls, no spend.
demo free:
	$(PYTHON) scripts/01_agreement.py
	@echo
	$(PYTHON) scripts/02_position.py
	@echo
	$(PYTHON) scripts/09_self_preference.py

# Experiments 3 and 4 call a live judge. Dry-run first to see the call count.
paid:
	$(PYTHON) scripts/03_self_consistency.py --n-items 100 --replicates 3
	@echo
	$(PYTHON) scripts/04_domain.py --n-items 100 --replicates 2
	@echo
	$(PYTHON) scripts/05_rubric.py --n-items 50 --replicates 3
	@echo
	$(PYTHON) scripts/06_domain_knowledge.py --n-items 100 --replicates 2
	@echo
	$(PYTHON) scripts/08_calibration.py --n-items 100 --replicates 2

# Free: compares cached per-model runs of experiment 3.
cross-model:
	$(PYTHON) scripts/03_self_consistency.py --n-items 100 --replicates 3 --model claude-sonnet-5
	$(PYTHON) scripts/07_cross_model.py

figures:
	$(PYTHON) scripts/make_figures.py

all: demo paid figures

# Deletes cached judgments. Every judgment must then be paid for again.
clean-cache:
	rm -rf .judge-cache
