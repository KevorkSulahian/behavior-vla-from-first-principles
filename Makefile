# behavior-vla-from-first-principles — Track A (educational) entry points.
# Track B (historical) commands live in historical/commands/ and are approval-gated.
SHELL := /bin/bash
PY := .venv/bin/python
QUARTO ?= $(shell command -v quarto || echo $(HOME)/.local/bin/quarto)
UPSTREAM := historical/upstream/behavior-1k-solution
SOL_SHA := ca556f74a455cef7987a2be4537b5ac85cc56dd7
HF_REV := 89545bc1b7aa7f2e687bc0032d091f132d715d4e
NORMSTATS := data/samples/norm_stats_ckpt2/norm_stats.json
NORMSTATS_SHA := ccd14a0210fc59b2d2726ba599cc0c4b81347395dd60d2a15b334b28ed15a80b

.PHONY: code help setup doctor freeze fetch-normstats test test-slow test-all lint figures animations dashboard notebooks book book-check check

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

setup:           ## create Track A env (uv, Python 3.12, CPU torch)
	uv sync

doctor:          ## read-only hardware/software probe -> reports/hardware_profile.md
	bash scripts/doctor.sh

freeze:          ## clone the winning repo at the pinned commit (+ submodules); never --remote
	@if [ ! -d $(UPSTREAM) ]; then git clone https://github.com/IliaLarchenko/behavior-1k-solution.git $(UPSTREAM); fi
	git -C $(UPSTREAM) checkout -q $(SOL_SHA)
	git -C $(UPSTREAM) submodule update --init --recursive
	git -C $(UPSTREAM) submodule status --recursive

fetch-normstats: ## download ONE 18 MB norm_stats.json (checkpoint_2) and verify sha256
	@mkdir -p $(dir $(NORMSTATS))
	curl -sL -o $(NORMSTATS) "https://huggingface.co/IliaLarchenko/behavior_submission/resolve/$(HF_REV)/checkpoint_2/assets/IliaLarchenko/behavior_224_rgb/norm_stats.json"
	echo "$(NORMSTATS_SHA)  $(NORMSTATS)" | sha256sum -c -

test:            ## Tier 0: CPU unit/property/regression/smoke + exercise tests
	$(PY) -m pytest

test-slow:       ## Tier 1: execute notebooks
	$(PY) -m pytest -m slow

test-all: test test-slow

code:            ## export the book's MiniVLA cells to src/minivla and rebuild code/chNN notebooks
	$(PY) scripts/export_code.py
	$(PY) scripts/build_code_notebooks.py

lint:            ## ruff
	$(PY) -m ruff check src tests exercises scripts code

figures:         ## regenerate artifacts/figures (+ MANIFEST.yaml)
	$(PY) scripts/make_figures.py

animations:      ## regenerate the teaching animations (requires FFmpeg with libx264)
	$(PY) scripts/make_animations.py

dashboard:       ## provenance dashboard -> artifacts/tables/provenance_dashboard.html
	$(PY) scripts/build_dashboard.py

notebooks:       ## regenerate notebooks from book chapters
	$(PY) scripts/build_notebooks.py

book: notebooks    ## render the Quarto book -> book/_site/index.html
	mkdir -p book/figures && cp artifacts/figures/*.svg artifacts/figures/*.png book/figures/ 2>/dev/null || true
	cd book && PATH=$(CURDIR)/.venv/bin:$$PATH QUARTO_PYTHON=$(CURDIR)/.venv/bin/python $(QUARTO) render

book-check:      ## verify configured notebook coverage and local links after rendering
	$(PY) scripts/build_notebooks.py --check
	$(PY) scripts/check_book_links.py

check: lint test dashboard  ## everything CI runs
