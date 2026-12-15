SHELL := /bin/bash
.DEFAULT_GOAL := help

#shared options keep the commands consistent
CLI ?= uv run --locked neural-code
MODEL ?=
SOURCE ?= mceval
TASK ?=
N ?=
SAMPLES ?= 3
WORKERS ?= 1
INFERENCE_WORKERS ?= 1
JUDGE_MODEL ?= gpt-6.1-terra
JUDGE_WORKERS ?= 12
ANALYSIS_RUN_DIRS ?= results/gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples results/gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples results/inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples results/inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples
ANALYSIS_OUTPUT_DIR ?= analysis/final
#these settings reproduce the saved study analysis
PERMUTATION_REPLICATES ?= 20000
ANALYSIS_SEED ?= 20261213
#the task checkout stays pinned to the version used in the experiment
SWE_BENCH_TASKS_DIR ?= vendor/swe-bench-tasks
SWE_BENCH_TASKS_COMMIT ?= 3d07b464b7b311a0cbfb5ed5b2d8a3b96f84a33d
RUN_ID := $(shell date -u +%Y%m%dT%H%M%SZ)$(if $(MODEL),-$(notdir $(MODEL)),)

.PHONY: help setup setup-swebench-tasks doctor pull-mceval infer extract eval-mceval \
	eval-swebench build-swebench-images analyze label-questions analyze-study \
	lock-check lint test check run-mceval run-swebench

#list the commands people usually need
help:
	@printf '%s\n' \
		'setup              Install project dependencies' \
		'setup-swebench-tasks Fetch the pinned SWE-bench task definitions' \
		'check              Check the lockfile, lint, and run tests' \
		'doctor             Check Docker and benchmark setup' \
		'pull-mceval        Pull the McEval runtime image' \
		'infer              Generate or resume model outputs for the same RUN_ID' \
		'extract            Extract run cells' \
		'eval-mceval        Evaluate McEval outputs' \
		'eval-swebench      Evaluate SWE-bench patches' \
		'build-swebench-images Build and verify task images one at a time' \
		'analyze            Summarize a run' \
		'label-questions   Label Condition B questions with an OpenAI judge' \
		'analyze-study     Validate all runs and export report-ready metrics' \
		'run-mceval         Run the full McEval workflow' \
		'run-swebench       Run the full SWE-bench workflow'

#install the same extras used by checks and evaluations
setup:
	uv sync --locked --extra dev --extra swebench-agent --extra swebench-eval

#reuse the checkout only when it has the expected commit
setup-swebench-tasks:
	@if [[ -d "$(SWE_BENCH_TASKS_DIR)/.git" ]]; then \
		actual=$$(git -C "$(SWE_BENCH_TASKS_DIR)" rev-parse HEAD); \
		if [[ "$$actual" != "$(SWE_BENCH_TASKS_COMMIT)" ]]; then \
			echo 'SWE-bench task checkout has a different commit; inspect it before replacing it.'; \
			exit 1; \
		fi; \
	else \
		mkdir -p "$$(dirname "$(SWE_BENCH_TASKS_DIR)")"; \
		git clone --filter=blob:none --no-checkout https://github.com/SWE-bench/swe-bench-tasks.git "$(SWE_BENCH_TASKS_DIR)" && \
		git -C "$(SWE_BENCH_TASKS_DIR)" fetch --depth 1 origin "$(SWE_BENCH_TASKS_COMMIT)" && \
		git -C "$(SWE_BENCH_TASKS_DIR)" checkout --detach FETCH_HEAD; \
	fi

#check that pyproject and uv.lock still match
lock-check:
	uv lock --check

#run the linter on project code and tests
lint:
	uv run --locked --extra dev --extra swebench-agent --extra swebench-eval ruff check src tests

#run the test suite with the locked environment
test:
	uv run --locked --extra dev --extra swebench-agent --extra swebench-eval pytest -q

#run the local checks as one command
check: lock-check lint test

#check Docker and benchmark tools before an evaluation
doctor:
	$(CLI) doctor

#download the pinned McEval evaluation image
pull-mceval:
	docker pull --platform linux/amd64 multilingualnlp/mceval@sha256:4735da5db683f96aef4b3d849881fa7ddf865a480ce55287f0019b4f377c52a5

#keep each workflow on one run id so later steps find its files
infer:
	@if [[ -z "$(MODEL)" ]]; then echo 'Set MODEL=<configured model name>'; exit 2; fi
	$(CLI) infer --model "$(MODEL)" --source "$(SOURCE)" --run-id "$(RUN_ID)" --samples "$(SAMPLES)" --workers "$(INFERENCE_WORKERS)" $(if $(TASK),--task "$(TASK)",) $(if $(N),--n "$(N)",) $(if $(CONDITION),--condition "$(CONDITION)",) $(if $(VARIANT),--variant "$(VARIANT)",)

#turn inference logs into one record per experiment cell
extract:
	$(CLI) extract --run-id "$(RUN_ID)"

#evaluate the saved cells with McEval's test suites
eval-mceval:
	$(CLI) evaluate-mceval --run-id "$(RUN_ID)" --workers "$(WORKERS)"

#evaluate model patches with the official SWE-bench runner
eval-swebench:
	$(CLI) evaluate-swebench --run-id "$(RUN_ID)" --workers "$(WORKERS)"

#build any SWE-bench task images missing from Docker
build-swebench-images:
	$(CLI) build-swebench-images --run-id "$(RUN_ID)"

#write the summary for one completed run
analyze:
	$(CLI) analyze --run-id "$(RUN_ID)"

#label questions in a run with the configured judge model
label-questions:
	@if [[ -z "$(RUN_DIR)" ]]; then echo 'Set RUN_DIR=runs/<run-folder>'; exit 2; fi
	$(CLI) label-questions --run-dir "$(RUN_DIR)" --model "$(JUDGE_MODEL)" --workers "$(JUDGE_WORKERS)"

#rebuild the report from the four saved runs
analyze-study:
	$(CLI) analyze-study --run-dirs $(ANALYSIS_RUN_DIRS) --output-dir "$(ANALYSIS_OUTPUT_DIR)" --permutation-replicates "$(PERMUTATION_REPLICATES)" --seed "$(ANALYSIS_SEED)"

#run inference, extraction, evaluation, and summary for McEval
run-mceval:
	$(MAKE) infer SOURCE=mceval RUN_ID="$(RUN_ID)" INFERENCE_WORKERS="$(INFERENCE_WORKERS)"
	$(MAKE) extract RUN_ID="$(RUN_ID)"
	$(MAKE) eval-mceval RUN_ID="$(RUN_ID)" WORKERS="$(WORKERS)"
	$(MAKE) analyze RUN_ID="$(RUN_ID)"

#run inference, extraction, evaluation, and summary for SWE-bench
run-swebench:
	$(MAKE) infer SOURCE=swebench RUN_ID="$(RUN_ID)" INFERENCE_WORKERS="$(INFERENCE_WORKERS)"
	$(MAKE) extract RUN_ID="$(RUN_ID)"
	$(MAKE) eval-swebench RUN_ID="$(RUN_ID)" WORKERS="$(WORKERS)"
	$(MAKE) analyze RUN_ID="$(RUN_ID)"
