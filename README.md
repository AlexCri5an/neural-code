# Neural Code

This repository studies whether asking for clarification changes code generation on paired clear and underspecified tasks from McEval-Hard and SWE-bench Verified.

## What can be reproduced

The report in `analysis/final/` can be regenerated from compact run records under `results/`. For a GitHub checkout to regenerate it, include these compact records in the repository. The default `make analyze-study` command reads the four run directories named in the Makefile. Those records contain the run manifests, extracted cells, question labels, evaluation results, and SWE-bench evaluation reports used by the analysis.

The large `inference.jsonl` transcripts and `swebench/mini-extra/` agent workspaces are excluded from Git. The analysis does not read them. Keep the compact result files and reports under `results/` when publishing the project; they are required inputs for regenerating the report.

The statistical tables are deterministic for the same code, input records, Python version, and analysis parameters. `analysis_metadata.json` records input hashes and a generation timestamp, so that file's timestamp changes on each run. Repeating model inference is not guaranteed to produce identical outputs: model providers can change deployed models and sampling behavior.

## Requirements

- Python 3.13.5, specified in `.python-version` (the package metadata permits Python 3.11 and newer)
- [uv](https://docs.astral.sh/uv/) for the locked Python environment
- GNU Make and Bash (the Makefile uses Bash syntax)
- Docker with Buildx and `linux/amd64` support for benchmark evaluation; Apple Silicon requires Docker emulation
- API credentials and the configured local proxy model for new inference runs

The offline report regeneration is intended for macOS and Linux environments with Python 3.13.5 and `uv`. The Makefile does not target native Windows; use WSL2 with Docker Desktop integration there. New benchmark runs additionally depend on Docker image availability, disk space, network access, model-provider availability, and credentials. These external services mean a full inference rerun cannot be guaranteed to return identical results or run on every device.

## Set up a fresh checkout

Install Git, Python 3.13.5, `uv`, GNU Make, and Bash first. Install `uv` using its [official instructions](https://docs.astral.sh/uv/getting-started/installation/), then let it install the pinned Python interpreter:

```sh
uv python install 3.13.5
```

From the repository root, install the exact dependencies recorded by `uv.lock`:

```sh
make setup
```

This installs the project, development tools, mini-SWE-agent, and the official SWE-bench evaluation CLI. The equivalent direct command is:

```sh
uv sync --locked --extra dev --extra swebench-agent --extra swebench-eval
```

Run the offline project checks with:

```sh
make check
```

This checks lockfile consistency, Ruff lint, and the test suite. Use `make help` to see the available workflows.

## Reproduce the checked-in report

The published analysis does not call model APIs or require Docker. After setup, run:

```sh
make analyze-study
```

By default, it reads these four inputs:

- `results/gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples`
- `results/gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples`
- `results/inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples`
- `results/inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples`

The required files are `run.json`, `summary.json`, `cells.jsonl`, `question_labels.jsonl`, and `question_label_summary.json`. McEval runs also need `results.jsonl`; SWE-bench runs need the official evaluation report files referenced by `run.json` under `swebench/evaluation/`.

To analyze different run directories, pass them explicitly:

```sh
make analyze-study ANALYSIS_RUN_DIRS="results/run-a results/run-b"
```

The outputs are written to `analysis/final/` by default. Set `ANALYSIS_OUTPUT_DIR` to use another directory.

### Analysis parameters

The analysis exports point estimates and paired permutation-test p-values. It does not calculate confidence intervals or bootstrap samples.

- `PERMUTATION_REPLICATES=20000` controls the number of task-level paired sign-flip permutations used for hypothesis tests. More permutations improve p-value resolution and take longer.
- `ANALYSIS_SEED=20261213` fixes the random signs used by those permutation tests, so p-values repeat for the same inputs, code, Python version, and settings.

The default permutation count and seed are part of the analysis configuration. To change them, pass `PERMUTATION_REPLICATES` or `ANALYSIS_SEED` to `make analyze-study`; the resulting p-values can differ.

## Data and run provenance

The curated inputs and merged `data/combined_dataset.jsonl` are included in the repository. `data/raw/` is a local download cache and is ignored by Git. To fetch fresh upstream raw pools, run `uv run --locked neural-code download`; optionally pass `--mceval` or `--swebench` to download only one source. This downloads McEval-Hard and SWE-bench Verified from Hugging Face.

The curation commands are `uv run --locked neural-code curate-mceval` and `uv run --locked neural-code curate-swebench`; they use OpenRouter models and can produce different text on each run. `uv run --locked neural-code merge-tasks` rebuilds `data/combined_dataset.jsonl` and its CSV from the curated JSONL files. The checked-in curated files and combined dataset are the canonical inputs for the reported results. Do not rerun LLM curation when reproducing the checked-in analysis.

Each run manifest stores the full `combined_dataset.jsonl` hash used by that run. The two historical McEval runs used different full combined datasets, so those hashes correctly differ. Both also store the same `mceval_prompt_set` fingerprint because all McEval prompt pairs match. This fingerprint covers task IDs and both prompt variants; it is checked against the prompts saved in the extracted run cells.

## Run new experiments

Choose one of the two tested models in `configs/experiment.yaml` and add the credential required by its `api_key_env` to a local `.env` file. `gpt-6-luna` uses `OPENAI_API_KEY`; `thinkingmachines/Inkling-2-Mini-TEE` uses `CHUTES_API_KEY`. Start from the template:

```sh
cp .env.example .env
```

The default Condition B proxy in `configs/experiment.yaml` uses a local Ollama-compatible endpoint and the `granite4.2:3b` model. Make sure that endpoint and model are available, or edit the proxy configuration. Credentials for OpenRouter curation, the OpenAI judge, and both tested models are listed in `.env.example`; only credentials for the steps you run are needed.

### McEval-Hard

Pull the pinned evaluation image once, then run the workflow:

```sh
make pull-mceval
make run-mceval MODEL=gpt-6-luna N=50 SAMPLES=3
```

Omit `N=50` to use every McEval task in the combined dataset. The workflow runs inference, extracts cells, evaluates them in the pinned Docker image, and writes a run summary.

### SWE-bench Verified

Fetch the task definitions at the pinned commit, check Docker and CLI readiness, then run:

```sh
make setup-swebench-tasks
make doctor
make run-swebench MODEL=gpt-6-luna N=50 SAMPLES=3
```

Omit `N=50` to use every SWE-bench task in the combined dataset. The task definitions come from `SWE-bench/swe-bench-tasks` commit `3d07b464b7b311a0cbfb5ed5b2d8a3b96f84a33d`. The official runner builds missing task images as needed.

The Makefile generates one `RUN_ID` per workflow invocation and passes it through all stages. When running stages separately or resuming later, pass the same explicit ID to each command, for example:

```sh
make infer MODEL=gpt-6-luna SOURCE=mceval RUN_ID=my-run
make extract RUN_ID=my-run
make eval-mceval RUN_ID=my-run
make analyze RUN_ID=my-run
```

New inference calls use remote model services and may incur provider costs. API-side model changes and sampling mean regenerated outputs may differ from the checked-in study runs.

## Label questions for a new run

Question labels are produced by an OpenAI judge and saved with the run. New runs are stored under `runs/`. To label another run, set `RUN_DIR` and, if needed, `JUDGE_MODEL`:

```sh
make label-questions RUN_DIR=runs/my-run JUDGE_MODEL=gpt-6.1-terra
```

This requires `OPENAI_API_KEY` in `.env`. `analyze-study` requires complete labels for all questions in each run.

### Recreate the four-run study analysis

The study analysis expects two models across both benchmarks, 50 tasks per run, three samples, and run folder names that identify each model consistently. Set explicit run IDs so the model grouping is preserved:

```sh
make run-mceval MODEL=gpt-6-luna N=50 SAMPLES=3 RUN_ID=gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples
make run-swebench MODEL=gpt-6-luna N=50 SAMPLES=3 RUN_ID=gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples
make run-mceval MODEL=thinkingmachines/Inkling-2-Mini-TEE N=50 SAMPLES=3 RUN_ID=inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples
make run-swebench MODEL=thinkingmachines/Inkling-2-Mini-TEE N=50 SAMPLES=3 RUN_ID=inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples
```

Each workflow writes to `runs/<RUN_ID>`. Label the questions in each completed run, then point the analysis at those four directories:

```sh
make label-questions RUN_DIR=runs/gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples
make label-questions RUN_DIR=runs/gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples
make label-questions RUN_DIR=runs/inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples
make label-questions RUN_DIR=runs/inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples
make analyze-study ANALYSIS_RUN_DIRS="runs/gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples runs/gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples runs/inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples runs/inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples"
```

This full rerun calls the configured providers, uses Docker, may incur model costs, and is not guaranteed to reproduce identical model outputs. To reproduce the report's exact input results without those calls, use the checked-in compact records and the earlier `make analyze-study` command.
