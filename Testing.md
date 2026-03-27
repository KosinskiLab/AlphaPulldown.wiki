# Testing

This page describes how AlphaPulldown tests are organized, what runs in CI, and where to look for coverage reports.

## Test suite layout

AlphaPulldown uses `pytest` for active CPU-side testing. The test tree is split by purpose:

- `test/unit/`: fast unit tests for pure helpers and small mocked components.
- `test/integration/`: CPU-only integration tests for filesystem, CLI, and module wiring.
- `test/functional/`: deterministic package-level tests that are heavier than unit/integration.
- `test/cluster/`: Slurm and GPU smoke tests, wrappers, and cluster-only utilities.
- `test/outdated/`: legacy tests kept only as a migration area; they are not part of default collection.
- `test/test_data/`: shared fixtures used by the active suites.

## Pytest markers

The active `pytest.ini` markers are:

- `unit`: fast unit tests.
- `integration`: CPU-only integration tests.
- `functional`: heavier but deterministic package tests.
- `cluster`: tests intended for cluster execution.
- `gpu`: tests that require a GPU.
- `slow`: intentionally slow tests.
- `external_tools`: tests that need optional heavyweight tools.
- `network`: tests that need network access.

By default, local `pytest` runs exclude:

```bash
not cluster and not gpu and not network and not external_tools
```

This keeps the default suite CPU-only and CI-friendly.

## Recommended local commands

Install the test dependencies:

```bash
pip install -e .[test]
```

Run the default active CPU suite:

```bash
pytest
```

Run only unit tests in parallel:

```bash
pytest -n auto --dist loadfile test/unit
```

Run the CPU CI-equivalent suite:

```bash
pytest -n auto --dist loadfile test/unit
pytest test/integration
```

Run coverage locally:

```bash
pytest -n auto --dist loadfile test/unit \
  --cov=alphapulldown \
  --cov-config=.coveragerc \
  --cov-report=

pytest test/integration \
  --cov=alphapulldown \
  --cov-config=.coveragerc \
  --cov-append \
  --cov-report=

coverage report --skip-covered --show-missing
coverage xml -o coverage.xml
coverage json -o coverage.json
coverage html -d htmlcov
python test/tools/check_function_coverage.py --report-only coverage.json
```

## Coverage policy

Coverage is scoped to the `alphapulldown/` package via `.coveragerc`.

- Vendored or nested projects such as `alphafold`, `alphafold3`, `ColabFold`, and `AlphaLink2` are out of scope.
- `alphapulldown/analysis_pipeline/af2plots` is also omitted from package coverage.

There are two coverage views:

1. Standard line/branch coverage from `pytest-cov`.
2. A separate AST-based function coverage report from `test/tools/check_function_coverage.py`.

The function coverage script is currently report-only. It helps identify functions that are still never executed by tests.

## GitHub Actions

The GitHub workflow has two main testing jobs:

### 1. Smoke tests

Runs on Python `3.10` and `3.11`:

- `pytest -n auto --dist loadfile test/unit`
- `pytest test/integration`

These jobs are CPU-only and do not collect coverage.

### 2. Coverage

Runs on Python `3.11`:

- unit coverage pass
- integration coverage pass with `--cov-append`
- `coverage report`
- `coverage xml`
- `coverage json`
- `coverage html`
- AST function coverage report

The coverage job currently enforces the package coverage floor configured in the workflow.

## Where to see coverage

### Locally

After a coverage run:

- terminal summary: `coverage report --skip-covered --show-missing`
- XML report: `coverage.xml`
- JSON report: `coverage.json`
- HTML report: `htmlcov/index.html`

### In GitHub Actions

Open the `coverage` job and download the `coverage-reports` artifact. It contains:

- `coverage.json`
- `coverage.xml`
- `htmlcov/`

## GPU and cluster tests

GPU inference and Slurm wrapper tests are intentionally not part of default CI because GitHub-hosted runners do not provide GPUs or Slurm.

Those tests live under `test/cluster/` and are meant to be run manually on an appropriate cluster environment.

## Current testing strategy

The current direction is to favor:

- direct unit tests for simple helpers,
- CPU-only integration tests for wiring,
- explicit GPU/cluster smoke tests only where model inference is actually needed.

This keeps CI reasonably fast while still improving real coverage of `alphapulldown/`.
