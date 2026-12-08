# Testing and CI Runbook

This folder documents the current regression-testing setup for `openamundsen_da`.

The `tests/unit/test_pbs_*.py` tests cover exact batch weights, annual member
continuity, forcing persistence and daily summaries in both spatial modes.
The [Rofental PBS example](../examples/README.md#try-the-particle-batch-smoother)
exercises the same method through the public project commands.

To compare continuous and windowed propagation with the real model, run
`python -m pytest -q tests/integration/test_ensemble_open_loop.py` in the
framework environment. The short two-member Rofental runs exercise the public
prepare/run commands with fixed corrections, a precipitation random walk and stationary AR(1) forcing.

The stationary forcing tests compare PF window restarts with a continuous reference,
check inheritance across terrain units and compare the PF and PBS forcing trajectories.

## Recommended Workflow

Start a feature branch from its intended target and open a draft PR for fast
feedback. Mark it ready when you want the full suite. Merge into `main` or
`gmd-revision` after the required checks pass on the up-to-date revision. After
merging into `main`, confirm that the edge image publication passed.

## What Is Automated

Workflow file: `.github/workflows/ci.yml`

- Triggered on:
  - Pull requests to `main` and `gmd-revision`
  - Pushes to `main`
  - Manual dispatch (`workflow_dispatch`)
  - A weekly cold build on `main`, without edge publication
- Runtime draft PRs run lint, distribution validation, documentation checks,
  dependency review and the full unit suite on a GitHub-hosted runner using
  the PR wheel and cached container dependencies. The result is named
  `Draft CI gate`. Marking a PR ready starts `CI gate` on the current revision.
  Documentation-only changes retain the existing short path.
- GitHub-hosted gates:
  - fatal and stale-code Ruff checks
  - strict wheel and sdist validation with SHA-256 checksums
  - no-dependency installed-wheel smoke tests on Linux, macOS and Windows with Python 3.11 through 3.14
  - curated CLI, navigation/link, frozen tutorial-asset and Jekyll documentation checks
  - pull-request dependency review
  - Native `linux/amd64` and `linux/arm64` release-image bootstrap checks and
    an AMD64 critical-vulnerability scan. Main exports per-architecture
    dependency layers after image validation. The weekly cold build refreshes
    these layers. Draft builds and ready PRs import the layers when they match
    the build inputs and always install their own validated wheel.
- Job `Trusted Lenovo P8 integration`:
  - Runs on self-hosted runner labels: `self-hosted, linux, x64, oa-da, oa-da-trusted`
  - Downloads the wheel that passed the package and portable gates
  - Builds a release-layout image that installs that wheel non-editably
  - Runs unit tests with `pytest` via `scripts/ci/run_unit_tests.sh`
  - Installs the tested wheel outside the checkout via `scripts/ci/run_wheel_smoke.sh`; verifies that only `openamundsen-da` is installed and exercises nested help and JSON errors
  - Runs full single-domain example integration test via `scripts/ci/run_integration_tests.sh`
  - Checks out the restricted subdomain fixture at a pinned commit with a
    repository-specific read-only deploy key
  - Runs the trimmed data assimilation and plain-model subdomain integrations
    without publishing their inputs, results or logs as Actions artifacts
  - Removes the private checkout before the job ends
  - Uploads only the public Rofental integration artifacts on failure
- Job `Native pip Rofental integration on Lenovo P8`:
  - Runs on the dedicated `oa-da-native` P8 runner with Python 3.12 outside Docker
  - Creates a fresh virtual environment with a pinned pip resolver and installs the exact tested wheel against `constraints/native-ci-py312.txt`
  - Uses a fully pinned known-good native dependency set, including Matplotlib 3.10.9, and records the actual environment with `pip freeze`
  - Runs `pip check`, the installed-wheel API/CLI smoke test and the full derived Rofental integration through the public Python API (`prepare_project` and `run_project`) from outside the source checkout
  - Reuses `scripts/ci/run_integration_tests.sh` in native mode, calls the API through the multiprocessing-safe `scripts/ci/run_project_api.py` entry point and uses the same output validator as the Docker run
  - Uploads its own log and project outputs on failure
- Job `Publish immutable commit and edge images`:
  - Runs only on push to `main`
  - Depends on all trusted tests
  - Uses the scoped repository `GITHUB_TOKEN`
  - Stages a multi-architecture image with BuildKit provenance and SBOM, scans
    its digest and checks startup on both architectures
  - Attests the staged digest and promotes it to `sha-<full-commit>` and `edge`
  - Never updates `latest`; only a stable release does that

Workflow file `.github/workflows/deploy-docs.yml` validates and builds the
documentation before deploying it to GitHub Pages. The separate
`.github/workflows/deploy-cloudflare.yml` workflow has no push trigger. It can
only update the protected Cloudflare Pages fallback through an intentional
manual dispatch.

Workflow file `.github/workflows/release.yml` runs for exact stable and RC tags.
It repeats the portable matrix plus both Docker and native pip Lenovo P8
rehearsals before OIDC Trusted Publishing to TestPyPI or approval-gated PyPI,
then publishes the multi-architecture release image and GitHub prerelease/release.

## What You Must Do Manually

- Follow feature-branch workflow (do not develop directly on `main`).
- Monitor Actions results after push/merge.
- Keep the self-hosted runner online and healthy.
- Refresh `constraints/native-ci-py312.txt` only after an intentional manual
  `latest` dependency canary and the full native Rofental validator pass.
- Keep the `testpypi` and approval-gated `pypi` GitHub environments and their
  corresponding Trusted Publisher registrations valid.
- After a verified release or documentation cutover, manually dispatch the
  Cloudflare workflow from the same release tag or reviewed commit. Never use
  it as an automatic parallel deployment.
- Tune integration validation rules if expected output/warnings change.

## Current Test Stack

### Rough CI test steps (execution order)

1. Lint, package, documentation and architecture jobs start on GitHub-hosted runners.
2. The built wheel is reused by the 12-job portable matrix.
3. The Docker and native pip Lenovo P8 jobs become eligible after those gates are green and queue on the available runner.
4. The native job installs the wheel and pinned known-good dependencies into a fresh Python 3.12 environment, checks the API/CLI and processes Rofental outside Docker through `prepare_project` and `run_project`.
5. The Docker job builds a release-layout image from the same tested wheel and runs unit, Rofental and sub-domain tests.
6. Each Rofental integration clones `examples/rofental` into its own temporary workspace.
7. SCF and wet-snow per-step observation CSVs are prepared.
8. The Docker example is executed through the CLI; the native example calls the public Python API directly.
9. Integration validators check logs, outputs, plots, scientific benchmark outputs, weights and subdomain manifests.
10. If integration fails, log and example outputs are uploaded as job-specific CI artifacts.
11. On push to `main`, the multi-architecture `edge` and immutable commit images publish after both P8 gates.

### Unit tests

Location: `tests/unit/`

Current coverage areas include:
- config merging behavior
- data assimilation events parsing/handling
- land-cover path and resolution behavior
- setup skeleton behavior
- statistics helper functions
- assimilation requirement validation prechecks
- station participation in benchmark cases, tables and plots, including deliberate holdouts, transferred updates and incomplete legacy diagnostics
- terrain-unit station selection, exact-time NetCDF and GeoTIFF forecasts, likelihood tapering and ESS-based selection from carried particle weights

Runner command wrapper: `scripts/ci/run_unit_tests.sh`

Framework/tooling config:
- unit test dependencies and lint tool extras: `pyproject.toml` (`[project.optional-dependencies].test`)

### Documentation contract

`tests/unit/test_docs_contract.py` and `scripts/ci/validate_docs.py` keep the
published documentation aligned with the installed interface. The gate rejects
incomplete curated CLI guidance, invalid navigation parents, broken Jekyll links,
missing local assets, removed review/history pages, legacy installed commands
and any changed, unreferenced or extra PNG in the 13-image frozen Rofental
tutorial selection. CI then builds the production Jekyll site and confirms that
repository-only guidance and the superseded unreferenced science schematic are
not published.

### What is tested (rough checklist)

- Lint gate:
  - fatal syntax/logic lint classes (`E9`, `F63`, `F7`, `F82`)
  - stale-code checks for unused imports (`F401`), unused local variables (`F841`) and commented-out Python (`ERA001`)
- Unit logic:
  - config merge behavior
  - assimilation event parsing
  - land-cover path handling
  - setup skeleton basics
  - statistics helpers
  - assimilation requirement validation prechecks
- station participation in benchmark cases, tables and plots, including deliberate holdouts, transferred updates and incomplete legacy diagnostics
- Integration project behavior:
  - full `examples/rofental` orchestration on a temp clone
  - station HS, SCF, and wet-snow assimilation events from the shipped example
  - ensemble propagation, assimilation, resampling/rejuvenation path
  - plot generation path
- Integration output contracts:
  - required per-step SCF and wet-snow obs CSVs
  - required station HS diagnostics and weights
  - required SCF and wet-snow weights CSVs
  - required benchmark manifest, long-form tables, wide summary tables, summary, and core timeline plots
  - required model result artifacts (`point_*.csv`, `*.nc`)
  - required ROI mean SWE / snow-depth member CSVs
  - required plot outputs (forcing, results, assimilation, setup ESS timeline, setup weights overview including numbered continuation pages when the overview spans multiple A4-length pages)
  - weight CSV numeric sanity (valid range and sum to 1.0)
- Integration log contracts:
  - fail on fatal log patterns
  - fail on severe warnings
  - allow explicitly whitelisted benign warnings

### Integration regression test (full example setup)

Runner script: `scripts/ci/run_integration_tests.sh`

What it does:
- clones `examples/rofental` into a temp directory
- uses the shipped `project_2022_2023` configuration directly
- defaults to the Docker runtime, while `OA_DA_TEST_RUNTIME=native` executes the installed Python and CLI outside the checkout
- generates setup skeleton
- distributes SCF and wet-snow observations
- runs full project pipeline
- validates logs and outputs with `scripts/ci/validate_trimmed_project.py`

Validation focuses on:
- no fatal log patterns (`ERROR`, `CRITICAL`, `Traceback`, `Exception`)
- no severe warnings (with explicit allow-list for known benign optional-observation warnings)
- expected outputs exist and are non-empty:
  - per-step SCF obs files
  - per-step wet-snow obs files
  - station HS diagnostics and weights
  - SCF weights CSVs
  - wet-snow weights CSVs
  - member SCF point time series
  - forcing plots, setup result plots, setup ESS timeline, setup weights overview, numbered setup weights continuation pages when present, and assimilation plots
  - benchmark outputs under `results/benchmark/` and the headline skill figure `results/plots/assim/scores/performance_scores.png`
- project maps under `results/maps/` when `maps.yml` is present
  - update summaries with paired raw CRPS, pair count and CRPSS relative to prior
  - shipped semi-independent benchmark view for `station_swe`
  - persistent point outputs (`point_*.csv`)
  - compact data assimilation grid output (`results/grids/da_output_grids.nc`) with expected compressed integer storage encodings for DA-owned snow grids
  - generated meteo CSV precision and retained member grid storage dtypes
- minimal weight sanity (weights exist, numeric, sum to `1.0`)

The native wrapper `scripts/ci/run_native_integration_tests.sh` creates an
isolated virtual environment, installs the built wheel with the committed Python
3.12 constraints, validates the installed package origin and then invokes this
same integration recipe in native mode. Set
`OA_DA_NATIVE_DEPENDENCY_MODE=latest` only for an intentional dependency canary;
normal PR and release jobs always use `locked`.

### Integration regression test (trimmed sub-domain)

Runner script: `scripts/ci/run_integration_tests_subdomain.sh`

What it does:
- copies the external setup named by `OA_DA_SUBDOMAIN_TEST_SETUP_SOURCE` into a
  temporary directory
- writes a trimmed project config (`project_ci_2022_2023`) under the sub-domain setup
- removes the legacy runtime event-filter block and explicitly finalizes the
  pinned fixture's AT-07-22 leaf schedule before execution
- runs the explicit data-assimilation subdomain stages
  (`openamundsen-da subdomains prepare`, `run` and `merge`) with:
  - setup: `/data/subdomains` (the copied sub-domain setup root)
  - project: `/data/subdomains/projects/project_ci_2022_2023`
  - regions: `/data/subdomains/env/subdomains.gpkg` (8 avalanche-report subdomains)
  - station buffer: `10 km`
- validates logs and outputs with `scripts/ci/validate_trimmed_subdomain.py`

Validation focuses on:
- no fatal log patterns (`ERROR`, `CRITICAL`, `Traceback`, `Exception`)
- manifest exists and all sub-domains report `status=success`
- each sub-domain keeps non-empty point outputs (`point_*.csv`) in member results
- compact data assimilation grid output exists (`projects/<project>/results/grids/da_output_grids.nc`)
- project-level sub-domain reports exist (`projects/<project>/results/subdomain_*.csv`)

Failure artifacts:
- the trusted public workflow does not upload the private fixture, derived
  results or logs as Actions artifacts
- the private checkout and temporary run tree are removed before the job ends

### Integration regression test (trimmed model sub-domain)

Runner script: `scripts/ci/run_integration_tests_model_subdomain.sh`

What it does:
- copies the external setup named by `OA_DA_SUBDOMAIN_TEST_SETUP_SOURCE` into a
  temporary directory
- shortens setup-level `start_date`/`end_date` in the temp copy
- runs the explicit plain openAMUNDSEN model subdomain stages
  (`openamundsen-da subdomains model prepare`, `run` and `merge`) with:
  - setup: `/data/subdomains` (the copied sub-domain setup root)
  - regions: `/data/subdomains/env/subdomains.gpkg` (8 avalanche-report subdomains)
  - station buffer: `10 km`
- validates logs and outputs with `scripts/ci/validate_trimmed_model_subdomain.py`

Validation focuses on:
- no fatal log patterns (`ERROR`, `CRITICAL`, `Traceback`, `Exception`)
- manifest exists and all sub-domains report `status=success`
- each sub-domain has a successful `run_manifest.json`
- each sub-domain writes at least one model grid output under `subdomains/model/<id>/results/grids/`
- merged model grid output exists under `subdomains/model/results/grids/`
- generated model sub-domain folders do not contain DA `projects/` directories

Failure artifacts:
- the trusted public workflow does not upload the private fixture, derived
  results or logs as Actions artifacts
- the private checkout and temporary run tree are removed before the job ends

### Lint gate

Runner script: `scripts/ci/run_lint.sh`

What it checks:
- ruff fatal classes (`E9`, `F63`, `F7`, `F82`)
- stale-code classes enforced for releases (`F401`, `F841`, `ERA001`)

## Self-Hosted Runner Setup (Ubuntu Test Machine)

Current intended environment:
- Ubuntu Linux
- Docker installed and daemon running
- Two runner services with independent installation and work directories
- The Docker runner has labels `oa-da` and `oa-da-trusted` and access to Docker
- The native runner has label `oa-da-native`
- Keep one trusted Docker runner for CI and release so the two jobs cannot
  run heavy subdomain tests simultaneously

Required network direction:
- Outbound HTTPS from test machine to GitHub/GHCR endpoints
- No inbound exposure from internet is required for standard runner operation

## GitHub Repository Settings

Required:
- Actions enabled
- GitHub environments `testpypi` and `pypi`
- A required reviewer on the stable `pypi` environment
- Matching TestPyPI and PyPI Trusted Publisher registrations for
  `.github/workflows/release.yml`

Require `CI gate` and `Dependency review` on `main` and `gmd-revision`, with
strict up-to-date checks. The required `CI gate` name belongs to merge-ready
PRs. Runtime fork PRs must first move to a reviewed, trusted branch before
the private integration jobs can pass.

## Where Test Setup Is Configured

Main locations:
- CI workflow/jobs and sequencing: `.github/workflows/ci.yml`
- unit test runner command: `scripts/ci/run_unit_tests.sh`
- integration run recipes:
  - single-domain full example: `scripts/ci/run_integration_tests.sh`
  - native installed-wheel single-domain full example: `scripts/ci/run_native_integration_tests.sh`
  - sub-domain trimmed: `scripts/ci/run_integration_tests_subdomain.sh`
  - model sub-domain trimmed: `scripts/ci/run_integration_tests_model_subdomain.sh`
- integration validation logic:
  - single-domain: `scripts/ci/validate_trimmed_project.py`
  - sub-domain: `scripts/ci/validate_trimmed_subdomain.py`
  - model sub-domain: `scripts/ci/validate_trimmed_model_subdomain.py`
- lint command: `scripts/ci/run_lint.sh`
- test/lint optional dependencies: `pyproject.toml`

Single-domain example configuration details:
- source project copied for CI: `examples/rofental`
- source sub-domain setup supplied by
  `OA_DA_SUBDOMAIN_TEST_SETUP_SOURCE`; the trusted P8 jobs check out the
  restricted maintainer fixture at the commit pinned in the workflow
- the full shipped example project is exercised in:
  - `scripts/ci/run_integration_tests.sh` (single-domain)
- trimmed dates, assimilation events, and ensemble sizes are still hard-coded in:
  - `scripts/ci/run_integration_tests_subdomain.sh` (sub-domain)
- max workers for CI integration runs are set in `.github/workflows/ci.yml` via:
  - `OA_DA_TEST_MAX_WORKERS` (Docker and native single-domain, current value: `8`)
  - `OA_DA_SUBDOMAIN_TEST_MAX_WORKERS` / `OA_DA_SUBDOMAIN_TEST_INNER_WORKERS` (sub-domain, current values: `8` / `4`)
  - `OA_DA_MODEL_SUBDOMAIN_TEST_MAX_WORKERS` (model sub-domain, current value: `8`)
- feature branches are validated through pull requests to avoid duplicate branch-push and PR runs on the self-hosted runner.
- workflow concurrency is grouped by branch name, so new PR updates cancel stale in-progress checks for older commits.

If you want to change the CI test setup:
- edit the shipped Rofental project or the relevant public runner directly:
  - `examples/rofental/projects/project_2022_2023/project_2022_2023.yml`
  - `scripts/ci/run_integration_tests.sh`
  - `scripts/ci/run_integration_tests_subdomain.sh`

The two subdomain runners fail fast unless
`OA_DA_SUBDOMAIN_TEST_SETUP_SOURCE` points to a complete external fixture. The
public repository intentionally contains no North Tyrol example data.

## Failure Modes and Fast Checks

If CI fails, check in this order:

1. Runner availability
- runner shown as online/idle in GitHub settings
- systemd service active on test machine

2. Docker availability
- Docker daemon running
- runner user has Docker permissions

3. Test-stage failure class
- unit test assertion failure
- integration validation failure (log/output checks)
- environment/runtime issue (paths, resources, permissions)

4. Publish-stage failures
- repository `GITHUB_TOKEN` lacks package or attestation permission
- GHCR login or push denied
- Trusted Publisher workflow/environment fields do not match
- stable `pypi` environment is waiting for reviewer approval

## Local Reproduction (optional)

From repository root:
- build and validate the distributions: `bash scripts/ci/build_distribution.sh`
- run unit test wrapper: `bash scripts/ci/run_unit_tests.sh`
- run single-domain integration wrapper: `bash scripts/ci/run_integration_tests.sh`
- run the built wheel and full single-domain integration outside Docker: `bash scripts/ci/run_native_integration_tests.sh`
- manually probe the newest compatible stable dependencies: `OA_DA_NATIVE_DEPENDENCY_MODE=latest bash scripts/ci/run_native_integration_tests.sh`
- run a subdomain integration wrapper with an authorized external fixture:
  `OA_DA_SUBDOMAIN_TEST_SETUP_SOURCE=/absolute/path/to/subdomains bash scripts/ci/run_integration_tests_subdomain.sh`

Use same scripts as CI to avoid drift between local and server behavior.

## Rofental ES30 Scientific Fingerprint

The release-only comparison harness records scientific content without depending
on PNG chunks or NetCDF history metadata. Its selection contract is
`tests/baselines/rofental_es30_science_spec.json`.

Capture a completed canonical run:

```bash
python scripts/release/science_fingerprint.py capture \
  /path/to/rofental \
  tests/baselines/rofental_es30_science_spec.json \
  /path/to/rofental_es30_fingerprint.json \
  --metadata git_commit=<full-commit> \
  --metadata image_digest=<sha256-digest>
```

Compare a candidate capture to the committed baseline:

```bash
python scripts/release/science_fingerprint.py compare \
  tests/baselines/rofental_es30_science_fingerprint.json \
  /path/to/candidate_fingerprint.json
```

The capture compares semantic YAML content; CSV columns, row order and values;
decoded NetCDF dimensions, coordinates and arrays; and decoded RGBA image
pixels. Generated member configuration files are excluded because their
absolute runtime paths are provenance rather than scientific output.
Performance monitor outputs are deliberately excluded because they describe the
host run, not the scientific result. A changed fingerprint blocks release until
the difference is explained and explicitly approved.

### Exact manuscript setup

The published figures, ESS values and benchmark scores refer to the Rofental
inputs shipped in v0.9.4, including the controlled 40% precipitation reduction.
Use that release to reproduce them. The four-winter example uses the original
precipitation and requires its own results. From a clone with the release tag:

```bash
git worktree add --detach ../openamundsen-da-v0.9.4 v0.9.4
cd ../openamundsen-da-v0.9.4
python scripts/release/materialize_manuscript_setup.py \
  /path/to/rofental_manuscript_es30
```

The command copies the shipped setup without applying scientific-input
overlays. Run the exact setup through the integration path with:

```bash
OA_DA_TEST_SETUP_SOURCE=/path/to/rofental_manuscript_es30 \
OA_DA_TEST_MAX_WORKERS=24 \
bash scripts/ci/run_integration_tests.sh
```

First validate the completed simulation before regenerating publication
outputs:

```bash
python scripts/release/validate_manuscript_reference.py \
  /path/to/completed/rofental_manuscript_es30 \
  --stage simulation
```

Regenerate the benchmark tables, plots, maps, report and title-free manuscript
profile without changing observations, forcing, weights or model outputs:

```bash
python scripts/release/refresh_manuscript_outputs.py \
  /path/to/completed/rofental_manuscript_es30 \
  --manuscript-root /path/to/openAMUNDSEN-DA \
  --max-workers 24 \
  --apply
```

The refresh command refuses to regenerate outputs until the simulation-stage
contract passes. It then replaces `results/paper/` with the declared manuscript
profile, containing exactly the title-free setup weights overview and DA maps 7
and 8. Publication-stage validation checks the case-study configuration, all
eight event ESS and resampling decisions, benchmark values, generated figures,
exact manuscript asset hashes and the corresponding literals in `template.tex`.
The canonical science fingerprint is stored in
`tests/baselines/rofental_es30_manuscript_science_fingerprint.json`. The
publication figure contract is stored in
`tests/baselines/rofental_es30_manuscript_assets.json`. It keeps the manuscript
files byte-exact while allowing explicitly reviewed cross-platform render
variants.

Tutorial images are governed separately by
`tests/baselines/rofental_es30_tutorial_assets.json`. Documentation validation
and tutorial staging use this dedicated contract, so accepting a runtime-specific
tutorial image cannot alter the manuscript figure records.

Preview manuscript asset staging before changing the separate manuscript
repository:

```bash
python scripts/release/stage_publication_assets.py \
  /path/to/completed/rofental_manuscript_es30 \
  --target manuscript \
  --destination /path/to/openAMUNDSEN-DA/assets
```

Preview the corresponding tutorial image selection with:

```bash
python scripts/release/stage_publication_assets.py \
  /path/to/completed/rofental_manuscript_es30 \
  --target tutorial \
  --destination docs/assets/images/tutorial/rofental_2022_2023_es30
```

The staging command validates source hashes and decoded RGBA pixels, lists
every selected copy and leaves all unlisted destination files untouched.
`PRESERVE` means that a source is an explicitly recorded cross-platform render
variant, or a machine-specific performance plot, while the canonical
destination remains byte-exact. Such a source is never copied over the
canonical asset. The command does not edit LaTeX. Use `--apply` only after
reviewing the preview and, for manuscript assets, receiving explicit approval
for the proposed replacements.

The manuscript profile keeps all configured diagnostics in the normal project
maps while selecting only the three primary WSLA rows for the DA7 manuscript
map. The DA8 manuscript map remains unfiltered. The validator requires the
station altitudes distributed by the upstream Rofental example, including
2659 m for Proviantdepot.

## Observation Planner

Run `pytest -q tests/unit -k planner` for the Observation Planner contracts. The Rofental replay regenerates schedules and grouped reporting details from the four shipped CSV inventories using the corresponding project bounds. It checks the reviewed assignments, withheld observations and timeline counts. Planner tests also cover inventory-only drafts and the final propagation step required by the particle filter.

## Terrain PF diagnostics

Terrain PF diagnostic tests cover paired weighted SWE and snow-depth spread, actual
resampling ancestry, accepted-unit summaries and exact-time GeoTIFF/NetCDF state
means. Run `pytest -q tests/unit/test_*diversity*.py tests/unit/test_terrain_state_means.py`.
