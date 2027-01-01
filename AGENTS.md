# Agent guide

kalmankit is a small NumPy library for multidimensional Kalman filtering.
It provides a standard Kalman filter for linear systems and an extended
Kalman filter (EKF) for nonlinear systems. Both provide Rauch–Tung–Striebel
(RTS) smoothing, which refines estimates using later observations.
The EKF uses functions and Jacobians supplied by the caller. A Jacobian is
the matrix of a function's first derivatives.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/kalmankit/standard.py` | `KalmanFilter`: predict, update, filter, and RTS smoother |
| `src/kalmankit/extended.py` | `ExtendedKalmanFilter` and extended RTS smoother |
| `src/kalmankit/utils.py` | Helpers for optional control arrays |
| `tests/` | Formula checks, filter and smoother checks, reference comparisons |
| `examples/` | Moving average, market beta, pendulum, and smoothing examples |
| `docs/source/` | Sphinx documentation and API pages; Furo theme |
| `pyproject.toml` | Package metadata, dependencies, extras, and tool settings |
| `tox.ini`, `.flake8` | Test environments, lint, manifest, and build checks |
| `.github/workflows/` | Continuous integration and release workflows |
| `CHANGELOG.md` | Release history |
| `versioneer.py`, `src/kalmankit/_version.py` | Versioneer support; avoid manual edits |

## Scope and language

- Change implementation code only when the user asks. Preserve unrelated edits.
- Create Markdown files only when requested. Put reports in chat.
- Update the changelog for meaningful code, API, dependency, or test changes.
- Write the project name as `kalmankit` in prose and labels. Keep public Python
  identifiers unchanged.
- Keep the library focused. Parameter learning, unscented filters, and
  covariance factorization variants are outside the current API. Add features
  and dependencies only when the task calls for them.
- Write short sentences with familiar words. Explain necessary technical terms.
  Teach with small examples. Keep internal details out of the README; explain
  them beside the code or in relevant API documentation.
- Explain ideas step by step, starting with what the reader already knows.
  Introduce one new idea at a time. Explain an example's result before adding
  the next step. Use a patient science-teaching voice, like Carl Sagan.
- Prefer concrete subjects and plain verbs. Avoid compressed technical
  phrasing and slogans. Vary sentence and paragraph length to suit the thought.
- Break tutorials into short runnable steps with expected results. Keep full
  runnable examples alongside them. Read the prose aloud before finishing.

## Environment and dependencies

- Create and populate the local environment with `uv sync --all-extras --locked`,
  then activate it with `source .venv/bin/activate`. Install uv first if needed.
- Run all project commands through `uv run --no-sync <command>` so they always
  use this repository's `.venv`, even when the shell is not activated.
  Run `uv sync --all-extras --locked` after pulling dependency changes.
- Declare dependencies in `pyproject.toml` and update `uv.lock` with `uv lock`
  when changing them. Commit the lockfile. Never commit `.venv`.
- Keep the root `benchmarks/` directory local and ignored. Never force-add its
  runner or raw results. Publish benchmark plots, tables, and methodology in
  `docs/source/`; the root benchmark directory is absent from fresh clones.
- NumPy is the only runtime dependency. Import it directly where needed.
  There is no backend abstraction, automatic differentiation, or PyTorch API.
- Keep Matplotlib optional and confined to examples or plotting tools.
- Tests and benchmarks use upstream `pykalman`. The `benchmark` extra adds
  Matplotlib and threadpoolctl; keep these outside runtime dependencies.
- Keep code compatible with Python 3.8 and later, as declared in the metadata.

## Code and numerical conventions

- Keep the smallest clear implementation. Remove unused code, duplicate paths,
  needless state, and unnecessary layers within the requested scope.
- Use idiomatic Python and NumPy operations. Give functions one job. Split long
  functions when the pieces have clear roles. Keep inheritance shallow.
- Add types to signatures, stored state, and useful intermediate values.
  Use syntax compatible with the supported Python versions.
- Preserve public names and the `(states, covariances)` return convention.
  For `T` observations and `n` state variables, the arrays have shapes `(T, n)`
  and `(T, n, n)`.
- Batch filtering expects model arrays with a leading time axis. Callers must
  repeat constant matrices across time. Despite its name,
  `check_none_and_broadcast` only replaces `None` with a NaN-filled array
  shaped like its reference array; it does not broadcast arbitrary inputs.
- Preserve time indexing: filtering predicts before each observation,
  including the first. Standard filter arrays `A`, `B`, and `Q`, and control
  array `U`, at index `k` describe the transition into observation `k`.
  Smoothing from `k` to `k + 1` therefore uses index `k + 1`. The EKF uses the
  same control and noise indexing and evaluates the transition Jacobian at
  the filtered state when smoothing.
- Each batch filter call starts from `xk` and `Pk` and resets `kalman_gains`.
  Smoothing runs filtering first. Preserve these semantics unless a change
  is explicitly requested.
- Preserve EKF callback contracts: `f(x, u)`, `h(x)`, `jacobian_A(x, u)`, and
  `jacobian_H(x)`. Jacobians come from the caller.
- Use covariance prediction `A @ P @ A.T + Q`. Prefer linear solves to explicit
  matrix inverses. Explain numerical tradeoffs before changing singular-matrix
  behavior or adding a pseudoinverse fallback.
- Distinguish missing controls from missing observations. NaN-filled optional
  controls do not establish support for missing measurements.
- When changing input handling, check shapes and time lengths, including the
  risk of silent truncation in `zip`. Consider empty and single-observation
  inputs. Describe actual behavior rather than promising unsupported cases.
- Use NumPy-style docstrings. Describe parameters, returns, relevant errors,
  array shapes, and time conventions. Keep explanations short.
- Explain math with `.. math::` and `:math:` in raw docstrings. Define symbols.
  Put each explanation beside its owner rather than repeating it in wrappers.
- Start comments with lowercase text. Explain intent, not obvious expressions.

## Checks

- Before adding, editing, removing, or relaxing any test, report the exact
  tests, proposed changes, and reasons. Wait for explicit user approval.
  "Notify me" means approval is required; sending an update is not approval.
  General implementation or commit instructions do not grant test approval.
  Running existing tests does not require this approval.
- Use pytest for approved behavior and regression checks. Avoid tests that
  repeat code. Keep existing tests unchanged during internal refactors unless
  the public API changes, and obtain approval before making those changes.
- When a bug appears, find its cause and check for similar cases. Propose a
  useful regression test and obtain approval before adding it. Fix the code
  when implementation changes are authorized.
- Run affected tests with `uv run --no-sync python -m pytest -v <test-paths>`. Run the full
  suite with `uv run --no-sync python -m pytest -v tests` for shared numerical code changes.
- Reference comparisons must align initial conditions and transition indexing.
  Where relevant, check multidimensional states and observations, non-diagonal
  covariances, time-varying matrices, controls, and the EKF's linear limit.
- Format changed Python paths with `uv run --no-sync black -l 88 <paths>` and check imports
  with `uv run --no-sync isort --check-only <paths>`. Run `uv run --no-sync flake8 src tests examples`, matching
  the lint environment in `tox.ini`. Ruff and unref are not configured here.
- Rebuild HTML after documentation, theme, or documented API changes:
  `uv run --no-sync sphinx-build -W -b html docs/source docs/build/html`. Keep the Furo theme.
  Check affected examples and equation rendering. Never commit generated HTML.
- For packaging changes, run `uv run --no-sync check-manifest --no-build-isolation` with the
  exclusions in `tox.ini`, `uv run --no-sync python -I -m build --no-isolation`,
  and `uv run --no-sync python -m twine check dist/*`.
- Tox is optional for checking separate Python environments. Launch it through
  `uv run --no-sync tox`; its matrix covers Python 3.8 through 3.13.
- After numerical implementation or profiling changes, rerun the local
  benchmark runner when available: `uv run --no-sync python benchmarks/run.py`.
  Keep the runner and raw results ignored. Commit updated documentation plots,
  tables, and environment records. Update `docs/source/benchmarks.rst` when
  the workload or reference settings change; keep the README link current.
  If the local runner is absent, report that benchmarks could not be rerun.
- Compare equivalent inputs, float64 arrays, dimensions, and thread settings.
  Warm up, repeat measurements, and explain what is timed. The EKF comparison
  uses a linear model because pykalman has no EKF; do not describe it as a
  nonlinear EKF comparison. Verify means and covariances before timing.
- Report completed checks, failures, and checks that could not run. Do not
  install unrelated tools just to satisfy instructions copied from another
  project.

## Commits and pull requests

- Commit and push when asked. Do not merge without permission.
- Prefix titles with a tag: `ENH:`, `BUG:`, `DOC:`, `TST:`, `DISC:`, or `WIP:`.
- Use bullet points in PR messages, grouped under short sections when useful.
  Describe the full branch change, checks, and important limits.
- After pushing, give the commit ID, review link, PR title, and a ready-to-use
  message in chat. Do not create a Markdown file just for the PR message.
