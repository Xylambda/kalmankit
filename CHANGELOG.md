# CHANGELOG

<!--

Guiding Principles 

    Changelogs are for humans, not machines.
    There should be an entry for every single version.
    The same types of changes should be grouped.
    Versions and sections should be linkable.
    The latest version comes first.
    The release date of each version is displayed.
    Mention whether you follow Semantic Versioning.

Types of changes

    `Added` for new features.
    `Changed` for changes in existing functionality.
    `Deprecated` for soon-to-be removed features.
    `Removed` for now removed features.
    `Fixed` for any bug fixes.
    `Security` in case of vulnerabilities.

All notable changes to this project will be documented in this file.

-->

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added scaled sigma points, the unscented transform, and additive unscented
  Kalman filtering and RTS smoothing in `kalmankit.unscented`.
- Added strict pykalman comparisons for nonlinear filtering and smoothing,
  independent moment and linear-limit checks, and invalid-input regressions.
- Added an unscented pendulum example and API guide.

- Added reproducible filtering benchmarks across state dimensions and sequence
  lengths, with raw timings, vector plots, and a documentation page.
- Added a benchmark extra for Matplotlib, pykalman, and thread control.

### Changed

- Split the benchmark results into separate standard, extended, and unscented
  figures, each paired with its pykalman reference. Refreshed all timings.
- Applied the requested Dependabot version floors for virtualenv, cryptography,
  and urllib3 wherever their Python requirements allow them. Kept newer locked
  releases and compatible fallbacks for older supported Python versions.

- Standardized source formatting on Black at 79 columns. Added Ruff and unref
  to development dependencies and checks, with settings in `pyproject.toml`.
- Replaced the quickstart with runnable, seeded tutorials for standard,
  extended, and unscented filtering, including expected results.

- Shared the RTS backward correction across all three smoothers and simplified
  their initialization and prediction paths without changing default returns.
- Added a keyword-only `return_cross_covariance` option to unscented prediction
  so smoothing can call `predict` directly while filtering keeps two outputs.
- Documented the unscented prediction and update equations and private
  validation helpers. Added conceptual spacing and simplicity rules to the
  agent guide.

- Reject incompatible batch time lengths and invalid observation shapes before
  standard and extended filtering can silently truncate a sequence. Empty
  smoothing now raises a clear error.

- Standardized development, documentation, and CI commands on uv environments
  and committed a dependency lockfile.
- Replaced the pykalman-bardo test reference with upstream pykalman.
- Updated the agent guide for kalmankit's filters, smoothing, and tooling.
- Consolidated the API documentation navigation and fixed citation references
  so the HTML documentation builds with warnings treated as errors.
- Kept the benchmark runner and raw samples local and ignored. Published
  plots, tables, and methodology remain in the documentation.

## [2.0.1]

### Changed

- Changed internal list of Kalman objects so it resets when calling `filter`.

## [2.0.0]

### Added

- Added multidimensional regression tests against `pykalman-bardo`.
- Added optional dependency groups for `test`, `docs`, `examples`, and `dev`.

### Changed

- Moved package metadata and tool configuration into `pyproject.toml`.
- Modernized GitHub Actions for tests, distribution builds, documentation, and PyPI publishing.
- Updated `tox` for currently supported Python versions and separated test, lint, manifest, and build checks.
- Updated examples so their data/model shapes and plotted covariance values match the Kalman formulation.

### Removed

- Removed legacy `requirements*.txt` files in favor of `pyproject.toml` dependencies and extras.
- Removed legacy `setup.cfg`; `setup.py` is now only a Versioneer compatibility shim.

### Fixed

- Fixed standard and extended Kalman covariance prediction to use `A @ P @ A.T + Q`.
- Fixed RTS smoother transition indexing, smoothing gain, covariance update, and control-offset handling.

## [1.7.10]

### Changed

- Changed docs.
- Changed requirement files to remove specific versions.
- Updated CICD files.

## [1.7.9]

### Fixed

- Fixed Github pages deployment.

## [1.7.8]

### Added

- Add new `pendulum.py` example.

### Changed

- Change doc source files to reflect latests changes in the library.


### Fixed

- Fix gh-pages deployment.
