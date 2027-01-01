<p align="center">
  <img src="img/logo.png" width="700">
</p>

![GitHub tag (latest by date)](https://img.shields.io/github/v/tag/Xylambda/kalmankit?label=VERSION&style=badge)
![GitHub code size in bytes](https://img.shields.io/github/languages/code-size/Xylambda/kalmankit?style=badge)
![GitHub issues](https://img.shields.io/github/issues/Xylambda/kalmankit?style=badge)
![workflow](https://github.com/Xylambda/kalmankit/actions/workflows/cicd.yaml/badge.svg)
[![doc](https://img.shields.io/badge/DOCS-documentation-blue.svg?style=badge)](https://xylambda.github.io/kalmankit/)

The Kalman filter is an optimal estimation algorithm: it estimates the true 
state of a signal given that this signal is noisy and/or incomplete. This 
package provides a multidimensional implementation of:
* **Standard Kalman Filter**: if the noises are drawn from a gaussian 
distribution and the underlying system is governed by linear equations, the 
filter will output the best possible estimate of the signal's true state.

* **Extended Kalman Filter**: can deal with nonlinear systems, but it does not
guarantee the optimal estimate. It works by linearizing the function locally
using the Jacobian matrix.

* **Unscented Kalman Filter**: handles nonlinear systems without Jacobians.
It follows representative states, called sigma points, through the model.
It supports additive Gaussian noise and provides unscented RTS smoothing.
See the [unscented guide](https://xylambda.github.io/kalmankit/kalmankit.unscented.html)
for the point generator, transform, and filter API.


## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
For a project that uses kalmankit:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python kalmankit
```

For development, clone the repository and install all optional dependencies:

```bash
git clone https://github.com/Xylambda/kalmankit.git
cd kalmankit
uv sync --all-extras --locked --python 3.12
source .venv/bin/activate
```

Development checks need Python 3.11 or newer because unref requires it.
The environment lives in `.venv`. Activate it in each new shell, or use the
`uv run --no-sync` commands below, which select it automatically. After pulling
dependency changes, run `uv sync --all-extras --locked` again. The lockfile
records the dependency versions used by the project.

## Tests and checks

Run these commands from the repository root:

```bash
uv run --no-sync python -m pytest -v tests
uv run --no-sync black -l 79 src
uv run --no-sync ruff check src tests examples
uv run --no-sync unref check
uv run --no-sync sphinx-build -W -b html docs/source docs/build/html
```

## Usage

The library provides seven runnable examples:

1. [Moving average](examples/moving_average.py)
2. [Market beta estimation](examples/market_beta.py)
3. [Pendulum estimation with EKF](examples/pendulum.py)
4. [Standard RTS smoothing for constant-velocity tracking](examples/constant_velocity_smoothing.py)
5. [Extended RTS smoothing for a nonlinear pendulum](examples/pendulum_smoothing.py)
6. [Unscented filtering and smoothing for a pendulum](examples/unscented_pendulum.py)
7. [Step-by-step quickstart for all three filters](examples/quickstart.py)

The development setup includes their plotting dependencies. For example:

```bash
uv run --no-sync python examples/constant_velocity_smoothing.py
```

## Benchmarks

The [benchmark guide](https://xylambda.github.io/kalmankit/benchmarks.html)
compares standard, extended, and unscented filtering with pykalman on the same linear
model. It shows runtime as state dimension and sequence length grow, with
plots, measured times, and the full method in
[the source page](docs/source/benchmarks.rst). The benchmark runner and raw
samples stay in the local, ignored `benchmarks/` directory.
Build the documentation with:

```bash
uv run --no-sync sphinx-build -W -b html docs/source docs/build/html
```

## References
* Matlab - [Understanding Kalman Filters](https://www.youtube.com/playlist?list=PLn8PRpmsu08pzi6EMiYnR-076Mh-q3tWr)

* Bilgin's Blog - [Kalman filter for dummies](http://bilgin.esme.org/BitsAndBytes/KalmanFilterforDummies)

* Greg Welch, Gary Bishop - [An Introduction to the Kalman Filter](https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf)

* Simo Särkkä - Bayesian filtering and Smoothing. Cambridge University Press.


## Cite
If you've used this library for your projects please cite it:

```latex
@misc{alejandro2021kalmankit,
  title={kalmankit - Multidimensional implementation of Kalman Filter algorithms},
  author={Alejandro Pérez-Sanjuán},
  year={2021},
  howpublished={\url{https://github.com/Xylambda/kalmankit}},
}
```
