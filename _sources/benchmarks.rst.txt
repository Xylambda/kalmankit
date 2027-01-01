Filtering benchmarks
====================

A Kalman filter combines a model prediction with each new measurement.
This page measures the time needed to process a complete sequence. We vary
the number of state variables, :math:`n`, and the number of observations,
:math:`T`, while keeping the model construction and numerical settings fixed.

We compare kalmankit's standard, extended, and unscented filters with
upstream `pykalman <https://github.com/pykalman/pykalman>`_'s standard and
additive unscented filters. pykalman has no extended Kalman filter. To give
all five implementations the same equations, we use a linear model. The EKF
receives linear functions and their exact Jacobians. Both UKFs use matching
sigma-point defaults and additive noise. All five should recover the standard
filter's result. These timings measure that linear limit; nonlinear model
functions and Jacobians can have very different costs.

Results
-------

Each filter has its own figure. Lines show median runtime; shaded bands span
the 25th to 75th percentiles of nine timed passes. Both axes use logarithmic
scales. Lower is faster. The figures use serif text and mathematical labels,
with vector output and no external LaTeX installation.

Standard Kalman filter
~~~~~~~~~~~~~~~~~~~~~~

Both libraries apply the standard Kalman equations to the shared linear model.

.. figure:: _static/benchmarks/standard-speed.svg
   :alt: Standard Kalman filter runtime versus pykalman across state sizes and sequence lengths
   :width: 100%

   Standard filtering: kalmankit versus pykalman.

Extended Kalman filter
~~~~~~~~~~~~~~~~~~~~~~

kalmankit's extended filter receives the same linear model as functions and
exact Jacobians. Its reference is pykalman's standard filter, which solves
this particular model exactly. This comparison measures the EKF's linear
limit, rather than performance on a nonlinear model.

.. figure:: _static/benchmarks/extended-speed.svg
   :alt: Extended Kalman filter runtime versus pykalman's standard filter on the same linear model
   :width: 100%

   Extended filtering: kalmankit EKF versus the pykalman KF linear reference.

Unscented Kalman filter
~~~~~~~~~~~~~~~~~~~~~~~

Both libraries use additive unscented filters with matching sigma-point
settings and the same model functions.

.. figure:: _static/benchmarks/unscented-speed.svg
   :alt: Unscented Kalman filter runtime versus pykalman across state sizes and sequence lengths
   :width: 100%

   Unscented filtering: kalmankit versus pykalman's additive UKF.

Median times
~~~~~~~~~~~~

.. include:: _generated/benchmark-table.rst

Treat these results as measurements of this workload on one machine.
Runtime depends on the processor, linear algebra libraries, and model size.
Both state and observation dimensions grow together in the left panel.
The right panel holds both dimensions at four.

The implementations also solve the update differently: kalmankit uses a
linear solve, while pykalman uses a pseudoinverse. Our innovation covariances
are positive definite. Output agreement here does not establish equivalent
behavior for singular systems. The extended filter can be slightly faster
than the standard filter on this workload because their control-handling
paths differ, even though the EKF evaluates callbacks.

The kalmankit UKF also validates covariance matrices and callback outputs
through the public step methods. That validation is included in its batch
timings. Its current implementation prioritizes clear failure on invalid
inputs; the plot does not isolate the cost of the unscented equations alone.

The shared model
----------------

Every filter estimates the same system:

.. math::

   x_k &= A x_{k-1} + q_k, & q_k &\sim \mathcal{N}(0,Q), \\
   z_k &= H x_k + r_k, & r_k &\sim \mathcal{N}(0,R).

The state :math:`x_k` and observation :math:`z_k` each contain :math:`n`
values. All calculations use CPU float64 arrays. There are no control inputs,
missing observations, parameter fitting, or smoothing passes in these timings.

For each size, a random generator starts with seed 2027. Independent standard
normal matrices :math:`G`, :math:`D`, and :math:`C` define

.. math::

   A &= 0.95 G / \lVert G \rVert_2, \\
   H &= I + 0.1 D / \sqrt{n}, \\
   Q &= 0.01 (I + CC^\mathsf{T}/n), \\
   R &= 0.1 I.

Here :math:`I` is the identity matrix and :math:`\lVert G \rVert_2` is the
largest singular value of :math:`G`. This scaling keeps the transition stable.
The dense matrices exercise interactions between state variables, and the
noise covariances are positive definite. The initial mean is a standard
normal vector and the initial covariance is :math:`I`. One simulated sequence
is shared by all five filters at each size.

The EKF uses :math:`f(x,u)=Ax` and :math:`h(x)=Hx`, with Jacobians :math:`A`
and :math:`H`. Matrices are constant over time but supplied with the time axes
expected by each batch API.

Both UKFs use ``alpha=1``, ``beta=0``, and ``kappa=3-n``. They regenerate
observation sigma points after adding process noise. The UKF evaluates the
transition and observation functions at :math:`2n+1` points each step; the
standard and extended filters use the matrices directly or through Jacobians.

Aligning the first observation
------------------------------

kalmankit predicts before processing observation zero. pykalman corrects its
initial prior before making a transition. We therefore give pykalman the
already predicted mean :math:`Ax_0` and covariance
:math:`AP_0A^\mathsf{T}+Q`. Its remaining transitions use the same :math:`A`
and :math:`Q` as kalmankit. This aligns the distributions at every observation.

Before timing each case, the script compares every estimated mean and
covariance with pykalman using relative tolerance :math:`10^{-8}` and absolute
tolerance :math:`10^{-10}`. A mismatch stops the run. The raw results also
record the largest absolute difference for each implementation.

What is timed
-------------

Each sample times one call to the public batch ``filter`` method with
``perf_counter_ns``. This includes allocations, prediction and correction,
and each library's per-call bookkeeping. Model construction, data generation,
imports, correctness checks, plotting, and output release are outside timing.
Each call starts from the same initial conditions.

Each implementation receives two untimed warmup passes after the agreement
check. Nine timed passes follow, with implementation order shuffled in each
round using a fixed seed. Python's cyclic garbage collector is disabled during
those rounds and restored afterward. Ordinary reference counting still runs.

Before importing numerical libraries, the script requests one thread through
``VECLIB_MAXIMUM_THREADS``, ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``,
``MKL_NUM_THREADS``, and ``BLIS_NUM_THREADS``. It also applies threadpoolctl's
one-thread limit to supported loaded libraries. On macOS, Accelerate does not
appear in threadpoolctl's inventory; its environment setting is recorded,
but its actual thread count is not independently measured. Both libraries
run in the same process under the same settings.

Reference environment
---------------------

.. include:: _generated/benchmark-environment.rst

Download the vector figures for reports:
:download:`standard <_static/benchmarks/standard-speed.pdf>`,
:download:`extended <_static/benchmarks/extended-speed.pdf>`, and
:download:`unscented <_static/benchmarks/unscented-speed.pdf>`.

Local benchmark files
---------------------

The benchmark runner and raw timing samples live in the local, ignored
``benchmarks/`` directory. They are not distributed with the repository or
the documentation. Fresh clones contain the published figures, median times,
environment record, and methodology on this page, but cannot rerun the
measurements without the local runner.

The reference settings are state sizes 1, 2, 4, 8, 16, 32, and 64 at 256
observations; then 64, 256, 1024, and 4096 observations at state size four.

Build this page
---------------

Run these commands from the repository root:

.. code-block:: bash

   uv sync --all-extras --locked
   source .venv/bin/activate
   uv run --no-sync sphinx-build -W -b html docs/source docs/build/html
