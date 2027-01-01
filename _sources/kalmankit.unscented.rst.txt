Unscented filtering
===================

A nonlinear function can bend an uncertain state in a way that a single
local derivative does not describe. The unscented transform uses a small set
of representative states, called sigma points, to estimate the result's mean
and covariance. The unscented Kalman filter applies this transform during
prediction and measurement correction. It does not need Jacobians.

Transform a distribution
------------------------

Start with a scalar Gaussian variable with mean zero and variance one.
Its square has mean one and variance two. This example recovers both moments:

.. code-block:: python

   import numpy as np
   from kalmankit import MerweScaledSigmaPoints, unscented_transform

   rule = MerweScaledSigmaPoints(1, beta=2, kappa=0)
   points = rule.sigma_points(np.zeros(1), np.eye(1))
   mean, covariance = unscented_transform(
       points**2, rule.weights_mean, rule.weights_covariance
   )
   print(mean.tolist(), covariance.tolist())

Expected output:

.. code-block:: text

   [1.0] [[2.0]]

The point generator chooses locations and weights. The transform combines
points that have already passed through a function. These are separate jobs,
so the transform is a function and the point generator is a configuration
object. Keep the same generator throughout a filtering pass.

Filter and smooth a sequence
----------------------------

Use ``UnscentedKalmanFilter(xk, Pk, Q, R, f, h)``. The initial mean ``xk``
has shape ``(n,)`` and ``Pk`` has shape ``(n, n)``. The transition callback
``f(x, u)`` returns a vector of shape ``(n,)``. The observation callback
``h(x)`` returns a vector of shape ``(m,)``. When controls are omitted, ``u``
is ``None``. Scalar-valued callbacks must still return one-element vectors.

Supply ``Q`` and ``R`` with shapes ``(T, n, n)`` and ``(T, m, m)``. Repeat
constant matrices along the time axis. One-dimensional noise sequences can
also have shape ``(T,)``. Noise is additive: it is added after evaluating
the corresponding function. Non-additive noise is outside this API's scope.

``filter(Z, U=None)`` and ``smooth(Z, U=None)`` return state means of shape
``(T, n)`` and covariances of shape ``(T, n, n)``. Each batch call restarts
from the configured initial state and clears the previous gain history.
For a streaming sequence, pass each corrected mean and covariance to the
next ``predict`` call, then call ``update`` with the new observation.

The :download:`runnable pendulum example <../../examples/unscented_pendulum.py>`
simulates observations and plots both filtered and smoothed estimates:

.. code-block:: bash

   uv run --no-sync python examples/unscented_pendulum.py

Time indexing and reference comparisons
----------------------------------------

As in the other kalmankit filters, prediction happens before observation
zero. ``Q[k]`` and ``U[k]`` describe the transition into observation ``k``.
The backward smoother therefore uses index ``k + 1`` when refining state
``k`` with information from state ``k + 1``.

All three smoothers call their filter's ``predict`` method and then apply
the :func:`shared RTS correction <kalmankit.utils._smooth_update>`.
For the UKF, ``predict(..., return_cross_covariance=True)`` also returns
the covariance between the filtered state and its prediction. That extra
matrix determines how information at the next time step refines the current
state. The default ``predict`` return remains ``(mean, covariance)``.

The default point generator uses ``alpha=1``, ``beta=0``, and ``kappa=3-n``,
matching pykalman's additive UKF. Tests compare nonlinear filtering and
smoothing with ``pykalman.AdditiveUnscentedKalmanFilter`` using relative
tolerance ``1e-9`` and absolute tolerance ``1e-11``. Because pykalman corrects
its initial prior before making a transition, the comparison supplies an
independently predicted prior to pykalman. Controls are bound into its
time-varying transition functions.

The observation transform uses fresh sigma points from the predicted
covariance, including process noise. This matters even in a linear model:
ignoring that noise would give the wrong observation uncertainty and gain.
Independent checks require agreement with the standard Kalman filter for
linear systems with controls and time-varying, correlated noise.

Numerical scope
---------------

Covariances used to generate points must be positive definite. Noise
covariances may be positive semidefinite, including zero. The implementation
uses NumPy's lower Cholesky factor and takes its columns as point offsets.
It uses linear solves for gains and symmetrizes calculated covariances to
remove small rounding asymmetries. It does not add jitter or replace singular
solves with pseudoinverses.

Shapes, time lengths, finite values, covariance symmetry, and callback output
dimensions are checked. Empty filtering returns empty arrays; smoothing
requires at least one observation. Missing observations, wrapped angles,
and manifold-valued states are not supported. The pendulum example uses
ordinary, unwrapped angle coordinates.

API
---

.. automodule:: kalmankit.unscented
   :members:
   :undoc-members:
   :show-inheritance:
