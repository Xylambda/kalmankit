Quickstart
==========

Imagine watching a thermometer. Its readings move a little even when the room
stays at the same temperature. We would like to estimate the temperature,
rather than follow every small movement of the sensor.

A Kalman filter brings together two sources of information: a prediction
from a model and a new observation. Its covariance records how uncertain
that estimate is. A larger covariance means a wider range of plausible
states. In one dimension, covariance is simply variance, the square of a
standard deviation.

We will start with a linear model, then introduce a curved model and explore
two ways to follow it. Every section builds on the one before it. The complete
:download:`runnable example <../../examples/quickstart.py>` contains all steps
in order. After the :doc:`developer setup <install>`, run it with:

.. code-block:: bash

   uv run --no-sync python examples/quickstart.py

Standard Kalman filter: a steady temperature
--------------------------------------------

1. Describe what we can observe
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Our state has one number: the room temperature. We receive four noisy readings.
Each row represents one time step; each column represents one observed
quantity. We keep that second axis even though there is only one sensor.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # standard imports
   :end-before: # standard model

Expected output:

.. code-block:: text

   (4, 1)

There are four times and one observation at each time. This explicit shape
will also work when we later add more state variables or sensors.

2. Give the filter a model
~~~~~~~~~~~~~~~~~~~~~~~~~~

Between observations, we expect the temperature to stay close to its previous
value. The sensor measures that temperature directly. Our model is

.. math::

   x_k = x_{k-1} + q_k, \qquad z_k = x_k + r_k.

Here :math:`x_k` is temperature and :math:`z_k` is a sensor reading. The process
noise :math:`q_k` allows small changes in the room. Measurement noise
:math:`r_k` describes the sensor's uncertainty. Both have mean zero.

The transition matrix ``A`` and observation matrix ``H`` are therefore both
one. ``Q`` and ``R`` hold the noise variances. We assume a sensor standard
deviation of 0.3 degrees, so its variance is :math:`0.3^2=0.09`.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # standard model
   :end-before: # standard initial state

Each array has shape ``(T, 1, 1)``: a one-by-one matrix at each of the ``T``
times. Constant matrices must be repeated along this time axis. Distinct
entries would instead describe a model whose parameters change with time.

3. State what we believe before the first reading
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose our initial guess is 18 degrees, with a standard deviation of two
degrees. That uncertainty is deliberately much larger than the sensor's.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # standard initial state
   :end-before: # standard filtering

The mean has shape ``(1,)``. Its covariance has shape ``(1, 1)`` and contains
a variance of four, not a standard deviation of two.

4. Combine predictions and observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We have no external control input, so ``B`` is ``None``. The filter predicts
before every observation, including the first one, and then corrects that
prediction with the sensor reading.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # standard filtering
   :end-before: # standard smoothing

Expected output:

.. code-block:: text

   (4, 1) (4, 1, 1)
   [19.76, 20.09, 20.02, 20.08]

The first estimate moves close to 19.8 because the sensor is more precise than
our initial guess. Later estimates combine earlier information with each new
reading. This is a model-based estimate, rather than a fixed-width moving
average. The second returned array contains covariances, not absolute errors.

5. Let later readings refine earlier estimates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Filtering uses observations up to the current time. Smoothing also looks at
later observations when revisiting an earlier state.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # standard smoothing
   :end-before: # extended imports

Expected output:

.. code-block:: text

   20.04
   True

The first estimate changes from 19.76 to about 20.04 when later readings become
available. The last estimate stays the same: there are no later readings to
add. Each batch call starts from ``x0`` and ``P0``, so calling ``smooth`` after
``filter`` does not continue from the final filtered state.

Extended Kalman filter: following a curve
-----------------------------------------

1. Introduce a nonlinear model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now consider a concentration that falls as a substance reacts. Imagine that
the amount lost in a step is proportional to the square of the current
concentration. For this example, choose the discrete model

.. math::

   x_k = f(x_{k-1}) + q_k,
   \qquad f(x)=x-0.05x^2,
   \qquad z_k=h(x_k)+r_k,
   \qquad h(x)=x.

Doubling the concentration makes the modeled loss four times as large.
The relationship bends, so one constant transition matrix cannot describe it.
The extended Kalman filter, or EKF, follows this curve by using its local
slope near the current estimate.

.. code-block:: python

   from kalmankit import ExtendedKalmanFilter

   def f(x, u):
       return x - 0.05 * x**2

   def h(x):
       return x

The library calls the transition as ``f(x, u)`` and the observation as ``h(x)``.
Both return vectors. This example has no controls, so ``f`` ignores ``u``.

2. Describe the slopes with Jacobians
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Jacobian collects a function's first derivatives in a matrix. For one state
variable, that matrix has just one entry. Differentiate our two functions:

.. math::

   \frac{df}{dx}=1-0.1x,
   \qquad \frac{dh}{dx}=1.

The slope of ``f`` changes with concentration. The EKF evaluates it at the
current state estimate to predict how uncertainty spreads during the step.

.. code-block:: python

   def jacobian_A(x, u):
       return np.array([[1.0 - 0.1 * x[0]]])

   def jacobian_H(x):
       return np.eye(1)

The callback argument order matters: ``jacobian_A(x, u)`` takes the state and
control, while ``jacobian_H(x)`` takes only the state. Each returns a matrix,
not a scalar.

3. Make observations of the modeled process
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We can generate a small synthetic experiment whose hidden state is known.
Start at concentration one. At each step, apply ``f``, add process noise with
standard deviation 0.01, and make a sensor reading with standard deviation
0.05. A fixed random seed makes the example repeatable.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # extended observations
   :end-before: # extended model

Expected output:

.. code-block:: text

   (30, 1)

The first observation is taken after the first transition. That agrees with
kalmankit's prediction-before-observation convention. ``truth`` is available
only because this is a simulation; the filter receives ``Z`` alone.

4. Configure the EKF
~~~~~~~~~~~~~~~~~~~~

Our initial estimate is 0.8, with standard deviation 0.2. The model and sensor
noise arrays contain the squared standard deviations used above. Squaring
these values is essential: covariance describes variance.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # extended model
   :end-before: # extended filtering

The callbacks replace the standard filter's fixed ``A`` and ``H`` matrices.
The meaning of the initial state, noise arrays, and time axis stays the same.

5. Read the estimate and its uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # extended filtering
   :end-before: # unscented imports

Expected output:

.. code-block:: text

   (30, 1) (30, 1, 1)
   [0.358]
   [0.367]

The final estimate is about 0.358; the simulated concentration is about 0.367.
They need not be identical: the sensor and process are noisy. The covariance
array expresses the filter's uncertainty under its local approximation.
``ekf.smooth(Z)`` can also refine this sequence using later observations.

Unscented Kalman filter: carry a small cloud through the curve
--------------------------------------------------------------

1. Represent uncertainty with sigma points
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The EKF uses a slope to describe a small neighborhood. The unscented Kalman
filter, or UKF, takes another route. It selects a small set of representative
states, called sigma points, and sends each through the actual nonlinear
function. Weighted averages then describe the transformed mean and covariance.

Keep the same ``f``, ``h``, observations, and noise arrays from the EKF section.
Only the method for carrying uncertainty through the model changes.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # unscented imports
   :end-before: # unscented transform

Expected output:

.. code-block:: text

   [0.8, 1.0, 0.6]

The points lie at our mean, 0.8, and on either side of it. Their positions and
weights together represent the initial variance of 0.04. A state of dimension
``n`` uses ``2*n + 1`` points with this generator.

We explicitly choose ``beta=2`` for a Gaussian state distribution and ``kappa=0``
for this illustration. These settings are configurable. The library's default
point configuration instead matches pykalman's additive UKF; see
:doc:`kalmankit.unscented` for those defaults and their meaning.

2. Watch what the nonlinear function does to the cloud
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # unscented transform
   :end-before: # unscented filtering

Expected output:

.. code-block:: text

   [0.768, 0.95, 0.582]
   0.766

Applying ``f`` to the mean alone gives 0.768. Combining the transformed points
gives a mean of 0.766. The difference is small, but it reveals the idea: passing
an uncertain quantity through a curve is not the same as passing its mean
through that curve. The unscented transform also calculates the covariance;
we leave that second result unused in this small demonstration.

3. Filter without supplying derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The UKF needs ``f`` and ``h``, but no Jacobian callbacks. Give it the same
initial state and noise arrays so that it estimates the same experiment.

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # unscented filtering
   :end-before: # unscented smoothing

Expected output:

.. code-block:: text

   (30, 1) (30, 1, 1)
   [0.358]

The two nonlinear filters reach similar answers here. Their route to that
answer differs: one uses local derivatives, and the other propagates a small
cloud of states. The UKF evaluates model functions at several points, so
avoiding Jacobians does not mean that each step is cheaper.

4. Smooth the sequence
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../../examples/quickstart.py
   :language: python
   :start-after: # unscented smoothing
   :end-before: # end quickstart

Expected output:

.. code-block:: text

   [0.358]

As before, the last state is unchanged by smoothing. Earlier states can use
information from later readings. All three filters return the same array
shapes, so plotting means or extracting a standard deviation with
``np.sqrt(covariances[:, 0, 0])`` follows the same pattern.

These examples use finite observations and ordinary vector states. The UKF
models additive noise, as in the equations above. Its numerical requirements
and the prediction, correction, and smoothing equations are described in
:doc:`kalmankit.unscented`.
