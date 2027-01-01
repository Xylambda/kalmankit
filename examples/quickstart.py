"""Run the three filtering examples from the quickstart guide in order."""

# standard imports
import numpy as np

from kalmankit import KalmanFilter

# standard observations
Z = np.array([[19.8], [20.4], [19.9], [20.2]])
T = len(Z)
print(Z.shape)

# standard model
A = np.ones((T, 1, 1))
H = np.ones((T, 1, 1))
Q = np.full((T, 1, 1), 0.01)
R = np.full((T, 1, 1), 0.3**2)

# standard initial state
x0 = np.array([18.0])
P0 = np.array([[2.0**2]])

# standard filtering
kf = KalmanFilter(A=A, xk=x0, B=None, Pk=P0, H=H, Q=Q, R=R)
states, covariances = kf.filter(Z)
print(states.shape, covariances.shape)
print(np.round(states[:, 0], 2).tolist())

# standard smoothing
smoothed, _ = kf.smooth(Z)
print(round(float(smoothed[0, 0]), 2))
print(np.isclose(smoothed[-1, 0], states[-1, 0]))

# extended imports
from kalmankit import ExtendedKalmanFilter  # noqa: E402


# extended functions
def f(x: np.ndarray, u: object) -> np.ndarray:
    """Advance concentration by one step of quadratic decay.

    Parameters
    ----------
    x : numpy.ndarray, shape (1,)
        Current concentration.
    u : object
        Unused control argument; this example has no external input.

    Returns
    -------
    numpy.ndarray, shape (1,)
        Concentration after the modeled loss.
    """
    return x - 0.05 * x**2


def h(x: np.ndarray) -> np.ndarray:
    """Observe concentration directly.

    Parameters
    ----------
    x : numpy.ndarray, shape (1,)
        State vector containing concentration.

    Returns
    -------
    numpy.ndarray, shape (1,)
        Expected sensor reading.
    """
    return x


# extended jacobians
def jacobian_A(x: np.ndarray, u: object) -> np.ndarray:
    """Evaluate the slope of the transition function.

    Parameters
    ----------
    x : numpy.ndarray, shape (1,)
        State at which to evaluate the derivative.
    u : object
        Unused control argument.

    Returns
    -------
    numpy.ndarray, shape (1, 1)
        Transition Jacobian at ``x``.
    """
    return np.array([[1.0 - 0.1 * x[0]]])


def jacobian_H(x: np.ndarray) -> np.ndarray:
    """Return the slope of the direct observation function.

    Parameters
    ----------
    x : numpy.ndarray, shape (1,)
        State argument required by the callback interface.

    Returns
    -------
    numpy.ndarray, shape (1, 1)
        Unit observation Jacobian.
    """
    return np.eye(1)


# extended observations
rng = np.random.default_rng(7)
T = 30
truth = np.empty((T, 1))
Z = np.empty((T, 1))
state = np.array([1.0])

for k in range(T):
    state = f(state, None) + rng.normal(0.0, 0.01, size=1)
    truth[k] = state
    Z[k] = h(state) + rng.normal(0.0, 0.05, size=1)

print(Z.shape)

# extended model
x0 = np.array([0.8])
P0 = np.array([[0.2**2]])
Q = np.full((T, 1, 1), 0.01**2)
R = np.full((T, 1, 1), 0.05**2)

ekf = ExtendedKalmanFilter(
    xk=x0,
    Pk=P0,
    Q=Q,
    R=R,
    f=f,
    h=h,
    jacobian_A=jacobian_A,
    jacobian_H=jacobian_H,
)

# extended filtering
ekf_states, ekf_covariances = ekf.filter(Z)
print(ekf_states.shape, ekf_covariances.shape)
print(np.round(ekf_states[-1], 3).tolist())
print(np.round(truth[-1], 3).tolist())

# unscented imports
from kalmankit import (  # noqa: E402
    MerweScaledSigmaPoints,
    UnscentedKalmanFilter,
    unscented_transform,
)

# unscented points
points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=0.0)
cloud = points.sigma_points(x0, P0)
print(np.round(cloud[:, 0], 3).tolist())

# unscented transform
propagated = np.array([f(point, None) for point in cloud])
mean, _ = unscented_transform(
    propagated, points.weights_mean, points.weights_covariance, Q[0]
)
print(np.round(propagated[:, 0], 3).tolist())
print(round(float(mean[0]), 3))

# unscented filtering
ukf = UnscentedKalmanFilter(xk=x0, Pk=P0, Q=Q, R=R, f=f, h=h, points=points)
ukf_states, ukf_covariances = ukf.filter(Z)
print(ukf_states.shape, ukf_covariances.shape)
print(np.round(ukf_states[-1], 3).tolist())

# unscented smoothing
ukf_smoothed, _ = ukf.smooth(Z)
print(np.round(ukf_smoothed[-1], 3).tolist())
# end quickstart
