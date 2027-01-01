"""Sigma points, the unscented transform, and additive unscented filtering."""

from dataclasses import dataclass, field
from numbers import Integral
from typing import Callable, List, Optional, Tuple

import numpy as np

from kalmankit.utils import _smooth_update, _validate_batch_inputs

__all__ = [
    "MerweScaledSigmaPoints",
    "unscented_transform",
    "UnscentedKalmanFilter",
]


def _array(value: np.ndarray, name: str) -> np.ndarray:
    """Convert finite real values to a floating-point array.

    Parameters
    ----------
    value : numpy.ndarray
        Numeric input of any shape, without complex values or masks.
    name : str
        Input name used in validation errors.

    Returns
    -------
    numpy.ndarray
        A finite float64 array with the input shape. It may share storage
        with ``value``; this function does not change its contents.

    Raises
    ------
    ValueError
        If input is complex, masked, nonfinite, or cannot be converted to float.
    """
    if np.iscomplexobj(value) or np.ma.isMaskedArray(value):
        raise ValueError(
            f"{name} must contain finite real values, without masks"
        )

    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")

    return array


def _vector(value: np.ndarray, size: int, name: str) -> np.ndarray:
    """Validate the shape and values of a vector.

    Parameters
    ----------
    value : numpy.ndarray
        State, observation, weight array, or callback result.
    size : int
        Required vector length.
    name : str
        Input name used in validation errors.

    Returns
    -------
    numpy.ndarray, shape (size,)
        Validated floating-point vector; its contents are not changed.

    Raises
    ------
    ValueError
        If input is not a finite real vector of the required length.
    """
    array = _array(value, name)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")

    return array


def _covariance(value: np.ndarray, size: int, name: str) -> np.ndarray:
    """Validate a symmetric, positive semidefinite covariance matrix.

    Parameters
    ----------
    value : numpy.ndarray
        Covariance matrix to validate, without changing its contents.
    size : int
        Required number of rows and columns.
    name : str
        Input name used in validation errors.

    Returns
    -------
    numpy.ndarray, shape (size, size)
        Validated floating-point matrix. Positive definiteness, when needed
        for sigma points, is checked separately by Cholesky factorization.

    Raises
    ------
    ValueError
        If shape, finite real values, symmetry, or eigenvalue checks fail.

    Notes
    -----
    Symmetry uses relative tolerance ``1e-10`` and absolute tolerance ``1e-12``.
    Eigenvalues may be negative only within ``1e-12`` times the larger of one
    and the largest absolute matrix entry, to allow rounding error.
    """
    array = _array(value, name)
    if array.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size})")
    if not np.allclose(array, array.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")

    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(array))))
    if np.linalg.eigvalsh(array)[0] < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")

    return array


def _noise_series(
    value: np.ndarray, size: Optional[int], name: str
) -> np.ndarray:
    """Normalize and validate a sequence of noise covariance matrices.

    Parameters
    ----------
    value : numpy.ndarray, shape (T, n, n)
        Covariance for each time step. Shape ``(T,)`` is also accepted for
        scalar variances, with ``n=1``.
    size : int or None
        Required covariance dimension. If ``None``, infer the dimension
        from the sequence.
    name : str
        Input name used in validation errors.

    Returns
    -------
    numpy.ndarray, shape (T, n, n)
        Independent floating-point copy. Its dimension ``n`` equals ``size``
        when provided; otherwise it is inferred from the input.

    Raises
    ------
    ValueError
        If the sequence shape is invalid or a covariance fails the checks
        described by :func:`_covariance`.
    """
    array = _array(value, name)
    if array.ndim == 1:
        array = array[:, None, None]
    if (
        array.ndim != 3
        or array.shape[1] == 0
        or array.shape[1] != array.shape[2]
    ):
        raise ValueError(f"{name} must have shape (T, n, n) with n positive")

    dimension = array.shape[1]
    if size is not None and dimension != size:
        raise ValueError(f"{name} covariance dimension must be {size}")

    for covariance in array:
        _covariance(covariance, dimension, name)

    return array.copy()


@dataclass(frozen=True, eq=False)
class MerweScaledSigmaPoints:
    r"""Generate scaled sigma points with separate mean and covariance weights.

    Parameters
    ----------
    n : int
        State dimension, greater than zero.
    alpha : float, default=1
        Positive spread parameter.
    beta : float, default=0
        Nonnegative covariance correction. Two is a common Gaussian choice.
    kappa : float, optional
        Secondary spread parameter. Defaults to ``3 - n``.

    Attributes
    ----------
    weights_mean, weights_covariance : numpy.ndarray
        Read-only weight arrays with shape ``(2*n + 1,)``.

    Notes
    -----
    With :math:`c=\alpha^2(n+\kappa)>0` and :math:`\lambda=c-n`, the
    center weight is :math:`W_0^m=\lambda/c`. Other mean weights are
    :math:`1/(2c)`. Covariance weights match the mean weights except for
    :math:`W_0^c=W_0^m+1-\alpha^2+\beta`.

    Defaults match pykalman's additive UKF. Scaling parameters remain
    configurable; very small spreads can cause cancellation in weighted sums.

    Raises
    ------
    ValueError
        If the dimension or scaling parameters are invalid.
    """

    n: int
    alpha: float = 1.0
    beta: float = 0.0
    kappa: Optional[float] = None
    weights_mean: np.ndarray = field(init=False, repr=False)
    weights_covariance: np.ndarray = field(init=False, repr=False)
    _scale: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate scaling parameters and initialize read-only weights.

        Raises
        ------
        ValueError
            If the dimension or scaling parameters do not produce finite
            weights with a positive spread. Parameters are described by
            :class:`MerweScaledSigmaPoints`.
        """
        if (
            isinstance(self.n, bool)
            or not isinstance(self.n, Integral)
            or self.n < 1
        ):
            raise ValueError("n must be a positive integer")

        kappa = 3.0 - self.n if self.kappa is None else float(self.kappa)
        alpha, beta = float(self.alpha), float(self.beta)
        if (
            not np.all(np.isfinite([alpha, beta, kappa]))
            or alpha <= 0
            or beta < 0
        ):
            raise ValueError(
                "alpha must be positive; beta nonnegative; all finite"
            )

        scale = alpha * alpha * (self.n + kappa)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                "alpha**2 * (n + kappa) must be finite and positive"
            )

        weights = np.full(2 * self.n + 1, 0.5 / scale)
        weights[0] = 1.0 - self.n / scale
        covariance_weights = weights.copy()
        covariance_weights[0] += 1.0 - alpha * alpha + beta
        if not np.all(np.isfinite(weights)) or not np.all(
            np.isfinite(covariance_weights)
        ):
            raise ValueError("scaling produces nonfinite weights")

        weights.setflags(write=False)
        covariance_weights.setflags(write=False)

        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "kappa", kappa)
        object.__setattr__(self, "_scale", scale)
        object.__setattr__(self, "weights_mean", weights)
        object.__setattr__(self, "weights_covariance", covariance_weights)

    def sigma_points(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> np.ndarray:
        """Place points around a mean using columns of a Cholesky factor.

        Parameters
        ----------
        mean : numpy.ndarray, shape (n,)
            Distribution mean.
        covariance : numpy.ndarray, shape (n, n)
            Symmetric positive definite covariance.

        Returns
        -------
        numpy.ndarray, shape (2*n + 1, n)
            The center, positive offsets, and negative offsets, in that order.

        Raises
        ------
        ValueError
            If shapes, finite values, or covariance symmetry are invalid.
        numpy.linalg.LinAlgError
            If the covariance is not positive definite. No jitter is added.
        """
        mean = _vector(mean, self.n, "mean")
        covariance = _covariance(covariance, self.n, "covariance")

        offsets = np.linalg.cholesky(covariance).T * np.sqrt(self._scale)
        return np.vstack((mean, mean + offsets, mean - offsets))


def unscented_transform(
    points: np.ndarray,
    weights_mean: np.ndarray,
    weights_covariance: np.ndarray,
    noise_covariance: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Recover a mean and covariance from already transformed sigma points.

    Parameters
    ----------
    points : numpy.ndarray, shape (s, d)
        ``s`` transformed points in ``d`` output dimensions.
    weights_mean, weights_covariance : numpy.ndarray, shape (s,)
        Mean and covariance weights. Mean weights must sum to one.
    noise_covariance : numpy.ndarray, shape (d, d), optional
        Additive noise covariance.

    Returns
    -------
    mean : numpy.ndarray, shape (d,)
        :math:`\mu=\sum_i W_i^m y_i`.
    covariance : numpy.ndarray, shape (d, d)
        :math:`\sum_i W_i^c(y_i-\mu)(y_i-\mu)^T+N`, where :math:`N`
        is the optional additive noise covariance.

    Raises
    ------
    ValueError
        If inputs have invalid shapes, weights, or nonfinite values.

    Notes
    -----
    Ordinary vector means and differences are used. Wrapped angles and
    manifold-valued states are outside this API's scope.
    """
    points = _array(points, "points")
    if points.ndim != 2 or 0 in points.shape:
        raise ValueError("points must have nonempty shape (s, d)")
    wm = _vector(weights_mean, len(points), "weights_mean")
    wc = _vector(weights_covariance, len(points), "weights_covariance")

    # signed weights can be large even when their exact sum is one.
    weight_tolerance = max(1e-11, 10 * np.finfo(float).eps * np.abs(wm).sum())
    if not np.isclose(wm.sum(), 1.0, rtol=0.0, atol=weight_tolerance):
        raise ValueError("mean weights must sum to one")

    # centering avoids cancellation between large weights on a shifted mean.
    mean = points[0] + wm @ (points - points[0])
    differences = points - mean
    covariance = (differences.T * wc) @ differences
    if noise_covariance is not None:
        covariance += _covariance(
            noise_covariance, points.shape[1], "noise_covariance"
        )

    return mean, (covariance + covariance.T) * 0.5


class UnscentedKalmanFilter:
    r"""Unscented filtering and RTS smoothing with additive Gaussian noise.

    The model is :math:`x_k=f(x_{k-1},u_k)+q_k` and
    :math:`z_k=h(x_k)+r_k`, with covariances :math:`Q_k` and :math:`R_k`.
    No Jacobians are required. All sigma-point operations use ordinary vector
    means and differences; wrapped angles are not supported.

    Parameters
    ----------
    xk : numpy.ndarray, shape (n,)
        Initial state mean, before the first prediction.
    Pk : numpy.ndarray, shape (n, n)
        Initial positive definite covariance.
    Q : numpy.ndarray, shape (T, n, n)
        Process noise covariances. Index ``k`` describes the transition into
        observation ``k``, including index zero.
    R : numpy.ndarray, shape (T, m, m)
        Observation noise covariances. ``m`` is the observation dimension.
        For one-dimensional noise, ``Q`` and ``R`` may have shape ``(T,)``.
    f : callable
        Transition ``f(x, u)`` returning shape ``(n,)``. ``u`` is ``None``
        when no controls are supplied.
    h : callable
        Observation ``h(x)`` returning shape ``(m,)``.
    points : MerweScaledSigmaPoints, optional
        Sigma-point configuration. Its dimension must match ``xk``.
        Defaults match pykalman's additive unscented filter.

    Raises
    ------
    ValueError
        If shapes, dimensions, finite values, or noise covariances are invalid.
    numpy.linalg.LinAlgError
        If the initial covariance is not positive definite.

    Notes
    -----
    Filtering predicts before every observation. To compare with pykalman,
    predict once and supply that mean and covariance as its initial prior.
    Sigma points are regenerated after adding process noise so the observation
    transform includes that uncertainty. Linear solves compute gains; singular
    innovation covariances raise an error rather than use a pseudoinverse.
    """

    def __init__(
        self,
        xk: np.ndarray,
        Pk: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        f: Callable,
        h: Callable,
        points: Optional[MerweScaledSigmaPoints] = None,
    ) -> None:
        initial = _array(xk, "xk")
        if initial.ndim != 1 or len(initial) == 0:
            raise ValueError("xk must be a nonempty vector")

        self.state_size: int = len(initial)
        self.xk: np.ndarray = initial.copy()
        self.Pk: np.ndarray = _covariance(Pk, self.state_size, "Pk").copy()
        np.linalg.cholesky(self.Pk)

        self.points: MerweScaledSigmaPoints = (
            MerweScaledSigmaPoints(self.state_size)
            if points is None
            else points
        )
        if not isinstance(self.points, MerweScaledSigmaPoints):
            raise ValueError(
                "points must be a MerweScaledSigmaPoints instance"
            )
        if self.points.n != self.state_size:
            raise ValueError("points dimension must match xk")

        self.Q: np.ndarray = _noise_series(Q, self.state_size, "Q")
        self.R: np.ndarray = _noise_series(R, None, "R")
        self.observation_size: int = self.R.shape[1]

        if len(self.Q) != len(self.R):
            raise ValueError("Q and R must have the same time length")

        if not callable(f) or not callable(h):
            raise ValueError("f and h must be callable")
        self.f: Callable = f
        self.h: Callable = h

        #: gains from the latest batch pass; filtering and smoothing reset them.
        self.kalman_gains: List[np.ndarray] = []

    def predict(
        self,
        xk: np.ndarray,
        uk: Optional[np.ndarray],
        Pk: np.ndarray,
        Qk: np.ndarray,
        *,
        return_cross_covariance: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        r"""Predict state moments by passing sigma points through ``f``.

        Let :math:`\chi_i` represent the supplied mean :math:`x_k` and
        covariance :math:`P_k`. With control :math:`u_k`, prediction is

        .. math::

            y_i &= f(\chi_i,u_k), \\
            \bar{x} &= \sum_i W_i^m y_i, \\
            \bar{P} &= \sum_i W_i^c (y_i-\bar{x})(y_i-\bar{x})^T + Q_k.

        The weights :math:`W_i^m` and :math:`W_i^c` come from ``points``.
        The independent additive process noise has covariance :math:`Q_k`.
        This method does not change the configured initial state or gain
        history.

        Parameters
        ----------
        xk, Pk : numpy.ndarray
            Previous mean ``(n,)`` and positive definite covariance ``(n, n)``.
        uk : numpy.ndarray or None
            Control argument passed to ``f``.
        Qk : numpy.ndarray, shape (n, n)
            Positive semidefinite process noise covariance.
        return_cross_covariance : bool, default=False
            Also return the covariance between the input state and its
            prediction. The RTS smoother uses this extra result.

        Returns
        -------
        mean, covariance : numpy.ndarray
            Predicted moments with shapes ``(n,)`` and ``(n, n)``.
        cross_covariance : numpy.ndarray, shape (n, n), optional
            Returned only when ``return_cross_covariance`` is true. For input
            points :math:`\chi_i` and propagated points :math:`y_i`,

            .. math::

                C = \sum_i W_i^c (\chi_i-x_k)(y_i-\bar{x})^T.

            Independent additive process noise does not contribute to
            this cross covariance.

        Raises
        ------
        ValueError
            If input shapes, finite values, covariance checks, or transition
            callback output validation fail.
        numpy.linalg.LinAlgError
            If ``Pk`` is not positive definite.
        """
        points = self.points.sigma_points(xk, Pk)
        propagated = np.array(
            [
                _vector(self.f(point, uk), self.state_size, "f(x, u)")
                for point in points
            ]
        )

        mean, covariance = unscented_transform(
            propagated,
            self.points.weights_mean,
            self.points.weights_covariance,
            Qk,
        )

        if return_cross_covariance:
            cross_covariance = (
                (points - xk).T * self.points.weights_covariance
            ) @ (propagated - mean)
            return mean, covariance, cross_covariance

        return mean, covariance

    def update(
        self, xk: np.ndarray, Pk: np.ndarray, zk: np.ndarray, Rk: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Correct predicted moments using an observation and append the gain.

        Generate fresh sigma points :math:`\chi_i` from the supplied prior
        mean :math:`x^-` and covariance :math:`P^-`, including process noise.
        Map them through the observation function:

        .. math::

            z_i &= h(\chi_i), \\
            \bar{z} &= \sum_i W_i^m z_i, \\
            S &= \sum_i W_i^c (z_i-\bar{z})(z_i-\bar{z})^T + R_k, \\
            C &= \sum_i W_i^c (\chi_i-x^-)(z_i-\bar{z})^T.

        Here :math:`S` is the predicted observation covariance and :math:`C`
        the state-observation cross covariance. For measurement :math:`z_k`,
        the gain and corrected moments are

        .. math::

            K &= C S^{-1}, \\
            x^+ &= x^- + K(z_k-\bar{z}), \\
            P^+ &= P^- - K S K^T.

        A linear solve computes :math:`K` without forming an inverse.

        Parameters
        ----------
        xk, Pk : numpy.ndarray
            Prior mean ``(n,)`` and positive definite covariance ``(n, n)``.
        zk : numpy.ndarray, shape (m,)
            Finite observation vector.
        Rk : numpy.ndarray, shape (m, m)
            Positive semidefinite observation noise covariance.

        Returns
        -------
        mean, covariance : numpy.ndarray
            Corrected moments with shapes ``(n,)`` and ``(n, n)``.

        Raises
        ------
        ValueError
            If input validation or observation callback validation fails.
        numpy.linalg.LinAlgError
            If the prior or innovation covariance is singular.
        """
        points = self.points.sigma_points(xk, Pk)
        observed = np.array(
            [
                _vector(self.h(point), self.observation_size, "h(x)")
                for point in points
            ]
        )

        mean, innovation = unscented_transform(
            observed,
            self.points.weights_mean,
            self.points.weights_covariance,
            Rk,
        )

        cross = ((points - xk).T * self.points.weights_covariance) @ (
            observed - mean
        )
        gain = np.linalg.solve(innovation.T, cross.T).T

        state = xk + gain @ (_vector(zk, self.observation_size, "zk") - mean)
        covariance = Pk - gain @ innovation @ gain.T

        self.kalman_gains.append(gain)

        return state, (covariance + covariance.T) * 0.5

    def filter(
        self, Z: np.ndarray, U: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Filter observations, restarting from ``xk`` and ``Pk`` each call.

        Parameters
        ----------
        Z : numpy.ndarray, shape (T, m)
            Finite observations; shape ``(T,)`` is also accepted when ``m=1``.
        U : numpy.ndarray, optional
            Finite control sequence of time length ``T``.

        Returns
        -------
        states, covariances : numpy.ndarray
            Arrays of shapes ``(T, n)`` and ``(T, n, n)``. Empty input returns
            empty arrays and clears the gain history.

        Raises
        ------
        ValueError
            If dimensions, time lengths, or callback output shapes are invalid.
        """
        Z = _array(Z, "Z")
        if Z.ndim == 1 and self.observation_size == 1:
            Z = Z[:, None]

        if Z.ndim != 2 or Z.shape[1] != self.observation_size:
            raise ValueError("Z must have shape (T, observation_size)")

        if U is not None:
            U = _array(U, "U")
            if U.ndim not in (1, 2):
                raise ValueError("U must have shape (T,) or (T, control_size)")

        _validate_batch_inputs(Z, U, Q=self.Q, R=self.R)

        states = np.empty((len(Z), self.state_size))
        covariances = np.empty((len(Z), self.state_size, self.state_size))
        mean, covariance = self.xk.copy(), self.Pk.copy()

        self.kalman_gains = []

        for k, observation in enumerate(Z):
            control = None if U is None else U[k]
            mean, covariance = self.predict(
                mean, control, covariance, self.Q[k]
            )

            mean, covariance = self.update(
                mean, covariance, observation, self.R[k]
            )

            states[k], covariances[k] = mean, covariance

        return states, covariances

    def smooth(
        self, Z: np.ndarray, U: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run an additive unscented RTS backward pass after filtering.

        Parameters
        ----------
        Z, U : numpy.ndarray
            Observations and optional controls, as in :meth:`filter`.

        Returns
        -------
        states, covariances : numpy.ndarray
            Smoothed arrays of shapes ``(T, n)`` and ``(T, n, n)``.

        Raises
        ------
        ValueError
            If no observations are supplied, or filtering inputs are invalid.

        Notes
        -----
        The transition from filtered state ``k`` to ``k + 1`` uses ``Q[k+1]``
        and ``U[k+1]``. The cross covariance comes from transforming the
        filtered sigma points; it excludes independent additive process noise.
        Prediction calls :meth:`predict` with ``return_cross_covariance=True``.
        The backward correction follows :func:`kalmankit.utils._smooth_update`,
        rather than the measurement correction in :meth:`update`.
        """
        if len(Z) == 0:
            raise ValueError("smoothing requires at least one observation")

        states, covariances = self.filter(Z, U)
        means_smooth, covariances_smooth = states.copy(), covariances.copy()

        for k in range(len(states) - 2, -1, -1):
            control = None if U is None else U[k + 1]
            mean, covariance, cross_covariance = self.predict(
                states[k],
                control,
                covariances[k],
                self.Q[k + 1],
                return_cross_covariance=True,
            )

            means_smooth[k], covariances_smooth[k] = _smooth_update(
                states[k],
                covariances[k],
                mean,
                covariance,
                means_smooth[k + 1],
                covariances_smooth[k + 1],
                cross_covariance,
            )

        return means_smooth, covariances_smooth
