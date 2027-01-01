"""
Convenience and utility functions for the library
"""

from typing import Optional, Tuple

import numpy as np

__all__ = ["check_none_and_broadcast", "is_nan_all"]


def _validate_batch_inputs(
    Z: np.ndarray, U: Optional[np.ndarray] = None, **arrays: np.ndarray
) -> None:
    """Check observation dimensions and matching batch time lengths.

    Parameters
    ----------
    Z : numpy.ndarray, shape (T,) or (T, m)
        Finite observations, with at least one variable when two-dimensional.
    U : numpy.ndarray, optional
        Control sequence whose first axis has length ``T``.
    **arrays : numpy.ndarray
        Named model sequences whose first axes must also have length ``T``.
        Names are included in validation errors.

    Raises
    ------
    ValueError
        If observations have invalid dimensions or nonfinite values, or a
        model or control sequence has a different time length.

    Notes
    -----
    Inputs are not changed. Checking lengths before iteration prevents ``zip``
    from silently truncating a batch to its shortest input.
    """
    observations = np.asarray(Z)
    if observations.ndim not in (1, 2):
        raise ValueError("Z must have shape (T,) or (T, observation_size)")
    if observations.ndim == 2 and observations.shape[1] == 0:
        raise ValueError("Z must contain at least one observation variable")
    if not np.all(np.isfinite(observations)):
        raise ValueError("Z must contain only finite observations")

    if U is not None:
        arrays["U"] = U

    for name, value in arrays.items():
        array = np.asarray(value)
        if array.ndim == 0 or len(array) != len(observations):
            raise ValueError(f"{name} must have the same time length as Z")


def _smooth_update(
    xk: np.ndarray,
    Pk: np.ndarray,
    xk_prior: np.ndarray,
    Pk_prior: np.ndarray,
    xk_next: np.ndarray,
    Pk_next: np.ndarray,
    cross_covariance: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Refine a filtered state with the next smoothed state using RTS.

    Parameters
    ----------
    xk, Pk : numpy.ndarray
        Filtered mean ``(n,)`` and covariance ``(n, n)`` at time ``k``.
    xk_prior, Pk_prior : numpy.ndarray
        Mean ``(n,)`` and covariance ``(n, n)`` predicted from ``k`` to ``k+1``.
    xk_next, Pk_next : numpy.ndarray
        Smoothed mean ``(n,)`` and covariance ``(n, n)`` at time ``k+1``.
    cross_covariance : numpy.ndarray, shape (n, n)
        Covariance between the filtered state at ``k`` and its prediction at
        ``k+1``, before incorporating future observations.

    Returns
    -------
    mean, covariance : numpy.ndarray
        Smoothed mean ``(n,)`` and symmetric covariance ``(n, n)`` at ``k``.
        Inputs are not changed.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the predicted covariance is singular.

    Notes
    -----
    For cross covariance :math:`C_k`, the smoothing gain and correction are

    .. math::

        G_k &= C_k (P_{k+1}^{-})^{-1}, \\
        x_k^s &= x_k + G_k (x_{k+1}^s - x_{k+1}^{-}), \\
        P_k^s &= P_k + G_k (P_{k+1}^s - P_{k+1}^{-}) G_k^T.

    Here :math:`-` marks a prediction and :math:`s` a smoothed estimate.
    A linear solve computes the gain. Symmetrization removes rounding
    asymmetry; it does not repair negative eigenvalues.
    """
    gain = np.linalg.solve(Pk_prior.T, cross_covariance.T).T

    mean = xk + gain @ (xk_next - xk_prior)
    covariance = Pk + gain @ (Pk_next - Pk_prior) @ gain.T

    return mean, (covariance + covariance.T) * 0.5


def check_none_and_broadcast(
    arr: Optional[np.ndarray], broad_to: np.ndarray
) -> np.ndarray:
    """Helper function.

    Check wether "arr" is None and generate a new array with shape equal to
    "broad_to" shape of np.nan values.

    Parameters
    ----------
    arr : numpy.ndarray
        Array to check if is None.
    broad_to : numpy.ndarry
        Array whose shape will be mimicked if "arr" is None.

    Returns
    -------
    arr : np.ndarray
        Array with np.nan values or original array if is not None.
    """
    if arr is None:
        arr = np.full_like(broad_to, np.nan)

    return arr


def is_nan_all(arr: np.ndarray) -> bool:
    """Check if all elements of the given array are nan.

    Parameters
    ----------
    arr : numpy.ndarray
        NumPy array to check.

    Return
    ------
    bool
        Whether all elements are nan (True) or not (False).
    """
    return np.isnan(arr).all()
