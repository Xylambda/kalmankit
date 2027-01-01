"""Multidimensional implementation of the Kalman Filter algorithm."""

from . import _version, utils
from ._version import get_versions
from .extended import ExtendedKalmanFilter
from .standard import KalmanFilter
from .unscented import (
    MerweScaledSigmaPoints,
    UnscentedKalmanFilter,
    unscented_transform,
)

__all__ = [
    "KalmanFilter",
    "ExtendedKalmanFilter",
    "UnscentedKalmanFilter",
    "MerweScaledSigmaPoints",
    "unscented_transform",
    "utils",
]

__version__ = get_versions()["version"]
del get_versions

__version__ = _version.get_versions()["version"]
