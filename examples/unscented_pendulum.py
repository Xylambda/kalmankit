"""Estimate an unwrapped pendulum angle without supplying Jacobians."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from kalmankit import UnscentedKalmanFilter

DT = 0.05


def transition(x: np.ndarray, u: Optional[np.ndarray]) -> np.ndarray:
    """Advance angle and angular velocity by one Euler step."""
    angle, velocity = x
    return np.array([angle + DT * velocity, velocity - DT * 9.81 * np.sin(angle)])


def observation(x: np.ndarray) -> np.ndarray:
    """Observe the ordinary, unwrapped angle coordinate."""
    return x[:1]


def main() -> None:
    """Simulate a pendulum and plot its filtered and smoothed angle."""
    rng = np.random.default_rng(2027)
    steps = 150
    Q = np.diag([1e-5, 1e-4])
    R = np.array([[0.03**2]])
    truth = np.empty((steps, 2))
    Z = np.empty((steps, 1))
    state = np.array([0.8, 0.0])
    for k in range(steps):
        state = transition(state, None) + rng.multivariate_normal(np.zeros(2), Q)
        truth[k] = state
        Z[k] = observation(state) + rng.normal(0.0, 0.03)

    ukf = UnscentedKalmanFilter(
        xk=np.array([0.7, 0.0]),
        Pk=np.diag([0.03, 0.05]),
        Q=np.tile(Q, (steps, 1, 1)),
        R=np.tile(R, (steps, 1, 1)),
        f=transition,
        h=observation,
    )
    filtered, _ = ukf.filter(Z)
    smoothed, _ = ukf.smooth(Z)
    time = np.arange(1, steps + 1) * DT
    _, axis = plt.subplots(figsize=(9, 4))
    axis.scatter(time, Z[:, 0], s=8, alpha=0.35, label="observations")
    axis.plot(time, truth[:, 0], color="black", linewidth=1, label="true angle")
    axis.plot(time, filtered[:, 0], label="filtered")
    axis.plot(time, smoothed[:, 0], label="smoothed")
    axis.set(xlabel="Time (s)", ylabel="Unwrapped angle (rad)")
    axis.legend(frameon=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
