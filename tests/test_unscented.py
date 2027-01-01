"""Independent moment checks and strict comparisons with pykalman's UKF."""

import numpy as np
import pytest
from pykalman import AdditiveUnscentedKalmanFilter
from pykalman import unscented as reference

from kalmankit import (
    KalmanFilter,
    MerweScaledSigmaPoints,
    UnscentedKalmanFilter,
    unscented_transform,
)

RTOL = 1e-9
ATOL = 1e-11


def assert_moments(actual, expected):
    for obtained, target in zip(actual, expected):
        np.testing.assert_allclose(obtained, target, rtol=RTOL, atol=ATOL)


def covariance(rng, n, scale=1.0):
    matrix = rng.normal(size=(n, n))
    return scale * (np.eye(n) + matrix @ matrix.T / n)


def simple_filter(steps=5, **overrides):
    settings = dict(
        xk=np.array([0.3, -0.2]),
        Pk=np.array([[0.7, 0.2], [0.2, 0.5]]),
        Q=np.tile(np.eye(2) * 0.03, (steps, 1, 1)),
        R=np.tile(np.eye(2) * 0.1, (steps, 1, 1)),
        f=lambda x, u: 0.8 * x if u is None else 0.8 * x + u,
        h=lambda x: x + 0.1 * np.sin(x),
    )
    settings.update(overrides)
    return UnscentedKalmanFilter(**settings)


def nonlinear_case(n, m, seed, steps=50):
    rng = np.random.default_rng(seed)
    A = 0.65 * np.eye(n) + rng.normal(size=(n, n)) * 0.03 / np.sqrt(n)
    H = rng.normal(size=(m, n)) / np.sqrt(n)
    Q = covariance(rng, n, 0.02)
    R = covariance(rng, m, 0.08)
    initial_mean = rng.normal(size=n) * 0.2
    initial_covariance = covariance(rng, n, 0.3)
    controls = rng.normal(size=(steps, n)) * 0.03

    def transition(x, u):
        return A @ x + 0.05 * np.sin(x) + 0.01 * x**2 + u

    def observation(x):
        return H @ x + 0.08 * np.sin(H @ x)

    state = initial_mean.copy()
    observations = []
    for u in controls:
        state = transition(state, u) + rng.multivariate_normal(np.zeros(n), Q)
        observations.append(
            observation(state) + rng.multivariate_normal(np.zeros(m), R)
        )
    observations = np.asarray(observations)
    ukf = UnscentedKalmanFilter(
        initial_mean,
        initial_covariance,
        np.tile(Q, (steps, 1, 1)),
        np.tile(R, (steps, 1, 1)),
        transition,
        observation,
    )
    # align the initial prior using only the independent reference transform.
    initial_points = reference.moments2points(
        reference.Moments(initial_mean, initial_covariance)
    )
    _, prior = reference.unscented_transform(
        initial_points, lambda x: transition(x, controls[0]), sigma_noise=Q
    )
    functions = np.array(
        [lambda x, u=u: transition(x, u) for u in controls[1:]], dtype=object
    )[:, None]
    baseline = AdditiveUnscentedKalmanFilter(
        transition_functions=functions,
        observation_functions=observation,
        transition_covariance=Q,
        observation_covariance=R,
        initial_state_mean=prior.mean,
        initial_state_covariance=prior.covariance,
    )
    return ukf, baseline, observations, controls


@pytest.mark.parametrize("n", [1, 2, 4, 10])
@pytest.mark.parametrize(
    "alpha,beta,kappa", [(1.0, 0.0, None), (0.3, 2.0, 0.0), (1e-3, 2.0, 0.0)]
)
def test_sigma_points_recover_moments(n, alpha, beta, kappa):
    rng = np.random.default_rng(2027 + n)
    mean, cov = rng.normal(size=n), covariance(rng, n)
    rule = MerweScaledSigmaPoints(n, alpha, beta, kappa)
    points = rule.sigma_points(mean, cov)
    assert points.shape == (2 * n + 1, n)
    assert_moments(
        unscented_transform(points, rule.weights_mean, rule.weights_covariance),
        (mean, cov),
    )
    assert not rule.weights_mean.flags.writeable
    assert not rule.weights_covariance.flags.writeable


@pytest.mark.parametrize("seed", [0, 1, 2027])
def test_transform_matches_affine_moments(seed):
    rng = np.random.default_rng(seed)
    mean, cov = rng.normal(size=4), covariance(rng, 4)
    matrix, offset = rng.normal(size=(3, 4)), rng.normal(size=3)
    noise = covariance(rng, 3, 0.1)
    rule = MerweScaledSigmaPoints(4, alpha=0.5, beta=2, kappa=0)
    transformed = rule.sigma_points(mean, cov) @ matrix.T + offset
    assert_moments(
        unscented_transform(
            transformed, rule.weights_mean, rule.weights_covariance, noise
        ),
        (matrix @ mean + offset, matrix @ cov @ matrix.T + noise),
    )


def test_transform_matches_quadratic_gaussian_moments():
    mean, variance = 0.4, 0.7
    rule = MerweScaledSigmaPoints(1, alpha=0.5, beta=2, kappa=0)
    transformed = rule.sigma_points(np.array([mean]), np.array([[variance]])) ** 2
    assert_moments(
        unscented_transform(transformed, rule.weights_mean, rule.weights_covariance),
        (
            np.array([mean**2 + variance]),
            np.array([[4 * mean**2 * variance + 2 * variance**2]]),
        ),
    )


@pytest.mark.parametrize("n", [1, 2, 4, 10])
@pytest.mark.parametrize("alpha,beta,kappa", [(1.0, 0.0, None), (0.3, 2.0, 0.0)])
def test_sigma_points_match_pykalman(n, alpha, beta, kappa):
    rng = np.random.default_rng(n)
    mean, cov = rng.normal(size=n), covariance(rng, n)
    rule = MerweScaledSigmaPoints(n, alpha, beta, kappa)
    expected = reference.moments2points(
        reference.Moments(mean, cov), alpha, beta, kappa
    )
    for obtained, target in (
        (rule.sigma_points(mean, cov), expected.points),
        (rule.weights_mean, expected.weights_mean),
        (rule.weights_covariance, expected.weights_covariance),
    ):
        np.testing.assert_allclose(obtained, target, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_transform_matches_pykalman(n):
    rng = np.random.default_rng(n)
    mean, cov = rng.normal(size=n), covariance(rng, n)
    rule = MerweScaledSigmaPoints(n, alpha=0.5, beta=2, kappa=0)
    points = rule.sigma_points(mean, cov)
    noise = covariance(rng, n, 0.03)
    transformed = np.sin(points) + 0.1 * points**2
    expected = reference.points2moments(
        reference.SigmaPoints(transformed, rule.weights_mean, rule.weights_covariance),
        noise,
    )
    assert_moments(
        unscented_transform(
            transformed, rule.weights_mean, rule.weights_covariance, noise
        ),
        expected,
    )


@pytest.mark.parametrize("seed", [0, 8, 2027])
def test_predict_matches_pykalman(seed):
    ukf, _, _, controls = nonlinear_case(4, 2, seed)
    points = reference.moments2points(reference.Moments(ukf.xk, ukf.Pk))
    _, expected = reference.unscented_filter_predict(
        lambda x: ukf.f(x, controls[0]), points, sigma_transition=ukf.Q[0]
    )
    assert_moments(ukf.predict(ukf.xk, controls[0], ukf.Pk, ukf.Q[0]), expected)


@pytest.mark.parametrize("seed", [0, 8, 2027])
def test_update_matches_pykalman(seed):
    ukf, _, Z, _ = nonlinear_case(4, 2, seed)
    prior = reference.Moments(ukf.xk, ukf.Pk)
    points = reference.moments2points(prior)
    expected = reference.unscented_filter_correct(
        ukf.h, prior, points, Z[0], sigma_observation=ukf.R[0]
    )
    assert_moments(ukf.update(ukf.xk, ukf.Pk, Z[0], ukf.R[0]), expected)
    assert len(ukf.kalman_gains) == 1


@pytest.mark.parametrize("seed", [0, 8, 2027])
@pytest.mark.parametrize("n,m", [(1, 1), (2, 1), (2, 3), (4, 2), (6, 4)])
def test_filter_matches_pykalman_nonlinear(n, m, seed):
    ukf, baseline, Z, U = nonlinear_case(n, m, seed)
    actual = ukf.filter(Z, U)
    assert_moments(actual, baseline.filter(Z))
    np.testing.assert_allclose(actual[1], actual[1].swapaxes(-1, -2), atol=ATOL)
    assert np.all(np.linalg.eigvalsh(actual[1]) > 0)
    assert len(ukf.kalman_gains) == len(Z)


@pytest.mark.parametrize("seed", [0, 8, 2027])
@pytest.mark.parametrize("n,m", [(1, 1), (2, 1), (2, 3), (4, 2), (6, 4)])
def test_smooth_matches_pykalman_nonlinear(n, m, seed):
    ukf, baseline, Z, U = nonlinear_case(n, m, seed)
    actual = ukf.smooth(Z, U)
    assert_moments(actual, baseline.smooth(Z))
    np.testing.assert_allclose(actual[1], actual[1].swapaxes(-1, -2), atol=ATOL)
    assert np.all(np.linalg.eigvalsh(actual[1]) > 0)
    assert_moments(
        (actual[0][-1], actual[1][-1]), tuple(a[-1] for a in ukf.filter(Z, U))
    )


@pytest.mark.parametrize("seed", [0, 8, 2027])
@pytest.mark.parametrize("n,m", [(1, 1), (2, 3), (5, 2)])
@pytest.mark.parametrize("alpha,beta,kappa", [(1.0, 0.0, None), (0.5, 2.0, 0.0)])
def test_linear_limit_matches_standard(n, m, seed, alpha, beta, kappa):
    rng = np.random.default_rng(seed)
    steps = 30
    matrices = 0.8 * np.eye(n) + rng.normal(size=(steps, n, n)) * 0.02
    observation = rng.normal(size=(m, n))
    Q = np.array([covariance(rng, n, 0.02 + k * 0.001) for k in range(steps)])
    R = np.array([covariance(rng, m, 0.1 + k * 0.002) for k in range(steps)])
    offsets = rng.normal(size=(steps, n)) * 0.05
    controls = np.column_stack((matrices.reshape(steps, -1), offsets))
    Z = rng.normal(size=(steps, m))
    x0, P0 = rng.normal(size=n), covariance(rng, n)

    matrix_size = n * n

    def transition(x, u):
        return u[:matrix_size].reshape(n, n) @ x + u[matrix_size:]

    ukf = UnscentedKalmanFilter(
        x0,
        P0,
        Q,
        R,
        transition,
        lambda x: observation @ x,
        MerweScaledSigmaPoints(n, alpha, beta, kappa),
    )
    standard = KalmanFilter(
        matrices,
        x0,
        np.tile(np.eye(n), (steps, 1, 1)),
        P0,
        np.tile(observation, (steps, 1, 1)),
        Q,
        R,
    )
    assert_moments(ukf.filter(Z, controls), standard.filter(Z, offsets))
    assert_moments(ukf.smooth(Z, controls), standard.smooth(Z, offsets))


def test_batch_matches_manual_steps():
    ukf = simple_filter(
        Q=np.array(
            [np.array([[0.03, 0.01], [0.01, 0.04]]) * (k + 1) for k in range(5)]
        ),
        R=np.array([np.array([[0.1, 0.02], [0.02, 0.15]]) * (k + 1) for k in range(5)]),
    )
    Z = np.arange(10).reshape(5, 2) * 0.02
    U = np.full((5, 2), 0.01)
    states, covariances = [], []
    mean, cov = ukf.xk.copy(), ukf.Pk.copy()
    reference_mean, reference_cov = mean.copy(), cov.copy()
    baseline = AdditiveUnscentedKalmanFilter(
        transition_functions=lambda x: ukf.f(x, None),
        observation_functions=ukf.h,
        transition_covariance=ukf.Q[0],
        observation_covariance=ukf.R[0],
        initial_state_mean=reference_mean,
        initial_state_covariance=reference_cov,
    )
    for z, u, Q, R in zip(Z, U, ukf.Q, ukf.R):
        mean, cov = ukf.predict(mean, u, cov, Q)
        mean, cov = ukf.update(mean, cov, z, R)
        reference_mean, reference_cov = baseline.filter_update(
            reference_mean,
            reference_cov,
            z,
            transition_function=lambda x: ukf.f(x, u),
            transition_covariance=Q,
            observation_covariance=R,
        )
        assert_moments((mean, cov), (reference_mean, reference_cov))
        states.append(mean)
        covariances.append(cov)
    assert_moments(ukf.filter(Z, U), (np.array(states), np.array(covariances)))


def test_repeated_calls_reset_gains():
    ukf = simple_filter()
    Z = np.full((5, 2), 0.2)
    first = ukf.filter(Z)
    gains = np.array(ukf.kalman_gains)
    assert_moments(ukf.filter(Z), first)
    np.testing.assert_allclose(ukf.kalman_gains, gains, rtol=RTOL, atol=ATOL)
    ukf.smooth(Z)
    np.testing.assert_allclose(ukf.kalman_gains, gains, rtol=RTOL, atol=ATOL)


def test_empty_and_single_observation():
    empty = simple_filter(steps=0)
    result = empty.filter(np.empty((0, 2)))
    assert result[0].shape == (0, 2)
    assert result[1].shape == (0, 2, 2)
    assert empty.kalman_gains == []
    with pytest.raises(ValueError, match="at least one observation"):
        empty.smooth(np.empty((0, 2)))
    single = simple_filter(steps=1)
    Z = np.array([[0.2, -0.1]])
    assert_moments(single.smooth(Z), single.filter(Z))
    scalar = UnscentedKalmanFilter(
        np.array([0.2]),
        np.eye(1),
        np.array([0.01]),
        np.array([0.1]),
        lambda x, u: x,
        lambda x: x,
    )
    assert_moments(scalar.filter(np.array([0.3])), scalar.filter(np.array([[0.3]])))


def test_inputs_are_not_mutated():
    ukf = simple_filter()
    Z = np.full((5, 2), 0.2)
    U = np.full((5, 2), 0.01)
    arrays = [ukf.xk, ukf.Pk, ukf.Q, ukf.R, Z, U]
    before = [a.copy() for a in arrays]
    ukf.filter(Z, U)
    ukf.smooth(Z, U)
    for obtained, expected in zip(arrays, before):
        np.testing.assert_array_equal(obtained, expected)


@pytest.mark.parametrize(
    "case",
    [
        "dimension",
        "boolean_dimension",
        "alpha",
        "beta",
        "kappa",
        "infinite_scale",
        "initial_shape",
        "initial_nan",
        "initial_complex",
        "initial_covariance_shape",
        "negative_covariance",
        "asymmetric_covariance",
        "singular_covariance",
        "wrong_point_dimension",
        "static_Q",
        "negative_Q",
        "asymmetric_R",
        "noise_lengths",
        "observation_shape",
        "observation_nan",
        "observation_mask",
        "time_length",
        "controls_length",
        "controls_nan",
        "controls_shape",
        "transition_shape",
        "observation_callback_shape",
        "transition_nan",
        "observation_callback_nan",
        "non_callable",
        "empty_points",
        "weight_length",
        "weight_sum",
        "weight_nan",
        "negative_transform_noise",
        "update_observation_shape",
        "singular_innovation",
    ],
)
def test_invalid_inputs(case):
    ukf = simple_filter()
    Z = np.zeros((5, 2))
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        if case in (
            "dimension",
            "boolean_dimension",
            "alpha",
            "beta",
            "kappa",
            "infinite_scale",
        ):
            settings = {
                "dimension": dict(n=0),
                "boolean_dimension": dict(n=True),
                "alpha": dict(n=2, alpha=0),
                "beta": dict(n=2, beta=-1),
                "kappa": dict(n=2, kappa=-2),
                "infinite_scale": dict(n=2, alpha=np.inf),
            }
            MerweScaledSigmaPoints(**settings[case])
        elif case in ("initial_shape", "initial_nan", "initial_complex"):
            values = {
                "initial_shape": np.zeros((2, 1)),
                "initial_nan": np.array([np.nan, 0]),
                "initial_complex": np.array([1j, 0]),
            }
            simple_filter(xk=values[case])
        elif case in (
            "initial_covariance_shape",
            "negative_covariance",
            "asymmetric_covariance",
            "singular_covariance",
        ):
            values = {
                "initial_covariance_shape": np.eye(3),
                "negative_covariance": -np.eye(2),
                "asymmetric_covariance": np.array([[1.0, 0.5], [0.0, 1.0]]),
                "singular_covariance": np.zeros((2, 2)),
            }
            simple_filter(Pk=values[case])
        elif case == "wrong_point_dimension":
            simple_filter(points=MerweScaledSigmaPoints(3))
        elif case == "static_Q":
            simple_filter(Q=np.eye(2))
        elif case == "negative_Q":
            simple_filter(Q=-ukf.Q)
        elif case == "asymmetric_R":
            bad = ukf.R.copy()
            bad[0, 0, 1] = 0.1
            simple_filter(R=bad)
        elif case == "noise_lengths":
            simple_filter(R=ukf.R[:-1])
        elif case == "observation_shape":
            ukf.filter(np.zeros((5, 3)))
        elif case == "observation_nan":
            ukf.filter(Z * np.nan)
        elif case == "observation_mask":
            ukf.filter(np.ma.array(Z, mask=True))
        elif case == "time_length":
            ukf.filter(Z[:-1])
        elif case == "controls_length":
            ukf.filter(Z, np.zeros((4, 2)))
        elif case == "controls_nan":
            ukf.filter(Z, np.full((5, 2), np.nan))
        elif case == "controls_shape":
            ukf.filter(Z, np.zeros((5, 2, 1)))
        elif case == "transition_shape":
            simple_filter(f=lambda x, u: x[:, None]).filter(Z)
        elif case == "observation_callback_shape":
            simple_filter(h=lambda x: x[0]).filter(Z)
        elif case == "transition_nan":
            simple_filter(f=lambda x, u: x * np.nan).filter(Z)
        elif case == "observation_callback_nan":
            simple_filter(h=lambda x: x * np.nan).filter(Z)
        elif case == "non_callable":
            simple_filter(f=None)
        elif case == "empty_points":
            unscented_transform(np.empty((0, 2)), np.empty(0), np.empty(0))
        elif case in ("weight_length", "weight_sum", "weight_nan"):
            weights = {
                "weight_length": np.ones(2),
                "weight_sum": np.ones(5),
                "weight_nan": np.full(5, np.nan),
            }[case]
            unscented_transform(np.zeros((5, 2)), weights, np.full(5, 0.2))
        elif case == "negative_transform_noise":
            unscented_transform(
                np.zeros((5, 2)), np.full(5, 0.2), np.full(5, 0.2), -np.eye(2)
            )
        elif case == "update_observation_shape":
            ukf.update(ukf.xk, ukf.Pk, np.zeros(3), ukf.R[0])
        elif case == "singular_innovation":
            simple_filter(h=lambda x: np.zeros(2)).update(
                ukf.xk, ukf.Pk, np.zeros(2), np.zeros((2, 2))
            )
