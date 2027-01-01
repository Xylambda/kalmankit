"""Measure batch filtering on a shared linear Gaussian model.

Run from the repository root with ``uv run --no-sync python benchmarks/run.py``.
The benchmark extra supplies plotting, reference, and thread control tools.
"""

import argparse
import gc
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from typing import Callable, Dict, List, Tuple

# thread limits must be set before loading NumPy/SciPy, including Accelerate
# on macOS, which threadpoolctl cannot inspect.
THREAD_VARIABLES = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
)
for variable in THREAD_VARIABLES:
    os.environ[variable] = "1"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pykalman import KalmanFilter as ReferenceFilter  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

from kalmankit import ExtendedKalmanFilter, KalmanFilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("kalmankit KF", "kalmankit EKF", "pykalman KF")
COLORS = ("#0072B2", "#D55E00", "#333333")


def make_filters(n: int, steps: int, seed: int) -> Dict[str, Callable]:
    """Build equivalent float64 models and observations outside timing.

    Parameters
    ----------
    n : int
        State and observation dimension.
    steps : int
        Number of observations.
    seed : int
        Seed for model matrices and simulated observations.

    Returns
    -------
    dict
        Zero-argument batch filtering calls, all using the same observations.
    """
    rng = np.random.default_rng(seed)
    identity = np.eye(n)
    raw = rng.normal(size=(n, n))
    A = 0.95 * raw / np.linalg.norm(raw, ord=2)
    H = identity + 0.1 * rng.normal(size=(n, n)) / np.sqrt(n)
    raw = rng.normal(size=(n, n))
    Q = 0.01 * (identity + raw @ raw.T / n)
    R = 0.1 * identity
    x0 = rng.normal(size=n)
    P0 = identity.copy()
    process = rng.multivariate_normal(np.zeros(n), Q, size=steps)
    noise = rng.multivariate_normal(np.zeros(n), R, size=steps)
    observations = np.empty((steps, n))
    state = x0.copy()
    for k in range(steps):
        state = A @ state + process[k]
        observations[k] = H @ state + noise[k]

    def repeated(matrix: np.ndarray, length: int = steps) -> np.ndarray:
        return np.broadcast_to(matrix, (length, n, n))

    standard = KalmanFilter(
        A=repeated(A),
        xk=x0,
        B=None,
        Pk=P0,
        H=repeated(H),
        Q=repeated(Q),
        R=repeated(R),
    )
    extended = ExtendedKalmanFilter(
        xk=x0,
        Pk=P0,
        Q=repeated(Q),
        R=repeated(R),
        f=lambda x, u: A @ x,
        h=lambda x: H @ x,
        jacobian_A=lambda x, u: A,
        jacobian_H=lambda x: H,
    )
    reference = ReferenceFilter(
        transition_matrices=repeated(A, steps - 1),
        observation_matrices=repeated(H),
        transition_covariance=repeated(Q, steps - 1),
        observation_covariance=repeated(R),
        # pykalman corrects its initial prior before its first prediction.
        initial_state_mean=A @ x0,
        initial_state_covariance=A @ P0 @ A.T + Q,
    )
    return {
        LABELS[0]: lambda: standard.filter(observations),
        LABELS[1]: lambda: extended.filter(observations),
        LABELS[2]: lambda: reference.filter(observations),
    }


def measure(
    calls: Dict[str, Callable], warmups: int, repeats: int, seed: int
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    """Check equivalent outputs, warm up, and time interleaved full passes.

    Returns
    -------
    samples : dict
        Elapsed seconds for each complete filtering call.
    errors : dict
        Maximum absolute mean and covariance differences from pykalman.
    """
    expected = calls[LABELS[2]]()
    errors = {}
    for name, call in calls.items():
        actual = call()
        for obtained, target in zip(actual, expected):
            np.testing.assert_allclose(obtained, target, rtol=1e-8, atol=1e-10)
        errors[name] = max(
            float(np.max(np.abs(obtained - target)))
            for obtained, target in zip(actual, expected)
        )
        for _ in range(warmups):
            call()

    samples: Dict[str, List[float]] = {name: [] for name in calls}
    rng = np.random.default_rng(seed)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            for name in rng.permutation(list(calls)):
                start = perf_counter_ns()
                result = calls[name]()
                elapsed = (perf_counter_ns() - start) / 1e9
                samples[name].append(elapsed)
                # output release is outside timing, as is sample bookkeeping.
                del result
    finally:
        if was_enabled:
            gc.enable()
    return samples, errors


def plot_results(rows: List[dict], destination: Path) -> None:
    """Draw serif, vector plots with median lines and interquartile bands."""
    style = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
        for axis, sweep, key, title, xlabel in zip(
            axes,
            ("dimension", "length"),
            ("n", "steps"),
            (r"State dimension · $T=256$", r"Sequence length · $n=4$"),
            (r"State and observation dimension, $n$", r"Observations, $T$"),
        ):
            selected = [row for row in rows if row["sweep"] == sweep]
            x = [row[key] for row in selected]
            for name, color, marker in zip(LABELS, COLORS, ("o", "s", "^")):
                values = np.array([row["seconds"][name] for row in selected])
                median = np.median(values, axis=1) * 1000
                low, high = np.percentile(values, [25, 75], axis=1) * 1000
                axis.plot(
                    x,
                    median,
                    label=name,
                    color=color,
                    marker=marker,
                    markersize=4.5,
                    linewidth=1.4,
                )
                axis.fill_between(x, low, high, color=color, alpha=0.13)
            axis.set_xscale("log", base=2 if sweep == "dimension" else 10)
            axis.set_yscale("log")
            axis.set_xticks(x, labels=[str(value) for value in x])
            axis.set_xlabel(xlabel)
            axis.set_ylabel("Time per filtering pass (ms)")
            axis.set_title(title, fontsize=12, pad=12)
            axis.grid(axis="y", which="major")
            axis.tick_params(direction="out", length=3)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        figure.tight_layout(rect=(0, 0.10, 1, 1))
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination.with_suffix(".svg"), bbox_inches="tight")
        svg = destination.with_suffix(".svg")
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n",
            encoding="utf-8",
        )
        figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
        figure.savefig(destination.with_suffix(".png"), bbox_inches="tight", dpi=180)
        plt.close(figure)


def write_table(rows: List[dict], destination: Path) -> None:
    """Write a Sphinx table from measured medians, in milliseconds."""
    lines = [
        ".. list-table:: Median time per complete filtering pass (ms)",
        "   :header-rows: 1",
        "",
        "   * - Sweep",
        "     - n",
        "     - T",
        "     - kalmankit KF",
        "     - kalmankit EKF",
        "     - pykalman KF",
    ]
    for row in rows:
        lines.extend(
            [
                f"   * - {row['sweep']}",
                f"     - {row['n']}",
                f"     - {row['steps']}",
            ]
        )
        for name in LABELS:
            lines.append(f"     - {np.median(row['seconds'][name]) * 1000:.3f}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the reference workload and save raw measurements and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if args.repeats < 3 or args.warmups < 1:
        parser.error("use at least three repeats and one warmup")

    rows = []
    cases = [("dimension", n, 256) for n in (1, 2, 4, 8, 16, 32, 64)]
    cases += [("length", 4, steps) for steps in (64, 256, 1024, 4096)]
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        for sweep, n, steps in cases:
            calls = make_filters(n, steps, args.seed)
            samples, errors = measure(calls, args.warmups, args.repeats, args.seed)
            rows.append(
                {
                    "sweep": sweep,
                    "n": n,
                    "steps": steps,
                    "seconds": samples,
                    "max_absolute_error": errors,
                }
            )
            print(f"Completed {sweep}: n={n}, T={steps}", flush=True)

    metadata = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "kalmankit",
                "numpy",
                "scipy",
                "pykalman",
                "matplotlib",
                "threadpoolctl",
            )
        },
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "dtype": "float64",
        "threads": 1,
        "thread_environment": {key: os.environ[key] for key in THREAD_VARIABLES},
        "numpy_build": getattr(np.__config__, "CONFIG", {}),
        "threadpools": pools,
        "command": "uv run --no-sync python benchmarks/run.py "
        f"--seed {args.seed} --warmups {args.warmups} --repeats {args.repeats}",
    }
    (ROOT / "benchmarks/results.json").write_text(
        json.dumps({"metadata": metadata, "results": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_results(rows, ROOT / "docs/source/_static/benchmarks/filter-speed")
    write_table(rows, ROOT / "docs/source/_generated/benchmark-table.rst")
    package_versions = "; ".join(
        f"{name} {number}" for name, number in metadata["packages"].items()
    )
    environment = [
        f"Recorded on {metadata['recorded_at_utc']}.",
        "",
        f"Platform: {metadata['platform']}; {metadata['logical_cpus']} logical CPUs.",
        f"Python: {metadata['python']}. All arrays use float64.",
        "",
        f"Package versions: {package_versions}.",
        "",
    ]
    (ROOT / "docs/source/_generated/benchmark-environment.rst").write_text(
        "\n".join(environment), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
