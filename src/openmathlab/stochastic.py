from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BrownianSample:
    time: NDArray[np.float64]
    paths: NDArray[np.float64]
    dt: float


def brownian_motion(*, horizon: float = 1.0, n_steps: int = 1000,
                    n_paths: int = 1, seed: int | None = None,
                    drift: float = 0.0, volatility: float = 1.0,
                    initial: float = 0.0) -> BrownianSample:
    """Simulate arithmetic Brownian motion ``X_t=x0+mu*t+sigma*W_t``.

    Increments are independent Gaussian variables with variance ``dt``.
    Results are reproducible when ``seed`` is set. This is a discretized
    sample path, not a continuous-time exact representation.
    """
    if horizon <= 0 or n_steps < 1 or n_paths < 1 or volatility < 0:
        raise ValueError("horizon, n_steps and n_paths must be positive; volatility nonnegative")
    dt = horizon / n_steps
    rng = np.random.default_rng(seed)
    increments = volatility * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    increments += drift * dt
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = initial
    paths[:, 1:] = initial + np.cumsum(increments, axis=1)
    return BrownianSample(np.linspace(0, horizon, n_steps + 1), paths, dt)


def euler_maruyama(drift, diffusion, initial: float, *, horizon: float,
                   n_steps: int, n_paths: int = 1, seed: int | None = None
                   ) -> BrownianSample:
    """Euler-Maruyama for scalar Ito SDE ``dX=b(t,X)dt+sigma(t,X)dW``."""
    if horizon <= 0 or n_steps < 1 or n_paths < 1:
        raise ValueError("horizon, n_steps and n_paths must be positive")
    dt = horizon / n_steps
    time = np.linspace(0, horizon, n_steps + 1)
    paths = np.empty((n_paths, n_steps + 1)); paths[:, 0] = initial
    rng = np.random.default_rng(seed)
    for k in range(n_steps):
        x = paths[:, k]
        dW = np.sqrt(dt) * rng.standard_normal(n_paths)
        b = np.broadcast_to(np.asarray(drift(time[k], x), dtype=float), x.shape)
        sigma = np.broadcast_to(np.asarray(diffusion(time[k], x), dtype=float), x.shape)
        paths[:, k + 1] = x + b * dt + sigma * dW
    return BrownianSample(time, paths, dt)
