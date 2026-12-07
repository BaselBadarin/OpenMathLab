from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class DCResult:
    x: NDArray[np.float64]
    converged: bool
    iterations: int
    objective: float
    history: tuple[float, ...]


def dca_with_h(
    grad_h: Callable[[NDArray[np.float64]], ArrayLike],
    prox_g: Callable[[ArrayLike, float], ArrayLike],
    f: Callable[[NDArray[np.float64]], float],
    h: Callable[[NDArray[np.float64]], float],
    x0: ArrayLike,
    *,
    step_size: float,
    max_iter: int = 500,
    atol: float = 1e-8,
    boost: bool = False,
    beta: float = 1.5,
) -> DCResult:
    r"""Proximal DCA/BDCA for ``min g(x)-h(x)``.

    Given convex ``g`` and differentiable convex ``h``, use
    ``x[k+1] = prox_{tau*g}(x[k] + tau*grad_h(x[k]))``. Here ``prox_g(v,tau)``
    must compute ``argmin_z g(z)+||z-v||²/(2*tau)``. The caller supplies ``g``
    as ``f`` (the objective's convex component) and ``h`` explicitly.

    With ``boost=True``, a BDCA-style extrapolation is accepted only if its
    objective is no greater than the ordinary DCA point. This safeguard is
    useful computationally; convergence guarantees require the relevant
    regularity and model assumptions and are not inferred by this routine.
    """
    if step_size <= 0 or max_iter < 0 or atol < 0 or beta <= 0:
        raise ValueError("invalid algorithm parameters")
    x = np.asarray(x0, dtype=float).reshape(-1).copy()
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a nonempty finite vector")
    obj = lambda z: float(f(z) - h(z))
    initial = obj(x)
    if not np.isfinite(initial):
        raise ValueError("objective must be finite at x0")
    values = [initial]
    for k in range(1, max_iter + 1):
        grad = np.asarray(grad_h(x), dtype=float).reshape(-1)
        if grad.shape != x.shape or not np.all(np.isfinite(grad)):
            raise ValueError("grad_h(x) must match x and be finite")
        xn = np.asarray(prox_g(x + step_size * grad, step_size), dtype=float).reshape(-1)
        if xn.shape != x.shape or not np.all(np.isfinite(xn)):
            raise ValueError("prox_g must return a finite vector matching x")
        value = obj(xn)
        if boost:
            candidate = x + beta * (xn - x)
            candidate_value = obj(candidate)
            if np.isfinite(candidate_value) and candidate_value <= value:
                xn, value = candidate, candidate_value
        if not np.isfinite(value):
            raise ValueError("objective must be finite at each iterate")
        values.append(value)
        delta = np.linalg.norm(xn - x)
        x = xn
        if delta <= atol * (1 + np.linalg.norm(x)):
            return DCResult(x, True, k, value, tuple(values))
    return DCResult(x, False, max_iter, values[-1], tuple(values))
