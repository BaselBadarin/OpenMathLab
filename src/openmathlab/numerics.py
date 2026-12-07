from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RootResult:
    x: FloatArray
    converged: bool
    iterations: int
    residual_norm: float
    history: tuple[float, ...]


def newton(
    fun: Callable[[FloatArray], ArrayLike],
    jac: Callable[[FloatArray], ArrayLike],
    x0: ArrayLike,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-8,
    max_iter: int = 100,
    damping: bool = True,
    min_step: float = 2.0**-20,
) -> RootResult:
    """Solve F(x)=0 by damped Newton steps with residual backtracking.

    ``jac(x)`` must be square and nonsingular near the solution. The method
    reports failure through ``converged=False`` rather than hiding exhaustion.
    """
    if atol < 0 or rtol < 0 or max_iter < 0 or not 0 < min_step <= 1:
        raise ValueError("invalid tolerances, iteration count, or min_step")
    x = np.asarray(x0, dtype=float).reshape(-1).copy()
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a nonempty finite vector")
    f = np.asarray(fun(x), dtype=float).reshape(-1)
    if f.size != x.size or not np.all(np.isfinite(f)):
        raise ValueError("fun(x) must return a finite vector matching x0")
    scale = max(1.0, float(np.linalg.norm(f)))
    history = [float(np.linalg.norm(f))]
    target = atol + rtol * scale
    if history[-1] <= target:
        return RootResult(x, True, 0, history[-1], tuple(history))
    for k in range(1, max_iter + 1):
        J = np.asarray(jac(x), dtype=float)
        if J.shape != (x.size, x.size) or not np.all(np.isfinite(J)):
            raise ValueError("jac(x) must be a finite square matrix")
        try:
            step = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError("Newton Jacobian is singular") from exc
        alpha = 1.0
        candidate = x + step
        fc = np.asarray(fun(candidate), dtype=float).reshape(-1)
        if fc.size != x.size or not np.all(np.isfinite(fc)):
            raise ValueError("fun(x) returned invalid values during iteration")
        norm = float(np.linalg.norm(fc))
        if damping:
            while norm >= history[-1] and alpha > min_step:
                alpha *= 0.5
                candidate = x + alpha * step
                fc = np.asarray(fun(candidate), dtype=float).reshape(-1)
                norm = float(np.linalg.norm(fc))
            if norm >= history[-1]:
                return RootResult(x, False, k - 1, history[-1], tuple(history))
        x, f = candidate, fc
        history.append(norm)
        if norm <= target:
            return RootResult(x, True, k, norm, tuple(history))
    return RootResult(x, False, max_iter, history[-1], tuple(history))


def finite_difference_jacobian(fun: Callable[[FloatArray], ArrayLike], x: ArrayLike,
                                *, step: float | None = None) -> FloatArray:
    """Central finite-difference Jacobian, with scale-aware coordinate steps."""
    point = np.asarray(x, dtype=float).reshape(-1)
    if not np.all(np.isfinite(point)):
        raise ValueError("x must be finite")
    h0 = np.cbrt(np.finfo(float).eps) if step is None else float(step)
    if h0 <= 0:
        raise ValueError("step must be positive")
    f0 = np.asarray(fun(point), dtype=float).reshape(-1)
    J = np.empty((f0.size, point.size))
    for j in range(point.size):
        h = h0 * max(1.0, abs(point[j]))
        delta = np.zeros_like(point); delta[j] = h
        J[:, j] = (np.asarray(fun(point + delta), dtype=float).reshape(-1)
                   - np.asarray(fun(point - delta), dtype=float).reshape(-1)) / (2 * h)
    return J


def bisection(fun: Callable[[float], float], a: float, b: float, *,
              atol: float = 1e-12, max_iter: int = 200) -> RootResult:
    """Bracketed scalar root solver; endpoints must have opposite signs."""
    if not a < b or atol <= 0 or max_iter < 0:
        raise ValueError("require a < b, atol > 0 and max_iter >= 0")
    fa, fb = float(fun(a)), float(fun(b))
    if not np.isfinite(fa + fb) or fa * fb > 0:
        raise ValueError("finite endpoint values with a sign change are required")
    history: list[float] = []
    mid = (a + b) / 2
    for k in range(max_iter + 1):
        mid = (a + b) / 2
        fm = float(fun(mid)); history.append(abs(fm))
        if abs(fm) <= atol or (b - a) / 2 <= atol:
            return RootResult(np.array([mid]), True, k, abs(fm), tuple(history))
        if fa * fm <= 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return RootResult(np.array([mid]), False, max_iter, history[-1], tuple(history))
