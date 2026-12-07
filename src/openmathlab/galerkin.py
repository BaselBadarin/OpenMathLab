from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class GalerkinResult:
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    residual_norm: float


def solve_poisson_1d(
    source: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    n_elements: int = 40,
    left: float = 0.0,
    right: float = 1.0,
    dirichlet: tuple[float, float] = (0.0, 0.0),
    diffusion: float | Callable[[NDArray[np.float64]], ArrayLike] = 1.0,
    quadrature_order: int = 3,
) -> GalerkinResult:
    r"""P1 finite-element Galerkin solve of ``-(a u')'=source``.

    Homogeneous basis functions are linear on each uniform interval; prescribed
    endpoint Dirichlet data are imposed strongly. Diffusion ``a`` must remain
    positive. Uses Gauss-Legendre quadrature on each element.
    """
    if n_elements < 1 or not left < right or quadrature_order < 1:
        raise ValueError("invalid interval, element count, or quadrature order")
    x = np.linspace(left, right, n_elements + 1)
    nodes = n_elements + 1
    A = np.zeros((nodes, nodes)); b = np.zeros(nodes)
    qx, qw = np.polynomial.legendre.leggauss(quadrature_order)
    for e in range(n_elements):
        xa, xb = x[e], x[e + 1]
        he = xb - xa
        pts = (xa + xb) / 2 + he * qx / 2
        av = diffusion(pts) if callable(diffusion) else diffusion
        av = np.broadcast_to(np.asarray(av, dtype=float), pts.shape)
        if np.any(av <= 0) or not np.all(np.isfinite(av)):
            raise ValueError("diffusion coefficient must be positive and finite")
        local_A = np.array([[1., -1.], [-1., 1.]]) * (np.dot(qw, av) / (2 * he))
        fv = np.asarray(source(pts), dtype=float)
        fv = np.broadcast_to(fv, pts.shape)
        shape = np.vstack(((xb - pts) / he, (pts - xa) / he))
        local_b = (he / 2) * (shape @ (qw * fv))
        idx = np.array([e, e + 1])
        A[np.ix_(idx, idx)] += local_A
        b[idx] += local_b
    u = np.empty(nodes)
    u[0], u[-1] = dirichlet
    interior = np.arange(1, nodes - 1)
    if interior.size:
        rhs = b[interior] - A[np.ix_(interior, [0, nodes - 1])] @ u[[0, nodes - 1]]
        M = A[np.ix_(interior, interior)]
        coeff = np.linalg.solve(M, rhs)
        u[interior] = coeff
        residual = float(np.linalg.norm(M @ coeff - rhs))
    else:
        residual = 0.0
    return GalerkinResult(x, u, u.copy(), residual)
