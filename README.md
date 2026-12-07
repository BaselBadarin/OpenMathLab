# OpenMathLab

OpenMathLab is a Python package for reproducible computational mathematics examples: nonlinear equation solving, difference-of-convex optimization, one-dimensional finite-element Galerkin methods, Brownian motion and Ito SDE simulation, and scientific plots.

> Repository note: this workspace did not contain the linked upstream repository and GitHub was unreachable during preparation. The license declaration below is the requested project setting, **not a verified copy of the upstream license text**. Before uploading, retain the exact existing MIT `LICENSE` file from the GitHub repository and compare attribution requirements.

## Install

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[all]"
```

For core methods only use `python -m pip install -e .`; plotting requires `.[plot]`, notebooks `.[notebooks]`, and tests `.[test]`.

## Modules

- `openmathlab.numerics`: damped Newton method, central finite-difference Jacobian, and bisection.
- `openmathlab.optimization`: proximal DCA and safeguarded BDCA for a supplied convex DC decomposition.
- `openmathlab.galerkin`: P1 finite-element Galerkin method for a 1D diffusion/Poisson boundary-value problem.
- `openmathlab.stochastic`: seeded Brownian paths and scalar Euler–Maruyama for Ito SDEs.
- `openmathlab.visualization`: optional Matplotlib path and convergence plots.

## Quick start

```python
import numpy as np
from openmathlab import newton, brownian_motion, solve_poisson_1d

root = newton(lambda x: np.array([x[0]**2 - 2]),
              lambda x: np.array([[2*x[0]]]), [1.0])
print(root.x, root.converged)

sample = brownian_motion(n_steps=500, n_paths=4, seed=123)

fem = solve_poisson_1d(lambda x: np.ones_like(x), n_elements=40)
```

Reproducible scripts live in `examples/`; runnable notebook source is under `notebooks/`.

## Mathematical notes

Newton solves `J(x_k) s_k = -F(x_k)` and updates `x_{k+1}=x_k+alpha*s_k`. Backtracking halves `alpha` until the residual decreases. Local fast convergence requires standard smoothness and nonsingular-Jacobian conditions; returned status reports when the iteration limit or line search prevents convergence.

For `min g(x)-h(x)` with convex `g,h`, DCA linearizes `h` at the current iterate and minimizes the resulting convex model. The implemented proximal update is `prox_{tau*g}(x+tau*grad h(x))`. The supplied proximal map must correspond to `g`. BDCA adds extrapolation and this implementation accepts it only when it does not increase the objective relative to the DCA step. This safeguard does not by itself prove convergence for arbitrary inputs.

The Galerkin solver uses continuous, piecewise-linear basis functions and assembles the weak form `integral a u' v' = integral f v`. Endpoint Dirichlet values are imposed strongly. Positive bounded diffusion and sufficient regularity are usual assumptions for stability and convergence; the implementation uses elementwise Gauss–Legendre quadrature.

Brownian increments are independent `N(0,dt)` draws. Euler–Maruyama applies `X[n+1]=X[n]+b(t_n,X_n)dt+sigma(t_n,X_n)sqrt(dt) Z_n`, an Ito discretization. Sample paths are finite-grid approximations, not continuous path objects.

## Run examples and tests

```bash
python examples/newton_root.py
python examples/dca_quadratic.py
python examples/galerkin_poisson.py
python examples/brownian_paths.py
python -m pytest
```

Plotting and notebook examples need their optional dependencies installed.

## References

The methods are described by their defining equations and assumptions above. No external bibliography is included in this initial package; add checked bibliographic entries when maintainers choose the preferred editions and citation style.

## License

Intended to remain under the repository's existing MIT license. Preserve its original `LICENSE` file when applying these files to the upstream repository.
