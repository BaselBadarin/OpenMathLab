# Mathematical notes and method limits

## Root finding
For `F: R^n -> R^n`, Newton's direction satisfies `J_F(x_k) s_k=-F(x_k)`. Damping chooses a step length `alpha` to seek residual decrease. A nonsingular Jacobian near a root and suitable differentiability imply local convergence; damping is a practical globalization aid, not a universal guarantee.

## Difference-of-convex optimization
A DC objective is `g-h` with convex `g,h`. DCA solves a convex subproblem formed using `h(x_k)+<grad h(x_k), x-x_k>` as a lower support model. In the proximal realization here, the minimizer is provided by the user as `prox_g(x_k+tau grad h(x_k), tau)`. For constrained/non-smooth models, encode the constraint or nonsmooth convex term in `g` and its proximal map. BDCA extrapolation may improve progress but requires assumptions for theoretical rates/convergence. This implementation checks objective descent for the extrapolated point.

## Galerkin finite elements
For `-(a u')'=q` with test functions vanishing on the Dirichlet boundary, integration by parts yields `int a u'v'=int qv`. The solver uses linear hat functions, elementwise assembly, and Gauss-Legendre integration. On a uniform mesh, the standard P1 method has second-order nodal error for sufficiently smooth solutions and appropriate coefficient/boundary data; constants depend on the problem.

## Stochastic calculus
Brownian motion has independent increments `W(t+dt)-W(t) ~ N(0,dt)`. Euler–Maruyama is the explicit Ito time-stepping scheme; strong/weak rates depend on coefficient regularity and the error notion. Finite grids cannot represent pathwise continuity or quadratic variation exactly.

## Reproducibility
Random generators use NumPy's `default_rng`; pass an integer seed to reproduce a run. Floating-point results can vary slightly across NumPy/BLAS implementations.
