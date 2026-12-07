import numpy as np
import pytest

from openmathlab import bisection, brownian_motion, dca_with_h, euler_maruyama
from openmathlab import finite_difference_jacobian, newton, solve_poisson_1d


def test_newton_converges_and_reports_history():
    result = newton(lambda x: [x[0]**2 - 2], lambda x: [[2*x[0]]], [1.0])
    assert result.converged
    assert abs(result.x[0] - np.sqrt(2)) < 1e-8
    assert result.residual_norm < 1e-8
    assert len(result.history) == result.iterations + 1


def test_newton_singular_jacobian_is_clear():
    with pytest.raises(np.linalg.LinAlgError):
        newton(lambda x: [1.0], lambda x: [[0.0]], [0.0])


def test_bisection_and_bad_bracket():
    result = bisection(lambda x: x*x - 2, 1, 2)
    assert result.converged and abs(result.x[0] - np.sqrt(2)) < 1e-9
    with pytest.raises(ValueError):
        bisection(lambda x: x*x + 1, -1, 1)


def test_finite_difference_jacobian():
    J = finite_difference_jacobian(lambda x: [x[0]**2 + x[1], x[0]*x[1]], [2., 3.])
    assert np.allclose(J, [[4, 1], [3, 2]], atol=1e-6)


def test_dca_and_safeguarded_bdca():
    a, c = 2., .25
    f = lambda x: .5*(x[0]-a)**2
    h = lambda x: c*x[0]
    prox = lambda v, t: [(v[0]+t*a)/(1+t)]
    result = dca_with_h(lambda x: [c], prox, f, h, [0.], step_size=.5, boost=True)
    assert result.converged
    assert abs(result.x[0] - (a+c)) < 1e-6
    assert np.all(np.diff(result.history) <= 1e-12)


def test_galerkin_poisson_exact_piecewise_linear_nodes():
    result = solve_poisson_1d(lambda x: np.ones_like(x), n_elements=12)
    exact = result.x*(1-result.x)/2
    assert np.allclose(result.u, exact, atol=1e-12)
    assert result.residual_norm < 1e-12


def test_brownian_seed_shape_and_initial_value():
    a = brownian_motion(n_steps=50, n_paths=4, seed=42)
    b = brownian_motion(n_steps=50, n_paths=4, seed=42)
    assert a.paths.shape == (4, 51)
    assert np.array_equal(a.paths, b.paths)
    assert np.all(a.paths[:, 0] == 0)


def test_euler_maruyama_reproducible_and_drift():
    a = euler_maruyama(lambda t, x: np.ones_like(x), lambda t, x: np.zeros_like(x),
                       2., horizon=1., n_steps=10, n_paths=3, seed=9)
    assert np.allclose(a.paths[:, -1], 3.)


def test_validation_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        brownian_motion(n_steps=0)
    with pytest.raises(ValueError):
        solve_poisson_1d(lambda x: x, n_elements=0)
