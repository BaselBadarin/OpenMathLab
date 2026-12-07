"""OpenMathLab: educational numerical and scientific computing methods."""

from .galerkin import GalerkinResult, solve_poisson_1d
from .numerics import RootResult, bisection, finite_difference_jacobian, newton
from .optimization import DCResult, dca_with_h
from .stochastic import BrownianSample, brownian_motion, euler_maruyama

__all__ = ["GalerkinResult", "solve_poisson_1d", "RootResult", "bisection",
           "finite_difference_jacobian", "newton", "DCResult", "dca_with_h",
           "BrownianSample", "brownian_motion", "euler_maruyama"]
__version__ = "0.1.0"
