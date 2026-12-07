"""Newton's method for the scalar equation x^2=2."""
import numpy as np
from openmathlab import newton

result = newton(lambda x: [x[0] ** 2 - 2], lambda x: [[2 * x[0]]], [1.0])
print(f"root={result.x[0]:.12f}, residual={result.residual_norm:.2e}, converged={result.converged}")
