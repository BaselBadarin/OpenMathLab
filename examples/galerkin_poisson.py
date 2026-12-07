"""P1 Galerkin solution of -u''=1 with zero endpoint values."""
import numpy as np
from openmathlab import solve_poisson_1d

result = solve_poisson_1d(lambda x: np.ones_like(x), n_elements=40)
exact = result.x * (1 - result.x) / 2
print(f"max nodal error={np.max(np.abs(result.u - exact)):.3e}")
