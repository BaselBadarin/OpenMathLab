"""Proximal DCA example for min 1/2||x-a||^2 - c*x in R."""
import numpy as np
from openmathlab import dca_with_h

a, c = 2.0, 0.25
f = lambda x: 0.5 * (x[0] - a) ** 2
h = lambda x: c * x[0]
grad_h = lambda x: [c]
prox_f = lambda v, tau: [(v[0] + tau * a) / (1 + tau)]
result = dca_with_h(grad_h, prox_f, f, h, [0.0], step_size=0.5, boost=True)
print(f"x={result.x[0]:.6f}, objective={result.objective:.6f}, converged={result.converged}")
