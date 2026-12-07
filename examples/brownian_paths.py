"""Generate reproducible Brownian paths and optionally save a plot."""
from openmathlab import brownian_motion

sample = brownian_motion(n_steps=500, n_paths=5, seed=2026)
print(f"shape={sample.paths.shape}, final values={sample.paths[:, -1]}")
try:
    from openmathlab.visualization import plot_paths
    import matplotlib.pyplot as plt
    plot_paths(sample.time, sample.paths)
    plt.tight_layout(); plt.savefig("brownian_paths.png", dpi=150)
except ImportError:
    print("Install openmathlab[plot] for plotting.")
