"""Optional scientific plotting helpers. Importing this module requires matplotlib."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike


def plot_paths(time: ArrayLike, paths: ArrayLike, *, labels: Sequence[str] | None = None,
               ax=None):
    """Plot one or more sampled paths and return the Matplotlib axes."""
    import matplotlib.pyplot as plt

    t = np.asarray(time, dtype=float)
    values = np.asarray(paths, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != t.size:
        raise ValueError("paths must have shape (n_paths, len(time))")
    if ax is None:
        _, ax = plt.subplots()
    for i, path in enumerate(values):
        ax.plot(t, path, label=labels[i] if labels and i < len(labels) else None)
    ax.set_xlabel("time"); ax.set_ylabel("value")
    if labels:
        ax.legend()
    return ax


def plot_convergence(history: ArrayLike, *, ax=None):
    """Plot positive residual/objective magnitudes using a logarithmic y-axis."""
    import matplotlib.pyplot as plt

    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or values.size == 0 or np.any(values < 0):
        raise ValueError("history must be a nonempty nonnegative vector")
    if ax is None:
        _, ax = plt.subplots()
    ax.semilogy(np.arange(values.size), np.maximum(values, np.finfo(float).tiny))
    ax.set_xlabel("iteration"); ax.set_ylabel("residual / objective magnitude")
    return ax
