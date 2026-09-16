"""Random-uniform Monte Carlo sampling of a bounded prior."""

from __future__ import annotations

import numpy as np


def sample_uniform_prior(
    bounds: dict[str, tuple[float, float]],
    n_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Draw n_samples independent Uniform(low, high) samples per parameter.

    Returns a dict mapping each `bounds` key to a 1D array of length
    n_samples.
    """
    invalid = [name for name, (low, high) in bounds.items() if low > high]
    if invalid:
        raise ValueError(f"low > high for: {', '.join(invalid)}")
    rng = np.random.default_rng(seed)
    return {name: rng.uniform(low, high, size=n_samples) for name, (low, high) in bounds.items()}
