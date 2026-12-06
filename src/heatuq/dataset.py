"""Monte Carlo dataset generation: prior samples and the solver fields they produce."""

from __future__ import annotations

import functools

import jax
import numpy as np

from heatuq.sampling import sample_uniform_prior
from heatuq.solver import solve_heat_equation_2d

PARAM_NAMES = ("alpha", "amplitude", "x0", "y0", "sigma")


def generate_dataset(
    bounds: dict[str, tuple[float, float]],
    n_samples: int,
    seed: int,
    *,
    nx: int,
    ny: int,
    t_end: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the uniform prior and solve for each sample.

    Returns `params` of shape (n_samples, 5), columns in PARAM_NAMES order,
    and `fields` of shape (n_samples, ny, nx), the temperature at t_end.
    """
    samples = sample_uniform_prior({name: bounds[name] for name in PARAM_NAMES}, n_samples, seed)
    params = np.stack([samples[name] for name in PARAM_NAMES], axis=1)
    solve = jax.jit(functools.partial(solve_heat_equation_2d, nx=nx, ny=ny, t_end=t_end, dt=dt))
    fields = np.stack([np.asarray(solve(*p)) for p in params])
    return params, fields
