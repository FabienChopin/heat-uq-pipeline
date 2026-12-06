"""heatuq: a 2D transient heat-diffusion finite-difference solver and Monte Carlo dataset generation."""

from heatuq.dataset import PARAM_NAMES, generate_dataset
from heatuq.sampling import sample_uniform_prior
from heatuq.solver import compute_stable_dt, compute_time_steps, solve_heat_equation_2d

__version__ = "0.1.0"

__all__ = [
    "PARAM_NAMES",
    "__version__",
    "compute_stable_dt",
    "compute_time_steps",
    "generate_dataset",
    "sample_uniform_prior",
    "solve_heat_equation_2d",
]
