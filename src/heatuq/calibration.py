"""Bayesian calibration of the 5 physical parameters with NUTS (NumPyro)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from heatuq.solver import solve_heat_equation_2d
from heatuq.surrogate import predict


def solver_forward(sensors, *, nx, ny, t_end, dt):
    """theta (5,) -> solver temperature at `sensors` (rows, cols) at t_end."""
    rows, cols = sensors

    def forward(theta):
        return solve_heat_equation_2d(*theta, nx=nx, ny=ny, t_end=t_end, dt=dt)[rows, cols]

    return forward


def surrogate_forward(model, sensors):
    """theta (5,) -> surrogate temperature at `sensors` (rows, cols) at t_end."""
    rows, cols = sensors

    def forward(theta):
        return predict(model, theta[None])[0][rows, cols]

    return forward


def calibrate_nuts(forward, observations, noise_std, bounds, *, n_warmup, n_samples, n_chains, seed):
    """Sample the posterior of theta (5,) under a uniform prior on `bounds` (5, 2)
    and Gaussian noise of std `noise_std` on `observations` = forward(theta) + noise.

    Returns the `MCMC` object; `mcmc.get_samples()["theta"]` has shape (n_chains * n_samples, 5).
    """
    low, high = jnp.asarray(bounds[:, 0]), jnp.asarray(bounds[:, 1])

    def model(obs):
        theta = numpyro.sample("theta", dist.Uniform(low, high).to_event(1))
        numpyro.sample("obs", dist.Normal(forward(theta), noise_std).to_event(1), obs=obs)

    mcmc = MCMC(
        NUTS(model), num_warmup=n_warmup, num_samples=n_samples, num_chains=n_chains,
        chain_method="vectorized", progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), jnp.asarray(observations), extra_fields=("diverging",))
    return mcmc
