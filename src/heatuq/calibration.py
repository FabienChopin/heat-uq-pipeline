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


def calibrate_nuts(
    forward, observations, noise_std, bounds, *, n_warmup, n_samples, n_chains, seed, power_reparam=False
):
    """Sample the posterior of theta (5,) under a uniform prior on `bounds` (5, 2)
    and Gaussian noise of std `noise_std` on `observations` = forward(theta) + noise.

    With `power_reparam`, NUTS samples the source power P = amplitude * sigma**2
    and then sigma given P, instead of amplitude and sigma; the prior (hence the
    posterior) on theta is unchanged.
    Returns the `MCMC` object; `mcmc.get_samples()["theta"]` has shape (n_chains * n_samples, 5).
    """
    low, high = jnp.asarray(bounds[:, 0]), jnp.asarray(bounds[:, 1])
    (a_lo, a_hi), (s_lo, s_hi) = bounds[1], bounds[4]

    def model(obs):
        if power_reparam:
            alpha = numpyro.sample("alpha", dist.Uniform(low[0], high[0]))
            x0 = numpyro.sample("x0", dist.Uniform(low[2], high[2]))
            y0 = numpyro.sample("y0", dist.Uniform(low[3], high[3]))
            power = numpyro.sample("power", dist.Uniform(a_lo * s_lo**2, a_hi * s_hi**2))
            # sigma range compatible with amplitude = power / sigma**2 in [a_lo, a_hi]
            sig_lo = jnp.maximum(s_lo, jnp.sqrt(power / a_hi))
            sig_hi = jnp.minimum(s_hi, jnp.sqrt(power / a_lo))
            # sigma = sig_lo + u * width, u ~ U(0, 1): the bounds of u stay fixed whatever power is.
            width = sig_hi - sig_lo
            u = numpyro.sample("sigma_unit", dist.Uniform(0.0, 1.0))
            sigma = sig_lo + u * width
            # Uniform prior on (amplitude, sigma) is proportional to 1 / sigma**2 in (power, sigma),
            # hence to width / sigma**2 in (power, u). width vanishes only at the two ends of the
            # power range (zero prior mass); the floor keeps the log density finite there.
            numpyro.factor("prior_jacobian", -2 * jnp.log(sigma) + jnp.log(jnp.maximum(width, jnp.finfo(width.dtype).tiny)))
            theta = numpyro.deterministic("theta", jnp.stack([alpha, power / sigma**2, x0, y0, sigma]))
        else:
            theta = numpyro.sample("theta", dist.Uniform(low, high).to_event(1))
        numpyro.sample("obs", dist.Normal(forward(theta), noise_std).to_event(1), obs=obs)

    mcmc = MCMC(
        NUTS(model), num_warmup=n_warmup, num_samples=n_samples, num_chains=n_chains,
        chain_method="vectorized", progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), jnp.asarray(observations), extra_fields=("diverging",))
    return mcmc
