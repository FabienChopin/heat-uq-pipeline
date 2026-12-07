# heat-uq-pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A 2D transient heat-diffusion solver, differentiable with respect to its physical
parameters, the Monte Carlo dataset generation built on it, MLP surrogates
trained on that dataset, and Bayesian calibration of the physical parameters
with NUTS, using either the solver or a surrogate. Results and limits so far:
[docs/bilan.md](docs/bilan.md) (French); research map: [docs/pistes.md](docs/pistes.md).

## Equation

```
dT/dt = alpha * laplacian(T) + S(x, y)      on [0, lx] x [0, ly]
T = 0 on the boundary, T(x, y, 0) = 0
S(x, y) = amplitude * exp(-((x-x0)^2 + (y-y0)^2) / (2*sigma^2))
```

Five physical parameters are exposed for later calibration: `alpha` (thermal
diffusivity), `amplitude`, `x0`, `y0`, and `sigma` (the Gaussian source term).

## Method

Explicit forward-Euler time-stepping with a 5-point Laplacian stencil, written in
`jax.numpy` so the output is differentiable w.r.t. the 5 physical parameters via
`jax.jacfwd`. Use forward-mode (`jacfwd`) specifically: there are only 5 inputs
but `nx * ny` outputs, and reverse-mode (`jax.jacobian`/`jax.grad`) would be far
slower here since its cost scales with the number of outputs, not inputs.

`dt` must be passed explicitly — it can't be auto-selected from `alpha` inside the
function, because `alpha` may itself be a traced (differentiated) value, and the
number of time steps needs to be fixed before running. Use `compute_stable_dt`
with a concrete `alpha` beforehand to pick a safe `dt`. `dt` is the maximum step:
the solver runs `n_steps` equal steps of `t_end / n_steps <= dt`, so it lands
exactly on `t_end`; `compute_time_steps(t_end, dt)` returns `(n_steps, dt_used)`.

## Limits for UQ

Fixing `dt` once (rather than per-`alpha`) keeps the solver traceable, but it
also means discretization error isn't uniform across an `alpha` sweep — it
shows up as numerical noise in results and derivatives, worst near the top of
the explored range. Not addressed properly yet. In practice, `dt` should be
fixed once per full study — dataset generation, surrogate training, and
calibration for a given `alpha` prior — rather than re-picked per batch.

## Install

```bash
git clone https://github.com/FabienChopin/heat-uq-pipeline.git
cd heat-uq-pipeline
uv sync
```

To train the surrogate on an NVIDIA GPU (CUDA-enabled `jaxlib`):

```bash
uv sync --extra cuda
```

## Usage

```python
import jax
from heatuq import compute_stable_dt, solve_heat_equation_2d

dx = dy = 1.0 / 100  # nx=ny=101 by default
dt = compute_stable_dt(alpha=0.01, dx=dx, dy=dy)

T = solve_heat_equation_2d(alpha=0.01, amplitude=5.0, x0=0.5, y0=0.5, sigma=0.05, t_end=0.5, dt=dt)

# Derivatives of the whole field w.r.t. the 5 physical parameters
# (jacfwd, not jacobian/jacrev: 5 inputs but nx*ny outputs):
jac = jax.jacfwd(solve_heat_equation_2d, argnums=(0, 1, 2, 3, 4))
dT_dalpha, dT_damplitude, dT_dx0, dT_dy0, dT_dsigma = jac(
    0.01, 5.0, 0.5, 0.5, 0.05, t_end=0.5, dt=dt
)
```

Sample parameters from a uniform prior:

```python
from heatuq import sample_uniform_prior

samples = sample_uniform_prior({"alpha": (0.005, 0.02), "sigma": (0.03, 0.08)}, n_samples=1000, seed=0)
samples["alpha"]  # 1D numpy array of length 1000
```

## Dataset

```bash
uv run python scripts/generate_dataset.py
```

Draws `N_SAMPLES` parameter sets from the uniform prior `BOUNDS` (constants at
the top of the script) and saves `data/dataset.npz`: `params` (n, 5), columns in
`PARAM_NAMES` order, and `fields` (n, ny, nx), the temperature at `t_end`, along
with the generation settings, including the exact step `dt` used and `n_steps`. The train/validation split is done at training time.

## MLP surrogate

```bash
uv run python scripts/train_mlp.py
```

Splits `data/dataset.npz` into train/validation (`VAL_FRACTION`), trains the
MLPs (parameters -> final field) listed in `CONFIGS` at the top of the script,
and saves each to `data/mlp/<name>.npz`. Training runs on the GPU when
available, with the whole dataset kept in GPU memory. Inputs are mapped onto
[-1, 1] from the prior bounds; fields have their per-pixel mean removed and are
divided by one global scale, and MSEs are reported in these normalized units.
Networks are compared with the JTS:

```
JTS = |MSE train - MSE val| + |MSE val|      (lower is better)
```

Load and evaluate a trained model:

```python
from heatuq.surrogate import load_model, predict

model = load_model("data/mlp/jts_1e-5.npz")
fields = predict(model, params)  # params (n, 5) in PARAM_NAMES order -> (n, ny, nx)
```

## Bayesian calibration

```bash
uv run python scripts/calibrate.py
```

Builds synthetic observations (solver field at `THETA_TRUE` on a grid of
sensors, plus Gaussian noise) and samples the posterior of the 5 parameters
with NUTS (NumPyro), once with the solver and once per MLP surrogate in
`SURROGATES`. With `POWER_REPARAM = True` (the default), NUTS samples the source
power `amplitude * sigma**2` instead of `amplitude` (same posterior, much easier
geometry) and saves the samples to `data/calibration_power.npz` and the marginals
to `data/calibration_power.png`; with `False`, to `data/calibration.*`.
The script ends by re-running `N_CHECK` posterior samples of each surrogate
through the solver and printing the surrogate error there, next to its JTS.

Figures:

```bash
uv run python scripts/plot_posterior_fields.py  # data/posterior_fields.png
uv run python scripts/plot_snapshots.py         # data/snapshots.png
```

`plot_posterior_fields.py` compares, for each surrogate, its field with the
solver's on samples of its own posterior (log scales, error in units of the
noise). `plot_snapshots.py` shows the temperature at `t = 0`, `t_end / 2` and
`t_end` for `THETA_TRUE`, with the source and a normalized cut through it.

### Results

On the synthetic case of `calibrate.py` (details in [docs/bilan.md](docs/bilan.md)):

| Forward model | JTS | Largest posterior-mean shift vs solver | NUTS time |
|---|---|---|---|
| solver | — | — | 736 s |
| `jts_1e-6` (4x1024) | 1.3e-6 | 0.07 std | 65 s |
| `2x128_seed0` | 5.9e-5 | 0.33 std | not recorded |
| `jts_1e-3` (2x128) | 1.4e-3 | 2.1 std | not recorded |

The `jts_1e-3` posterior is wrong although NUTS reports 0 divergences and
r_hat = 1.003, and its error at the sensors is only 0.31 x the noise: the error
is spatially coherent, and the data barely constrain `alpha`, `amplitude` and
`sigma` separately (one snapshot at `t_end`, diffusion length 0.08).

![Surrogate vs solver on posterior samples](docs/figures/posterior_fields.png)

## Roadmap

- The rest of the "professional" tooling (beyond the current solver checks), once the API has settled
- Surrogate of `T / amplitude` (the field is linear in `amplitude`)
- A more informative test case: sensor time series, or more diffusion
- Surrogate error in the likelihood; calibration repeated over several `THETA_TRUE` and noise draws
- Heterogeneous (spatially-varying) thermal conductivity

## License

[MIT](LICENSE)
