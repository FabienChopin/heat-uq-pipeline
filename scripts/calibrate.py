"""NUTS calibration on synthetic data, with the solver and with MLP surrogates.

Observations: the solver field at THETA_TRUE on a grid of sensors, plus
Gaussian noise. Saves posterior samples and marginals to data/<OUT_NAME>.npz and .png.
"""

import os
from pathlib import Path
import time

# Under WSL2, JAX's default up-front reservation of 75% of the GPU memory fails
# (noisily) and is retried; allocate on demand instead.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import matplotlib.pyplot as plt
import numpy as np

from heatuq import PARAM_NAMES, solve_heat_equation_2d
from heatuq.calibration import calibrate_nuts, solver_forward, surrogate_forward
from heatuq.surrogate import load_model, predict

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
THETA_TRUE = np.array([0.012, 6.0, 0.45, 0.55, 0.05])  # PARAM_NAMES order
SENSOR_STEP = 10  # one sensor every 10 grid points: 9 x 9 interior sensors
NOISE_STD = 0.01
SURROGATES = ("jts_1e-6", "2x128_seed0", "jts_1e-3")  # files in data/mlp/
N_WARMUP, N_SAMPLES, N_CHAINS = 500, 1000, 4
SEED = 0
N_CHECK = 200  # posterior samples re-run through the solver for each surrogate
POWER_REPARAM = True  # NUTS samples amplitude * sigma**2 instead of amplitude
OUT_NAME = "calibration_power" if POWER_REPARAM else "calibration"


def main():
    print("devices:", jax.devices(), flush=True)
    data = np.load(DATA_DIR / "dataset.npz")
    bounds = data["bounds"]
    nx, ny, t_end, dt = int(data["nx"]), int(data["ny"]), float(data["t_end"]), float(data["dt_max"])

    idx = np.arange(SENSOR_STEP, nx - 1, SENSOR_STEP)
    rows, cols = (a.ravel() for a in np.meshgrid(idx, idx, indexing="ij"))
    sensors = (rows, cols)

    solver = solver_forward(sensors, nx=nx, ny=ny, t_end=t_end, dt=dt)
    clean = np.asarray(jax.jit(solver)(THETA_TRUE))
    obs = clean + NOISE_STD * np.random.default_rng(SEED).standard_normal(clean.shape)
    print(f"{len(obs)} sensors, max signal {clean.max():.3f}, noise std {NOISE_STD}", flush=True)

    forwards, models = {"solver": solver}, {}
    for name in SURROGATES:
        model = models[name] = load_model(DATA_DIR / "mlp" / f"{name}.npz")
        forward = surrogate_forward(model, sensors)
        rmse = np.sqrt(np.mean((np.asarray(forward(THETA_TRUE)) - clean) ** 2))
        print(f"{name}: surrogate RMSE at theta_true on sensors {rmse:.2e} ({rmse / NOISE_STD:.2f} x noise)", flush=True)
        forwards[name] = forward

    results = {}
    for name, forward in forwards.items():
        start = time.perf_counter()
        mcmc = calibrate_nuts(forward, obs, NOISE_STD, bounds, n_warmup=N_WARMUP, n_samples=N_SAMPLES,
                              n_chains=N_CHAINS, seed=SEED, power_reparam=POWER_REPARAM)
        elapsed = time.perf_counter() - start
        samples = np.asarray(mcmc.get_samples()["theta"])
        n_div = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
        r_hat = np.asarray(numpyro_r_hat(mcmc))
        results[name] = samples
        print(f"\n=== {name}: {elapsed:.0f} s, {n_div} divergences, max r_hat {r_hat.max():.3f}", flush=True)
        print(f"{'param':10s} {'true':>10s} {'mean':>10s} {'std':>10s} {'(mean-true)/std':>16s}")
        for i, p in enumerate(PARAM_NAMES):
            m, s = samples[:, i].mean(), samples[:, i].std()
            print(f"{p:10s} {THETA_TRUE[i]:10.4g} {m:10.4g} {s:10.3g} {(m - THETA_TRUE[i]) / s:16.2f}")

    np.savez(DATA_DIR / f"{OUT_NAME}.npz", theta_true=THETA_TRUE, observations=obs, noise_std=NOISE_STD,
             rows=rows, cols=cols, param_names=np.array(PARAM_NAMES), **results)
    plot_marginals(results, DATA_DIR / f"{OUT_NAME}.png")
    posterior_check(results, models, sensors, nx=nx, ny=ny, t_end=t_end, dt=dt)


def posterior_check(results, models, sensors, *, nx, ny, t_end, dt):
    """Error of each surrogate on its own posterior samples, against the solver."""
    rows, cols = sensors
    solve = jax.jit(jax.vmap(lambda th: solve_heat_equation_2d(*th, nx=nx, ny=ny, t_end=t_end, dt=dt)))
    rng = np.random.default_rng(SEED)
    print(f"\nSurrogate error on {N_CHECK} posterior samples (MSE in the normalized units of the JTS)")
    print(f"{'surrogate':12s} {'jts':>9s} {'mse_val':>9s} {'mse_post':>9s} {'post/val':>8s} "
          f"{'rmse/noise':>10s} {'max/noise':>9s} {'shift/std':>9s}")
    for name, model in models.items():
        train = np.load(DATA_DIR / "mlp" / f"{name}.npz")
        best = int(np.argmin(train["jts"]))
        theta = results[name][rng.choice(len(results[name]), N_CHECK, replace=False)]
        err = np.asarray(predict(model, theta)) - np.concatenate(
            [np.asarray(solve(chunk.astype(np.float32))) for chunk in np.array_split(theta, 4)]
        )
        mse_post = np.mean(err**2) / model["y_scale"] ** 2
        err_sensors = err[:, rows, cols]
        # Largest shift of a posterior mean from the solver's, in solver posterior std.
        shift = np.max(np.abs(results[name].mean(0) - results["solver"].mean(0)) / results["solver"].std(0))
        print(f"{name:12s} {train['jts'][best]:9.2e} {train['mse_test'][best]:9.2e} {mse_post:9.2e} "
              f"{mse_post / train['mse_test'][best]:8.2f} {np.sqrt(np.mean(err_sensors**2)) / NOISE_STD:10.3f} "
              f"{np.abs(err_sensors).max() / NOISE_STD:9.3f} {shift:9.2f}", flush=True)


def numpyro_r_hat(mcmc):
    from numpyro.diagnostics import split_gelman_rubin

    return split_gelman_rubin(np.asarray(mcmc.get_samples(group_by_chain=True)["theta"]))


def plot_marginals(results, path):
    fig, axes = plt.subplots(1, len(PARAM_NAMES), figsize=(4 * len(PARAM_NAMES), 3.5))
    for i, (ax, p) in enumerate(zip(axes, PARAM_NAMES)):
        for name, samples in results.items():
            ax.hist(samples[:, i], bins=50, density=True, histtype="step", lw=1.5, label=name)
        ax.axvline(THETA_TRUE[i], color="k", ls="--", lw=1)
        ax.set_title(p)
        ax.set_yticks([])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
