"""Temperature fields NN vs solver on posterior samples, one row per surrogate.

For each surrogate, N_DRAWS samples of its own posterior (data/calibration_power.npz)
go through the surrogate and the solver; the row shows the sample of median error.
Saves data/posterior_fields.png.
"""

import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np

from heatuq import solve_heat_equation_2d
from heatuq.surrogate import load_model, predict

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SURROGATES = ("jts_1e-6", "2x128_seed0", "jts_1e-3")  # files in data/mlp/
N_DRAWS = 200
SEED = 0
ERR_RANGE = (1e-4, 1e1)  # |error| / noise, shared log color scale for all rows
T_FLOOR = 1e-5  # log color scale of the temperature starts here (lower values, negatives included, clipped)


def main():
    data = np.load(DATA_DIR / "dataset.npz")
    nx, ny, t_end, dt = int(data["nx"]), int(data["ny"]), float(data["t_end"]), float(data["dt_max"])
    post = np.load(DATA_DIR / "calibration_power.npz")
    noise, rows, cols = float(post["noise_std"]), post["rows"], post["cols"]
    solve = jax.jit(jax.vmap(lambda th: solve_heat_equation_2d(*th, nx=nx, ny=ny, t_end=t_end, dt=dt)))
    rng = np.random.default_rng(SEED)

    fig, axes = plt.subplots(len(SURROGATES), 3, figsize=(13, 4 * len(SURROGATES)), layout="constrained")
    for row, name in zip(axes, SURROGATES):
        model = load_model(DATA_DIR / "mlp" / f"{name}.npz")
        jts = np.load(DATA_DIR / "mlp" / f"{name}.npz")["jts"].min()
        theta = post[name][rng.choice(len(post[name]), N_DRAWS, replace=False)]
        nn = np.asarray(predict(model, theta))
        ref = np.concatenate([np.asarray(solve(c.astype(np.float32))) for c in np.array_split(theta, 4)])
        err = nn - ref
        rmse_sensors = np.sqrt(np.mean(err[:, rows, cols] ** 2, axis=1)) / noise
        k = np.argsort(rmse_sensors)[N_DRAWS // 2]
        print(f"{name}: sensor RMSE / noise over {N_DRAWS} posterior draws: median {np.median(rmse_sensors):.3f}, "
              f"max {rmse_sensors.max():.3f}; field max |err| / noise {np.abs(err).max() / noise:.3f}", flush=True)

        vmax = max(ref[k].max(), nn[k].max())
        t_norm = LogNorm(T_FLOOR, vmax)
        print(f"  drawn sample: {np.mean(nn[k] < T_FLOOR):.1%} MLP pixels below T_FLOOR "
              f"({np.mean(nn[k] < 0):.1%} negative), solver {np.mean(ref[k] < T_FLOOR):.1%}", flush=True)
        e = np.clip(np.abs(err[k]) / noise, *ERR_RANGE)
        panels = [(np.clip(ref[k], T_FLOOR, None), "Solveur", "inferno", dict(norm=t_norm), "T"),
                  (np.clip(nn[k], T_FLOOR, None), f"MLP {name}", "inferno", dict(norm=t_norm), "T"),
                  (e, "|MLP − solveur|", "viridis", dict(norm=LogNorm(*ERR_RANGE)), "|erreur| / σ bruit")]
        for ax, (field, title, cmap, scale, label) in zip(row, panels):
            im = ax.imshow(field, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, **scale)
            ax.plot(cols / (nx - 1), rows / (ny - 1), "k.", ms=2, alpha=0.5)
            ax.set_title(title)
            ax.set_xticks([]), ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.85, label=label)
        row[0].set_ylabel(f"JTS {jts:.1e}\nRMSE capteurs/σ : méd. {np.median(rmse_sensors):.2f}, "
                          f"max {rmse_sensors.max():.2f}", fontsize=10)

    fig.suptitle(f"Champ final sur un échantillon de chaque posterior (erreur médiane parmi {N_DRAWS} tirages)\n"
                 f"points : 81 capteurs, σ bruit = {noise}")
    out = DATA_DIR / "posterior_fields.png"
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()
