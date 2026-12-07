"""Temperature at t = 0, t_end/2 and t_end for THETA_TRUE, linear and log scale.

Also shows the source and a normalized cut through the source centre, next to
the width sqrt(sigma**2 + 2 * alpha * t_end). Saves data/snapshots.png.
"""

import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np

from heatuq import solve_heat_equation_2d

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
THETA_TRUE = np.array([0.012, 6.0, 0.45, 0.55, 0.05])  # PARAM_NAMES order, as in calibrate.py
SENSOR_STEP = 10  # as in calibrate.py
T_FLOOR = 1e-5  # log color scale starts here


def main():
    data = np.load(DATA_DIR / "dataset.npz")
    nx, ny, t_end, dt = int(data["nx"]), int(data["ny"]), float(data["t_end"]), float(data["dt_max"])
    alpha, amp, x0, y0, sig = THETA_TRUE
    idx = np.arange(SENSOR_STEP, nx - 1, SENSOR_STEP)
    rows, cols = (a.ravel() for a in np.meshgrid(idx, idx, indexing="ij"))

    times = [0.0, t_end / 2, t_end]
    fields = [np.zeros((ny, nx)) if t == 0 else
              np.asarray(solve_heat_equation_2d(*THETA_TRUE, nx=nx, ny=ny, t_end=t, dt=dt)) for t in times]
    x, y = np.linspace(0, 1, nx), np.linspace(0, 1, ny)
    xx, yy = np.meshgrid(x, y)
    src = amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sig**2))
    vmax = fields[-1].max()

    fig, ax = plt.subplots(2, 4, figsize=(17, 8.5), layout="constrained")
    for j, (t, f) in enumerate(zip(times, fields)):
        for i, scale in enumerate([dict(vmin=0, vmax=vmax), dict(norm=LogNorm(T_FLOOR, vmax))]):
            im = ax[i, j].imshow(np.clip(f, T_FLOOR, None) if i else f, origin="lower", extent=(0, 1, 0, 1),
                                 cmap="inferno", **scale)
            ax[i, j].plot(cols / (nx - 1), rows / (ny - 1), "w.", ms=2, alpha=0.6)
            ax[i, j].set_title(f"T(t = {t:g})" + (" — log" if i else ""))
            fig.colorbar(im, ax=ax[i, j], shrink=0.8)
    im = ax[0, 3].imshow(src, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    fig.colorbar(im, ax=ax[0, 3], shrink=0.8)
    ax[0, 3].set_title("Source S(x, y)")

    iy = int(round(y0 * (ny - 1)))
    for t, f in zip(times[1:], fields[1:]):
        ax[1, 3].plot(x, f[iy] / f[iy].max(), label=f"T(t={t:g}) / max")
    ax[1, 3].plot(x, src[iy] / src[iy].max(), "k--", label="S / max")
    w = np.sqrt(sig**2 + 2 * alpha * t_end)
    ax[1, 3].axvspan(x0 - w, x0 + w, color="0.85", label=f"±√(σ²+2αt) = ±{w:.2f}")
    for c in np.unique(cols):
        ax[1, 3].axvline(c / (nx - 1), color="0.6", lw=0.5)
    ax[1, 3].set_title(f"Coupe y = {y0:g} (traits : colonnes de capteurs)")
    ax[1, 3].legend(fontsize=8)
    ax[1, 3].set_xlabel("x")
    fig.suptitle(f"θ_true : α={alpha:g}, A={amp:g}, x0={x0:g}, y0={y0:g}, σ={sig:g}  —  "
                 f"√(α t_end) = {np.sqrt(alpha * t_end):.3f}, temps de diffusion du domaine "
                 f"1/(2π²α) ≈ {1 / (2 * np.pi**2 * alpha):.1f}")
    out = DATA_DIR / "snapshots.png"
    fig.savefig(out, dpi=110)
    print(f"sensors with T > 0.01 at t_end: {int((fields[-1][rows, cols] > 0.01).sum())} / {len(rows)}")
    print("saved", out)


if __name__ == "__main__":
    main()
