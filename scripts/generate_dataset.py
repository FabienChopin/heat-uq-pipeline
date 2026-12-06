"""Generate the Monte Carlo dataset and save it to data/dataset.npz."""

from pathlib import Path
import time

import numpy as np

from heatuq import PARAM_NAMES, compute_stable_dt, compute_time_steps, generate_dataset

# Uniform prior bounds. The source centre stays >= 0.3 from the walls.
BOUNDS = {
    "alpha": (0.005, 0.02),
    "amplitude": (1.0, 10.0),
    "x0": (0.3, 0.7),
    "y0": (0.3, 0.7),
    "sigma": (0.03, 0.08),
}
N_SAMPLES = 20_000
SEED = 0
NX = NY = 101
T_END = 0.5
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "dataset.npz"

# Fixed once for the whole study, from the largest alpha of the prior. The
# solver uses equal steps of DT (<= DT_MAX) landing exactly on T_END.
DT_MAX = compute_stable_dt(BOUNDS["alpha"][1], dx=1.0 / (NX - 1), dy=1.0 / (NY - 1))
N_STEPS, DT = compute_time_steps(T_END, DT_MAX)


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    print(f"dt={DT!r} (max {DT_MAX:.6g}), n_steps={N_STEPS}, {N_SAMPLES} samples")
    start = time.perf_counter()
    params, fields = generate_dataset(BOUNDS, N_SAMPLES, SEED, nx=NX, ny=NY, t_end=T_END, dt=DT_MAX)
    np.savez_compressed(
        OUT_PATH,
        params=params,
        fields=fields,
        param_names=np.array(PARAM_NAMES),
        bounds=np.array([BOUNDS[p] for p in PARAM_NAMES]),
        nx=NX, ny=NY, t_end=T_END, dt=DT, dt_max=DT_MAX, n_steps=N_STEPS, seed=SEED,
    )
    print(f"{fields.shape} in {time.perf_counter() - start:.1f} s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
