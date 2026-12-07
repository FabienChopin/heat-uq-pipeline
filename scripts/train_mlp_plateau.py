"""Train one MLP architecture for several seeds until the JTS stops improving.

Seeds run one after the other (one 2x128 already saturates the GPU). The
learning rate is halved when MSE train stalls; each seed is saved to
data/mlp/<NAME>_seed<seed>.npz with its best-JTS weights.
"""

import os
from pathlib import Path

# Under WSL2, JAX's default up-front reservation of 75% of the GPU memory fails
# (noisily) and is retried; allocate on demand instead.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np

from heatuq.surrogate import save_model, train_mlp_plateau

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEST_FRACTION = 0.2
SPLIT_SEED = 0
NAME = "2x128"
HIDDEN_SIZES = (128, 128)
SEEDS = (0, 1, 2, 3, 4)
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
LR_PATIENCE = 1000  # epochs without MSE train improvement before halving the lr
STOP_PATIENCE = 3000  # epochs without JTS improvement before stopping


def main():
    print("devices:", jax.devices(), flush=True)
    data = np.load(DATA_DIR / "dataset.npz")
    params, bounds = data["params"], data["bounds"]
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(params))
    n_test = int(TEST_FRACTION * len(params))
    test, train = perm[:n_test], perm[n_test:]
    fields = data["fields"]
    p_train, f_train, p_test, f_test = params[train], fields[train], params[test], fields[test]
    del fields

    out_dir = DATA_DIR / "mlp"
    out_dir.mkdir(exist_ok=True)
    summary = []
    for seed in SEEDS:
        print(f"--- {NAME} seed {seed}", flush=True)
        model, h = train_mlp_plateau(
            p_train, f_train, p_test, f_test, bounds,
            hidden_sizes=HIDDEN_SIZES, seed=seed, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
            lr_patience=LR_PATIENCE, stop_patience=STOP_PATIENCE,
        )
        save_model(
            out_dir / f"{NAME}_seed{seed}.npz", model,
            hidden_sizes=HIDDEN_SIZES, seed=seed, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
            lr_patience=LR_PATIENCE, stop_patience=STOP_PATIENCE,
            test_fraction=TEST_FRACTION, split_seed=SPLIT_SEED,
            **{k: np.array(v) for k, v in h.items()},
        )
        best = int(np.argmin(h["jts"]))
        summary.append((seed, h["mse_train"][best], h["mse_test"][best], h["jts"][best], h["epoch"][best], h["epoch"][-1]))

    print(f"\n{'seed':>4s} {'mse_train':>10s} {'mse_val':>10s} {'jts':>10s} {'best ep':>8s} {'stop ep':>8s}")
    for seed, m_train, m_val, j, e_best, e_stop in summary:
        print(f"{seed:4d} {m_train:10.2e} {m_val:10.2e} {j:10.2e} {e_best:8.0f} {e_stop:8.0f}")

if __name__ == "__main__":
    main()
