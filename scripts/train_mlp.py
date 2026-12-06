"""Train one MLP surrogate on data/dataset.npz and save it to data/mlp.npz."""

import os
from pathlib import Path

# Under WSL2, JAX's default up-front reservation of 75% of the GPU memory fails
# (noisily) and is retried; allocate on demand instead.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np

from heatuq.surrogate import save_model, train_mlp

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TEST_FRACTION = 0.2
SPLIT_SEED = 0
HIDDEN_SIZES = (256, 256, 256)
LEARNING_RATE = 1e-3
N_EPOCHS = 300
BATCH_SIZE = 128
SEED = 0


def main():
    print("devices:", jax.devices())
    data = np.load(DATA_DIR / "dataset.npz")
    params, fields = data["params"], data["fields"]

    perm = np.random.default_rng(SPLIT_SEED).permutation(len(params))
    n_test = int(TEST_FRACTION * len(params))
    test, train = perm[:n_test], perm[n_test:]

    model, history = train_mlp(
        params[train], fields[train], params[test], fields[test], data["bounds"],
        hidden_sizes=HIDDEN_SIZES, learning_rate=LEARNING_RATE,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, seed=SEED,
    )
    out = DATA_DIR / "mlp.npz"
    save_model(
        out, model,
        hidden_sizes=HIDDEN_SIZES, learning_rate=LEARNING_RATE, n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE, seed=SEED, test_fraction=TEST_FRACTION, split_seed=SPLIT_SEED,
        **{k: np.array(v) for k, v in history.items()},
    )
    print(f"jts {history['jts'][-1]:.3e} -> {out}")


if __name__ == "__main__":
    main()
