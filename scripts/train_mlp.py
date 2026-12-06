"""Train the MLP surrogates of CONFIGS on data/dataset.npz, save each to data/mlp/<name>.npz."""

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
SEED = 0
BATCH_SIZE = 128

# One network per target JTS (normalized units).
CONFIGS = {
    "jts_1e-3": dict(hidden_sizes=(128, 128), learning_rate=1e-3, n_epochs=200),
    "jts_1e-4": dict(hidden_sizes=(256, 256, 256), learning_rate=1e-3, n_epochs=350),
    "jts_1e-5": dict(hidden_sizes=(512, 512, 512), learning_rate=1e-3, n_epochs=800),
    "jts_1e-6": dict(hidden_sizes=(1024, 1024, 1024, 1024), learning_rate=5e-4, n_epochs=4000),
}


def main():
    print("devices:", jax.devices())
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
    for name, cfg in CONFIGS.items():
        print(f"--- {name}: {cfg}")
        n_epochs = cfg["n_epochs"]
        model, history = train_mlp(
            p_train, f_train, p_test, f_test, bounds,
            batch_size=BATCH_SIZE, seed=SEED, eval_every=max(10, n_epochs // 20), **cfg,
        )
        save_model(
            out_dir / f"{name}.npz", model, **cfg,
            batch_size=BATCH_SIZE, seed=SEED, test_fraction=TEST_FRACTION, split_seed=SPLIT_SEED,
            **{k: np.array(v) for k, v in history.items()},
        )
        summary.append((name, history["mse_train"][-1], history["mse_test"][-1], history["jts"][-1]))

    print(f"\n{'name':10s} {'mse_train':>10s} {'mse_val':>10s} {'jts':>10s}")
    for name, m_train, m_val, j in summary:
        print(f"{name:10s} {m_train:10.2e} {m_val:10.2e} {j:10.2e}")


if __name__ == "__main__":
    main()
