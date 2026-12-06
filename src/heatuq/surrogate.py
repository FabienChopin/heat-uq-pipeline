"""MLP surrogate of the solver: physical parameters (5,) -> final field (ny, nx)."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax


def init_mlp(key, layer_sizes):
    """List of (W, b) for a fully-connected net with the given layer sizes."""
    weights = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for k, n_in, n_out in zip(keys, layer_sizes[:-1], layer_sizes[1:]):
        W = jax.random.normal(k, (n_in, n_out)) * jnp.sqrt(2.0 / n_in)
        weights.append((W, jnp.zeros(n_out)))
    return weights


def mlp_apply(weights, x):
    for W, b in weights[:-1]:
        x = jax.nn.silu(x @ W + b)
    W, b = weights[-1]
    return x @ W + b


def predict(model, params):
    """Fields (n, ny, nx) predicted by a trained `model` for `params` (n, 5)."""
    x = scale_inputs(jnp.asarray(params, jnp.float32), model["bounds"])
    y = mlp_apply(model["weights"], x) * model["y_scale"] + model["y_mean"]
    return y.reshape(-1, *model["field_shape"])


def scale_inputs(params, bounds):
    """Map params from the prior box `bounds` (5, 2) onto [-1, 1]."""
    low, high = bounds[:, 0], bounds[:, 1]
    return 2 * (params - low) / (high - low) - 1


def jts(mse_train, mse_test):
    """Selection criterion |MSE train - MSE test| + |MSE test| (lower is better)."""
    return abs(mse_train - mse_test) + abs(mse_test)


def train_mlp(
    params_train,
    fields_train,
    params_test,
    fields_test,
    bounds,
    *,
    hidden_sizes,
    learning_rate,
    n_epochs,
    batch_size,
    seed,
    eval_every=10,
):
    """Train an MLP with Adam (cosine-decayed learning rate) on the GPU.

    Inputs are mapped from the prior box `bounds` (5, 2) onto [-1, 1], fields
    have their per-pixel mean removed and are divided by one global scale `y_scale`.
    The reported MSEs are in these normalized units (x y_scale**2 for temperature).
    Returns `model` (a dict to pass to `predict`) and `history`, a dict of
    per-evaluation lists `epoch`, `mse_train`, `mse_test`, `jts`.
    """
    field_shape = fields_train.shape[1:]
    bounds = jnp.asarray(bounds, jnp.float32)

    # The whole dataset is moved to the GPU once and normalized there.
    x_train = scale_inputs(jnp.asarray(params_train, jnp.float32), bounds)
    x_test = scale_inputs(jnp.asarray(params_test, jnp.float32), bounds)
    y_train = jnp.asarray(fields_train, jnp.float32).reshape(len(fields_train), -1)
    y_test = jnp.asarray(fields_test, jnp.float32).reshape(len(fields_test), -1)
    y_mean = y_train.mean(0)
    y_scale = float(jnp.sqrt(jnp.mean((y_train - y_mean) ** 2)))
    y_train = (y_train - y_mean) / y_scale
    y_test = (y_test - y_mean) / y_scale

    n_batches = len(x_train) // batch_size
    schedule = optax.cosine_decay_schedule(learning_rate, n_epochs * n_batches)
    optimizer = optax.adam(schedule)

    key_init, key_shuffle = jax.random.split(jax.random.key(seed))
    weights = init_mlp(key_init, [x_train.shape[1], *hidden_sizes, y_train.shape[1]])
    opt_state = optimizer.init(weights)

    def loss_fn(w, x, y):
        return jnp.mean((mlp_apply(w, x) - y) ** 2)

    @jax.jit
    def run_epoch(weights, opt_state, key):
        perm = jax.random.permutation(key, len(x_train))[: n_batches * batch_size]

        def step(carry, idx):
            w, s = carry
            loss, grads = jax.value_and_grad(loss_fn)(w, x_train[idx], y_train[idx])
            updates, s = optimizer.update(grads, s, w)
            return (optax.apply_updates(w, updates), s), loss

        (weights, opt_state), _ = jax.lax.scan(step, (weights, opt_state), perm.reshape(n_batches, batch_size))
        return weights, opt_state

    @jax.jit
    def mse(weights, x, y):
        # Chunked so the predictions never need to fit in memory all at once.
        n = len(x) // batch_size * batch_size
        chunks = (x[:n].reshape(-1, batch_size, x.shape[1]), y[:n].reshape(-1, batch_size, y.shape[1]))
        sq = jax.lax.map(lambda c: jnp.sum((mlp_apply(weights, c[0]) - c[1]) ** 2), chunks)
        sq_rest = jnp.sum((mlp_apply(weights, x[n:]) - y[n:]) ** 2)
        return (sq.sum() + sq_rest) / y.size

    history = {"epoch": [], "mse_train": [], "mse_test": [], "jts": []}
    start = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        weights, opt_state = run_epoch(weights, opt_state, jax.random.fold_in(key_shuffle, epoch))
        if epoch % eval_every == 0 or epoch == n_epochs:
            m_train, m_test = float(mse(weights, x_train, y_train)), float(mse(weights, x_test, y_test))
            for k, v in zip(history, (epoch, m_train, m_test, jts(m_train, m_test))):
                history[k].append(v)
            print(f"epoch {epoch:5d}  mse_train {m_train:.3e}  mse_test {m_test:.3e}  jts {history['jts'][-1]:.3e}  ({time.perf_counter() - start:.0f} s)")

    model = {
        "weights": weights,
        "bounds": bounds,
        "y_mean": y_mean,
        "y_scale": float(y_scale),
        "field_shape": tuple(field_shape),
    }
    return model, history


def save_model(path, model, **extra):
    """Save a trained model (plus any extra arrays/values) to an .npz file."""
    arrays = {f"W{i}": np.asarray(W) for i, (W, _) in enumerate(model["weights"])}
    arrays |= {f"b{i}": np.asarray(b) for i, (_, b) in enumerate(model["weights"])}
    np.savez(
        path,
        **arrays,
        bounds=model["bounds"], y_mean=model["y_mean"],
        y_scale=model["y_scale"], field_shape=model["field_shape"],
        **extra,
    )


def load_model(path):
    d = np.load(path)
    n_layers = sum(k.startswith("W") for k in d.files)
    return {
        "weights": [(jnp.asarray(d[f"W{i}"]), jnp.asarray(d[f"b{i}"])) for i in range(n_layers)],
        "bounds": jnp.asarray(d["bounds"]),
        "y_mean": jnp.asarray(d["y_mean"]),
        "y_scale": float(d["y_scale"]),
        "field_shape": tuple(d["field_shape"]),
    }
