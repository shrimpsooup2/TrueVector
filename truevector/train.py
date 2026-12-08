"""Train FlickNet (MLP, numpy + Adam) on synthetic movements and export to ONNX.

Dev-only: ``python -m truevector train-model``. The exported model ships in truevector/models.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import synth
from .flicknet import MODEL_PATH

HIDDEN = (128, 64)


def _init(rng, sizes):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params.append([rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)])
    return params


def _forward(params, x):
    acts = [x]
    for i, (w, b) in enumerate(params):
        x = x @ w + b
        if i < len(params) - 1:
            x = np.maximum(x, 0)
        acts.append(x)
    return acts


def _huber_grad(r, delta=0.05):
    return np.where(np.abs(r) <= delta, r, delta * np.sign(r))


def train(n_train=120_000, n_val=10_000, epochs=40, seed=7, out: Path = MODEL_PATH, log=print):
    t0 = time.time()
    log(f"generating {n_train + n_val} synthetic movements...")
    X, Y, _ = synth.dataset(n_train, seed)
    Xv, Yv, Hv = synth.dataset(n_val, seed + 1)
    log(f"  done in {time.time() - t0:.0f}s")

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn, Xvn = (X - mu) / sd, (Xv - mu) / sd
    rng = np.random.default_rng(seed)
    params = _init(rng, (X.shape[1], *HIDDEN, 2))
    m = [[np.zeros_like(p) for p in layer] for layer in params]
    v = [[np.zeros_like(p) for p in layer] for layer in params]
    step, lr, b1, b2 = 0, 2e-3, 0.9, 0.999
    bs = 512
    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(len(Xn))
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            acts = _forward(params, Xn[idx])
            g = _huber_grad(acts[-1] - Y[idx]) / len(idx)
            step += 1
            for li in range(len(params) - 1, -1, -1):
                w, _ = params[li]
                gw, gb = acts[li].T @ g, g.sum(0)
                if li > 0:
                    g = (g @ w.T) * (acts[li] > 0)
                for pi, grad in enumerate((gw, gb)):
                    m[li][pi] = b1 * m[li][pi] + (1 - b1) * grad
                    v[li][pi] = b2 * v[li][pi] + (1 - b2) * grad * grad
                    mh = m[li][pi] / (1 - b1 ** step)
                    vh = v[li][pi] / (1 - b2 ** step)
                    params[li][pi] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)
        pv = _forward(params, Xvn)[-1]
        log(f"epoch {ep + 1:2d}/{epochs}  val MAE gain {np.abs(pv[:, 0] - Yv[:, 0]).mean():.4f}  "
            f"perp {np.abs(pv[:, 1] - Yv[:, 1]).mean():.4f}")

    log(f"heuristic baseline MAE gain {np.abs(Hv[:, 0] - Yv[:, 0]).mean():.4f}  "
        f"perp {np.abs(Hv[:, 1] - Yv[:, 1]).mean():.4f}")

    # fold input standardization into the first layer
    w0, b0 = params[0]
    params[0] = [(w0 / sd[:, None]).astype(np.float32), (b0 - (mu / sd) @ w0).astype(np.float32)]
    export(params, out)
    log(f"wrote {out}")
    return params


def export(params, out: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    nodes, inits = [], []
    cur = "x"
    for i, (w, b) in enumerate(params):
        inits += [helper.make_tensor(f"W{i}", TensorProto.FLOAT, w.shape, w.ravel()),
                  helper.make_tensor(f"B{i}", TensorProto.FLOAT, b.shape, b.ravel())]
        nxt = "y" if i == len(params) - 1 else f"h{i}"
        nodes.append(helper.make_node("Gemm", [cur, f"W{i}", f"B{i}"], [nxt if i == len(params) - 1 else f"g{i}"]))
        if i < len(params) - 1:
            nodes.append(helper.make_node("Relu", [f"g{i}"], [nxt]))
        cur = nxt
    graph = helper.make_graph(
        nodes, "flicknet",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", params[0][0].shape[0]])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 2])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="truevector")
    model.ir_version = 8
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
