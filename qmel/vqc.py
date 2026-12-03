"""
Variational Quantum Classifier (VQC) = [feature map Phi(x, theta_emb)] -> [variational block U(w)] -> <Z_0>

Model output (Q-FLAIR paper, Eq. 3):   m(x) = <0| Phi^dag U(w)^dag  Z_0  U(w) Phi |0>  in [-1, 1]
Prediction:                            y_hat = sign(m(x) + b)
Loss (negative log-likelihood, Q-FLAIR Eq. 5):   l = -log(0.5 + y * (m(x)+b) / 2)

Embedding modes (this is THE experimental variable of the study):
    "random_frozen"  : embedding parameters random and frozen   -> classic "fixed feature map" VQC
    "end2end"        : embedding + variational trained together on the classification loss
    "qmel_frozen"    : embedding pre-trained with QMeL (Hilbert-Schmidt cost) then frozen
    "qmel_finetune"  : QMeL pre-training, then everything fine-tuned on the classification loss

All modes share the same circuit, the same # of qubits and layers, so differences come
from HOW the embedding parameters were obtained, not from model capacity.
"""
from __future__ import annotations

import copy

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp

from .embedding import EmbeddingConfig, embedding_ops, init_embedding_params, project

MODES = ("random_frozen", "end2end", "qmel_frozen", "qmel_finetune")


class VQC:
    def __init__(self, cfg: EmbeddingConfig, n_var_layers: int = 2, mode: str = "random_frozen",
                 emb_params: dict | None = None, seed: int = 0, lr: float = 0.02):
        assert mode in MODES, mode
        self.cfg, self.mode, self.seed, self.lr = cfg, mode, seed, lr
        rng = onp.random.default_rng(seed + 1000)

        if mode.startswith("qmel"):
            assert emb_params is not None, "qmel_* modes need emb_params from a trained QMeLEmbedding"
            self.emb = {k: pnp.array(onp.asarray(v), requires_grad=True) for k, v in copy.deepcopy(emb_params).items()}
        else:
            self.emb = init_embedding_params(cfg, seed)
        self.train_emb = mode in ("end2end", "qmel_finetune")

        shape = qml.StronglyEntanglingLayers.shape(n_layers=n_var_layers, n_wires=cfg.n_qubits)
        self.w = pnp.array(rng.normal(0, 0.1, shape), requires_grad=True)
        self.b = pnp.array(0.0, requires_grad=True)

        dev = qml.device("default.qubit", wires=cfg.n_qubits)

        @qml.qnode(dev, interface="autograd")
        def circuit(x_q, theta, w):
            embedding_ops(x_q, theta, cfg)
            qml.StronglyEntanglingLayers(w, wires=range(cfg.n_qubits))
            return qml.expval(qml.PauliZ(0))

        self._circuit = circuit
        self.history = []

    # number of parameters actually trained (report this! Kim & Bekiranov: keep << #train samples)
    def n_trainable(self):
        n = self.w.size + 1
        if self.train_emb:
            n += sum(v.size for v in self.emb.values())
        return int(n)

    def _forward(self, emb, w, b, X):
        return self._circuit(project(emb, X, self.cfg), emb["theta"], w) + b

    @staticmethod
    def _nll(m, y):
        p = pnp.clip(0.5 + y * m / 2, 1e-6, 1.0)
        return -pnp.mean(pnp.log(p))

    def fit(self, X, y, steps: int = 300, batch_size: int = 32, X_val=None, y_val=None,
            log_every: int = 25, verbose: bool = True):
        rng = onp.random.default_rng(self.seed)
        opt = qml.AdamOptimizer(stepsize=self.lr)
        emb_keys = list(self.emb.keys())
        for step in range(steps + 1):
            if step % log_every == 0:
                rec = {"step": step, "train_acc": float((self.predict(X[:1000]) == y[:1000]).mean())}
                if X_val is not None:
                    rec["val_acc"] = float((self.predict(X_val) == y_val).mean())
                self.history.append(rec)
                if verbose:
                    print(f"[VQC:{self.mode}] step {step:4d}  " + "  ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "step"))
            if step == steps:
                break
            idx = rng.choice(len(X), batch_size, replace=False)
            Xb = pnp.array(X[idx], requires_grad=False)
            yb = pnp.array(y[idx], requires_grad=False)

            if self.train_emb:
                def f(w, b, *emb_vals):
                    return self._nll(self._forward(dict(zip(emb_keys, emb_vals)), w, b, Xb), yb)
                out = opt.step(f, self.w, self.b, *[self.emb[k] for k in emb_keys])
                self.w, self.b = out[0], out[1]
                self.emb = dict(zip(emb_keys, out[2:]))
            else:
                frozen = {k: pnp.array(onp.asarray(v), requires_grad=False) for k, v in self.emb.items()}

                def f(w, b):
                    return self._nll(self._forward(frozen, w, b, Xb), yb)
                self.w, self.b = opt.step(f, self.w, self.b)
        return self

    def decision_function(self, X, chunk: int = 512):
        emb = {k: pnp.array(onp.asarray(v), requires_grad=False) for k, v in self.emb.items()}
        out = [onp.asarray(self._forward(emb, self.w, self.b, pnp.array(X[i:i + chunk], requires_grad=False)))
               for i in range(0, len(X), chunk)]
        return onp.concatenate(out)

    def predict(self, X):
        return onp.where(self.decision_function(X) >= 0, 1, -1)
