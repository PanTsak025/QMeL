"""
Quantum Metric Learning (QMeL): train the EMBEDDING so the two classes are
maximally separated in Hilbert space.

For class A (attack, label +1) and class B (benign, label -1) the embedded
ensembles are the density matrices
        rho   = 1/Ma sum_a |a><a|        sigma = 1/Mb sum_b |b><b|

Hilbert-Schmidt (l2) distance:
        D_hs = tr[(rho - sigma)^2] = tr(rho^2) + tr(sigma^2) - 2 tr(rho sigma)

and every term is an average of pairwise fidelities |<u|v>|^2:
        tr(rho^2)      = mean_{a,a'} |<a|a'>|^2     (intra-class tightness of A, "purity")
        tr(sigma^2)    = mean_{b,b'} |<b|b'>|^2     (intra-class tightness of B)
        tr(rho sigma)  = mean_{a,b}  |<a|b>|^2      (inter-class overlap -> want 0)

Cost minimised (Lloyd et al. 2020, Kim & Bekiranov 2022):
        C = 1 - 0.5 * D_hs          in [0, 1]   (0 = perfect separation, tight clusters, orthogonal classes)

Optimal measurement for this metric = fidelity classifier
        f(x) = <x|(rho - sigma)|x> = mean_a |<a|x>|^2 - mean_b |<b|x>|^2 ,   y_hat = sign(f(x))
"""
from __future__ import annotations

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp

from .embedding import EmbeddingConfig, gram, init_embedding_params, make_state_fn


def hs_terms(states_a, states_b):
    """Return (tr rho^2, tr sigma^2, tr rho sigma) estimated from two batches of states."""
    aa = pnp.mean(gram(states_a, states_a))
    bb = pnp.mean(gram(states_b, states_b))
    ab = pnp.mean(gram(states_a, states_b))
    return aa, bb, ab


def hs_cost(states_a, states_b):
    aa, bb, ab = hs_terms(states_a, states_b)
    d_hs = aa + bb - 2 * ab
    return 1 - 0.5 * d_hs


class QMeLEmbedding:
    """Trainable quantum embedding optimised with the Hilbert-Schmidt cost."""

    def __init__(self, cfg: EmbeddingConfig, seed: int = 0, lr: float = 0.01,
                 l2: float = 0.0):
        self.cfg = cfg
        self.seed = seed
        self.lr = lr
        self.l2 = l2  # optional weight decay on W (Kim & Bekiranov: control #params / overfitting)
        self.params = init_embedding_params(cfg, seed)
        self.state_fn = make_state_fn(cfg)
        self.history = []

    # ------------------------------------------------------------------ training
    def _loss(self, params, Xa, Xb):
        c = hs_cost(self.state_fn(params, Xa), self.state_fn(params, Xb))
        if self.l2 and "W" in params:
            c = c + self.l2 * pnp.sum(params["W"] ** 2)
        return c

    def fit(self, X, y, steps: int = 300, batch_size: int = 16, X_val=None, y_val=None,
            log_every: int = 25, verbose: bool = True):
        """y in {+1 (class A / attack), -1 (class B / benign)}."""
        rng = onp.random.default_rng(self.seed)
        Xa_all, Xb_all = X[y == 1], X[y == -1]
        opt = qml.RMSPropOptimizer(stepsize=self.lr)  # same optimiser as Lloyd / Kim
        keys = list(self.params.keys())
        for step in range(steps + 1):
            ia = rng.choice(len(Xa_all), batch_size, replace=len(Xa_all) < batch_size)
            ib = rng.choice(len(Xb_all), batch_size, replace=len(Xb_all) < batch_size)
            Xa = pnp.array(Xa_all[ia], requires_grad=False)
            Xb = pnp.array(Xb_all[ib], requires_grad=False)

            if step % log_every == 0:
                rec = {"step": step, "train_cost": float(self.cost(X, y))}
                if X_val is not None:
                    rec["val_cost"] = float(self.cost(X_val, y_val))
                self.history.append(rec)
                if verbose:
                    print(f"[QMeL] step {step:4d}  " + "  ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "step"))
            if step == steps:
                break

            def f(*args):
                return self._loss(dict(zip(keys, args)), Xa, Xb)

            new = opt.step(f, *[self.params[k] for k in keys])
            new = new if isinstance(new, (list, tuple)) else [new]
            self.params = dict(zip(keys, new))
        return self

    # ------------------------------------------------------------------ evaluation
    def embed(self, X, chunk: int = 512):
        out = [onp.asarray(self.state_fn(self.params, pnp.array(X[i:i + chunk], requires_grad=False)))
               for i in range(0, len(X), chunk)]
        return onp.concatenate(out, axis=0)

    def cost(self, X, y, max_per_class: int = 200, seed: int = 123):
        """Full-set (sub-sampled for speed) Hilbert-Schmidt cost. Use on val/test to detect overfitting."""
        rng = onp.random.default_rng(seed)
        Xa, Xb = X[y == 1], X[y == -1]
        Xa = Xa[rng.choice(len(Xa), min(len(Xa), max_per_class), replace=False)]
        Xb = Xb[rng.choice(len(Xb), min(len(Xb), max_per_class), replace=False)]
        return float(hs_cost(self.embed(Xa), self.embed(Xb)))

    def terms(self, X, y, max_per_class: int = 200, seed: int = 123):
        rng = onp.random.default_rng(seed)
        Xa, Xb = X[y == 1], X[y == -1]
        Xa = Xa[rng.choice(len(Xa), min(len(Xa), max_per_class), replace=False)]
        Xb = Xb[rng.choice(len(Xb), min(len(Xb), max_per_class), replace=False)]
        aa, bb, ab = hs_terms(self.embed(Xa), self.embed(Xb))
        return {"tr_rho2": float(aa), "tr_sigma2": float(bb), "tr_rho_sigma": float(ab)}


class FidelityClassifier:
    """Lloyd et al.'s optimal l2 measurement: f(x) = <x|rho - sigma|x>.

    Needs NO extra trainable circuit: only the (trained) embedding and a set of
    reference training states per class ("prototypes"). Equivalent to a kernel
    classifier with alpha_a = 1/Ma, alpha_b = 1/Mb (Kim & Bekiranov, Eq. 13).
    """

    def __init__(self, embedding: QMeLEmbedding, n_ref: int = 200, seed: int = 0):
        self.emb = embedding
        self.n_ref = n_ref
        self.seed = seed

    def fit(self, X, y):
        rng = onp.random.default_rng(self.seed)
        Xa, Xb = X[y == 1], X[y == -1]
        Xa = Xa[rng.choice(len(Xa), min(len(Xa), self.n_ref), replace=False)]
        Xb = Xb[rng.choice(len(Xb), min(len(Xb), self.n_ref), replace=False)]
        self.Sa, self.Sb = self.emb.embed(Xa), self.emb.embed(Xb)
        return self

    def decision_function(self, X):
        S = self.emb.embed(X)
        return onp.asarray(gram(S, self.Sa)).mean(1) - onp.asarray(gram(S, self.Sb)).mean(1)

    def predict(self, X):
        return onp.where(self.decision_function(X) >= 0, 1, -1)
