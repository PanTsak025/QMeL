"""
Trainable quantum feature map (quantum embedding) used for Quantum Metric Learning.

Reference architecture: Lloyd, Schuld, Ijaz, Izaac, Killoran (2020),
"Quantum embeddings for machine learning", arXiv:2001.03622, Fig. 3,
and its re-use in Kim & Bekiranov (2022), Biomolecules 12, 1576, Fig. 1A.

Structure of the circuit  Phi(x, theta) |0...0>:

    classical part (optional):   x_q = W @ x            (d features -> n_qubits angles)
    quantum part, repeated L times:
        RX(x_q[i])   on every qubit i          <- data enters here ("feature encoding")
        IsingZZ(theta) on a chain of neighbours  <- trainable entanglers
        RY(theta)    on every qubit            <- trainable "local fields"
    final:
        RX(x_q[i])   on every qubit i          <- one more data-encoding layer

The data is re-uploaded in every layer ("data re-uploading"), which is what
gives the map its Fourier-like expressivity (Schuld, Sweke, Meyer 2021).

Everything is batched: x has shape (B, d) and the QNode returns B statevectors
of shape (B, 2**n_qubits) through PennyLane parameter broadcasting.
"""
from __future__ import annotations

from dataclasses import dataclass

import pennylane as qml
from pennylane import numpy as pnp


@dataclass
class EmbeddingConfig:
    n_features: int          # d: number of classical input features
    n_qubits: int = 4        # n: number of qubits (Hilbert space dim = 2**n)
    n_layers: int = 3        # L: number of repeated trainable layers
    use_linear: bool = True  # hybrid classical linear layer W (Lloyd/Kim). If False, needs d == n_qubits


def n_quantum_params(cfg: EmbeddingConfig) -> int:
    """ZZ couplings on a ring/chain (n-1 for a chain, or 1 for n=2) + n RY per layer."""
    n_zz = max(cfg.n_qubits - 1, 1) if cfg.n_qubits > 1 else 0
    return cfg.n_layers * (n_zz + cfg.n_qubits)


def init_embedding_params(cfg: EmbeddingConfig, seed: int = 0) -> dict:
    """Random initial parameters for the embedding (trainable)."""
    rng = pnp.random.default_rng(seed)
    params = {
        "theta": pnp.array(rng.normal(0, 0.1, n_quantum_params(cfg)), requires_grad=True),
    }
    if cfg.use_linear:
        # Small init keeps angles in a non-chaotic range at the start of training.
        W = rng.normal(0, 1.0 / pnp.sqrt(cfg.n_features), (cfg.n_qubits, cfg.n_features))
        params["W"] = pnp.array(W, requires_grad=True)
    else:
        assert cfg.n_features == cfg.n_qubits, "Without the linear layer you need d == n_qubits (use PCA)."
    return params


def project(params: dict, X, cfg: EmbeddingConfig):
    """Classical part: map d features to n_qubits rotation angles."""
    if cfg.use_linear:
        return X @ params["W"].T  # (B, n_qubits)
    return X


def embedding_ops(x_q, theta, cfg: EmbeddingConfig):
    """Apply the QAOA-like feature map. x_q: (B, n_qubits) angles (or (n_qubits,))."""
    n = cfg.n_qubits
    wires = list(range(n))
    zz_pairs = [(i, i + 1) for i in range(n - 1)] if n > 1 else []
    k = 0
    for _ in range(cfg.n_layers):
        for i in wires:
            qml.RX(x_q[..., i], wires=i)
        for (a, b) in zz_pairs:
            qml.IsingZZ(theta[k], wires=[a, b])
            k += 1
        for i in wires:
            qml.RY(theta[k], wires=i)
            k += 1
    for i in wires:  # final data-encoding layer (as in Lloyd et al.)
        qml.RX(x_q[..., i], wires=i)


def make_state_fn(cfg: EmbeddingConfig):
    """Returns f(params, X) -> statevectors |x> of shape (B, 2**n).

    In simulation we read the statevector directly and compute overlaps classically.
    On hardware the same overlaps |<x|x'>|^2 would be estimated with a SWAP test
    (2n+1 qubits) or the inversion test Phi(x')^dag Phi(x)|0> (n qubits).
    """
    dev = qml.device("default.qubit", wires=cfg.n_qubits)

    @qml.qnode(dev, interface="autograd")
    def _state(x_q, theta):
        embedding_ops(x_q, theta, cfg)
        return qml.state()

    def state_fn(params, X):
        return _state(project(params, X, cfg), params["theta"])

    return state_fn


def gram(states_a, states_b):
    """Fidelity kernel  K_ij = |<a_i|b_j>|^2  (works with autograd)."""
    ov = states_a @ pnp.conj(states_b).T
    return pnp.real(ov * pnp.conj(ov))
