"""
Tutorial 1 - QMeL from scratch on ONE qubit (re-creates the idea of Lloyd et al. 2020, Fig. 4).

1-D data that is NOT linearly separable:   class A: x in [-1.5,-0.5] U [0.5,1.5]   class B: x in [-0.4,0.4]
We embed x into a single qubit with    |x> = RX(x) RY(t2) RX(x)·... |0>   and train t so that
    C = 1 - 0.5 * [ tr(rho^2) + tr(sigma^2) - 2 tr(rho sigma) ]
goes down. Watch the three terms:
    tr(rho^2), tr(sigma^2)  -> should go UP   (each class collapses to a tight cluster on the Bloch sphere)
    tr(rho sigma)           -> should go DOWN (the two clusters move to opposite poles / become orthogonal)
Then classify with the fidelity classifier f(x) = <x|rho - sigma|x>  (no extra circuit to train!).

Run:  python tutorials/01_qmel_toy_1qubit.py      (writes tutorials/toy_bloch.png)
"""
import os
import sys

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qmel.embedding import gram  # noqa: E402

rng = onp.random.default_rng(0)
xa = onp.concatenate([rng.uniform(-1.5, -0.5, 20), rng.uniform(0.5, 1.5, 20)])
xb = rng.uniform(-0.4, 0.4, 40)

dev = qml.device("default.qubit", wires=1)


@qml.qnode(dev)
def embed(x, w):
    # Lloyd-style layer on 1 qubit: data rotation RX(x * scale), trainable RY "local field"; 3 layers + final RX
    for l in range(3):
        qml.RX(w[3 + l] * x, wires=0)   # trainable input scaling (the 1-qubit analogue of the linear layer W)
        qml.RY(w[l], wires=0)
    qml.RX(w[6] * x, wires=0)
    return qml.state()


def terms(w):
    Sa, Sb = embed(pnp.array(xa, requires_grad=False), w), embed(pnp.array(xb, requires_grad=False), w)
    return pnp.mean(gram(Sa, Sa)), pnp.mean(gram(Sb, Sb)), pnp.mean(gram(Sa, Sb))


def cost(w):
    aa, bb, ab = terms(w)
    return 1 - 0.5 * (aa + bb - 2 * ab)


w = pnp.array(rng.normal(0, 0.5, 7), requires_grad=True)
opt = qml.RMSPropOptimizer(0.05)
for step in range(201):
    if step % 40 == 0:
        aa, bb, ab = terms(w)
        print(f"step {step:3d}  C={cost(w):.3f}   tr(rho^2)={aa:.3f}  tr(sigma^2)={bb:.3f}  tr(rho sigma)={ab:.3f}")
    w = opt.step(cost, w)

# fidelity classifier on a grid
Sa, Sb = embed(xa, w), embed(xb, w)
grid = onp.linspace(-2, 2, 400)
f = onp.asarray(gram(embed(grid, w), Sa)).mean(1) - onp.asarray(gram(embed(grid, w), Sb)).mean(1)
flips = grid[1:][onp.diff(onp.sign(f)) != 0]
print("decision boundaries in the ORIGINAL space at x ≈", onp.round(flips, 2),
      "(a single plane on the Bloch sphere -> several boundaries in x; cf. Lloyd Fig. 4b)")


def bloch(states):
    s = onp.asarray(states)
    a, b = s[:, 0], s[:, 1]
    return onp.stack([2 * (onp.conj(a) * b).real, 2 * (onp.conj(a) * b).imag, abs(a) ** 2 - abs(b) ** 2], 1)


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w0 = pnp.array(rng.normal(0, 0.5, 7))
    fig = plt.figure(figsize=(9, 3.2))
    for k, (ww, title) in enumerate([(w0, "untrained"), (w, "QMeL-trained")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        for xs, c in ((xa, "tab:red"), (xb, "tab:blue")):
            p = bloch(embed(xs, ww))
            ax.scatter(*p.T, c=c, s=12)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_title(f"Bloch sphere, {title}")
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(grid, f, "k"); ax.axhline(0, c="gray", lw=.5)
    ax.scatter(xa, onp.zeros_like(xa), c="tab:red", s=10, label="A"); ax.scatter(xb, onp.zeros_like(xb), c="tab:blue", s=10, label="B")
    ax.set_title("fidelity classifier f(x)"); ax.legend()
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_bloch.png")
    fig.savefig(out, dpi=130)
    print("saved", out)
except ImportError:
    pass
