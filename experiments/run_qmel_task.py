"""
QMeL vs no QMeL on a prepared CIC-IoT-2023 task (output of preprocessing/prepare_cic_iot_2023.py).

One feature map, two settings of its parameters theta:
    theta = 0            -> the circuit reduces EXACTLY to the plain angle encoding  (x_i -> RX(x_i) on qubit i),
                            whose fidelity kernel prod_i cos^2((x_i - x'_i)/2) is the one of the paper's RY-encoding VQC
    theta = QMeL-trained -> the same circuit after minimising C = 1 - 0.5 * D_hs  (Lloyd et al. 2020)

The trainable parameters of the feature map are
    theta  : ZZ entanglers + RY "local fields" between the data uploads           (L * (2k - 1))
    scale  : one input scale per feature and per upload, RX(scale[l, i] * x_i)    ((L + 1) * k)
             initialised at 1/(L+1), so the untrained circuit is exactly the angle encoding.
             The scales play the role of Lloyd's / Kim's trainable linear layer W (input bandwidth);
             without them QMeL can barely move the embedding (--no-input-scaling reproduces that).

and two ways to read it out:

                                  | angle encoding (no QMeL)      | QMeL-trained feature map
    ------------------------------+-------------------------------+-------------------------------------
    VQC (trainable block + <Z0>)  | [1] VQC, no QMeL              | [2] VQC + QMeL (feature map frozen)
    no trainable block            | [R] fidelity clf, no QMeL     | [3] QMeL alone (fidelity classifier)

    fidelity classifier: f(x) = mean_a |<a|x>|^2 - mean_b |<b|x>|^2   (Lloyd's optimal measurement for D_hs;
                         no trained circuit, no SVM - just overlaps with the training states of each class)

Comparisons printed at the end (paired per seed):
    [2] - [1]   does QMeL make the VQC better?                       <- main question
    [3] - [R]   does QMeL make the measurement-only classifier better?
    [3] - [1]   QMeL alone vs the normal VQC
    [3] - [2]   after QMeL, do you still need a trainable circuit?
Classical references (LogReg, RF) get the same features and training rows.

Usage:
    python experiments/run_qmel_task.py --task prepared/tasks/Spoofing_vs_Benign --n-train 200 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as onp
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qmel.embedding import EmbeddingConfig, gram, n_quantum_params  # noqa: E402
from qmel.metric_learning import hs_terms  # noqa: E402


# ----------------------------------------------------------------------------------- feature map
def feature_map(a, theta, scale, cfg):
    """Lloyd-style map with per-upload input scales. a: (B, k) angles in [0, pi]."""
    n, L = cfg.n_qubits, cfg.n_layers
    pairs = [(i, i + 1) for i in range(n - 1)]
    t = 0
    for l in range(L):
        for i in range(n):
            qml.RX(scale[l, i] * a[..., i], wires=i)
        for (p_, q_) in pairs:
            qml.IsingZZ(theta[t], wires=[p_, q_]); t += 1
        for i in range(n):
            qml.RY(theta[t], wires=i); t += 1
    for i in range(n):
        qml.RX(scale[L, i] * a[..., i], wires=i)


def init_params(cfg):
    return {"theta": onp.zeros(n_quantum_params(cfg)),
            "scale": onp.full((cfg.n_layers + 1, cfg.n_qubits), 1.0 / (cfg.n_layers + 1))}


def make_state_fn(cfg):
    dev = qml.device("default.qubit", wires=cfg.n_qubits)

    @qml.qnode(dev, interface="autograd")
    def _state(a, theta, scale):
        feature_map(a, theta, scale, cfg)
        return qml.state()

    return lambda prm, A: _state(pnp.array(A, requires_grad=False), prm["theta"], prm["scale"])


# ----------------------------------------------------------------------------------- data
def load_task(prefix: str, which: str, custom: list[str] | None):
    d = onp.load(prefix + ".npz", allow_pickle=False)
    info = json.load(open(prefix + ".json"))
    names = list(d["feature_names"])
    if custom:
        feats = custom
    else:
        key = next(k for k in info if k.startswith("QMeL_greedy_top_" if which == "qmel" else "mRMR_top_"))
        feats = info[key]
    idx = [names.index(f) for f in feats]
    pick = lambda s: (d[f"X_{s}"][:, idx], d[f"y_{s}"].astype(int))
    return pick("train"), pick("val"), pick("test"), feats


def to_angles(X, lo, hi):
    """Map each feature to [0, pi] with the 1st/99th percentile of the TRAINING subset (clipped)."""
    span = onp.where(hi > lo, hi - lo, 1.0)
    return onp.pi * onp.clip((X - lo) / span, 0.0, 1.0)


def metrics(y, s):
    p = onp.where(s >= 0, 1, -1)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[-1, 1]).ravel()
    return {"macro_f1": f1_score(y, p, average="macro"), "acc": accuracy_score(y, p),
            "recall_DR": tp / max(tp + fn, 1), "FPR": fp / max(fp + tn, 1), "roc_auc": roc_auc_score(y, s)}


# ----------------------------------------------------------------------------------- QMeL
def train_qmel(cfg, A_tr, y_tr, A_va, y_va, args, seed):
    """Minimise C = 1 - 0.5*D_hs starting at (or next to) the angle encoding; keep the best VALIDATION cost.

    theta = 0 is a stationary point for theta (zero gradient by symmetry), so theta starts at N(0, init_std);
    the input scales start exactly at the angle encoding. `start` reports the cost of the angle encoding."""
    state_fn = make_state_fn(cfg)
    rng = onp.random.default_rng(seed)
    A, B = A_tr[y_tr == 1], A_tr[y_tr == -1]
    va_a, va_b = A_va[y_va == 1][: args.eval_rows], A_va[y_va == -1][: args.eval_rows]
    p0 = init_params(cfg)

    def val_terms(prm):
        prm = {k_: pnp.array(v, requires_grad=False) for k_, v in prm.items()}
        aa, bb, ab = hs_terms(state_fn(prm, va_a), state_fn(prm, va_b))
        return {"tr_rho2": float(aa), "tr_sigma2": float(bb), "tr_rho_sigma": float(ab),
                "val_cost": float(1 - 0.5 * (aa + bb - 2 * ab))}

    start = val_terms(p0)
    theta = pnp.array(rng.normal(0, args.qmel_init_std, n_quantum_params(cfg)), requires_grad=True)
    scale = pnp.array(p0["scale"], requires_grad=not args.no_input_scaling)
    opt = qml.AdamOptimizer(args.qmel_lr)
    best, best_p, log = start["val_cost"], p0, []
    full = args.qmel_batch <= 0 or args.qmel_batch >= min(len(A), len(B))
    for step in range(1, args.qmel_steps + 1):
        if full:
            Xa, Xb = A, B
        else:
            Xa = A[rng.choice(len(A), args.qmel_batch, replace=False)]
            Xb = B[rng.choice(len(B), args.qmel_batch, replace=False)]

        def cost(t, sc):
            prm = {"theta": t, "scale": sc}
            aa, bb, ab = hs_terms(state_fn(prm, Xa), state_fn(prm, Xb))
            return 1 - 0.5 * (aa + bb - 2 * ab)

        if args.no_input_scaling:
            theta = opt.step(lambda t: cost(t, scale), theta)
        else:
            theta, scale = opt.step(cost, theta, scale)
        if step % args.eval_every == 0 or step == args.qmel_steps:
            cur = {"theta": onp.array(theta), "scale": onp.array(scale)}
            v = val_terms(cur)
            log.append({"step": step, **v})
            if v["val_cost"] < best:
                best, best_p = v["val_cost"], cur
            print(f"    [QMeL] step {step:4d}  val C={v['val_cost']:.4f}  tr(rho^2)={v['tr_rho2']:.3f}  "
                  f"tr(sigma^2)={v['tr_sigma2']:.3f}  tr(rho sigma)={v['tr_rho_sigma']:.3f}")
    return best_p, start, val_terms(best_p), log


def fidelity_scores(cfg, prm, A_ref, y_ref, A, n_ref, seed):
    """f(x) = mean_a |<a|x>|^2 - mean_b |<b|x>|^2 with up to n_ref training states per class."""
    state_fn = make_state_fn(cfg)
    rng = onp.random.default_rng(seed)
    prm = {k_: pnp.array(v, requires_grad=False) for k_, v in prm.items()}
    S = lambda X: onp.asarray(state_fn(prm, X))
    Ra, Rb = A_ref[y_ref == 1], A_ref[y_ref == -1]
    Ra = Ra[rng.choice(len(Ra), min(n_ref, len(Ra)), replace=False)]
    Rb = Rb[rng.choice(len(Rb), min(n_ref, len(Rb)), replace=False)]
    Sa, Sb, Sx = S(Ra), S(Rb), S(A)
    return onp.asarray(gram(Sx, Sa)).mean(1) - onp.asarray(gram(Sx, Sb)).mean(1)


# ----------------------------------------------------------------------------------- VQC
def train_vqc(cfg, prm, Xq_tr, y_tr, Xq_va, y_va, args, seed):
    """Feature map FROZEN at theta; train only StronglyEntanglingLayers weights w and a bias b.
    Readout <Z0>: the ring of CNOTs in StronglyEntanglingLayers lets every qubit influence qubit 0."""
    dev = qml.device("default.qubit", wires=cfg.n_qubits)
    t_fixed = pnp.array(prm["theta"], requires_grad=False)
    s_fixed = pnp.array(prm["scale"], requires_grad=False)

    @qml.qnode(dev, interface="autograd")
    def circuit(xq, w):
        feature_map(xq, t_fixed, s_fixed, cfg)
        qml.StronglyEntanglingLayers(w, wires=range(cfg.n_qubits))
        return qml.expval(qml.PauliZ(0))

    rng = onp.random.default_rng(seed + 1000)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=args.var_layers, n_wires=cfg.n_qubits)
    w = pnp.array(rng.normal(0, 0.1, shape), requires_grad=True)
    b = pnp.array(0.0, requires_grad=True)
    opt = qml.AdamOptimizer(args.vqc_lr)

    def decision(w, b, X):
        return onp.asarray(circuit(pnp.array(X, requires_grad=False), w)) + float(b)

    def nll(w, b, X, y):
        p = pnp.clip(0.5 + y * (circuit(X, w) + b) / 2, 1e-6, 1.0)
        return -pnp.mean(pnp.log(p))

    best, best_wb = -1.0, (onp.array(w), float(b))
    for step in range(1, args.vqc_steps + 1):
        i = rng.choice(len(Xq_tr), min(args.vqc_batch, len(Xq_tr)), replace=False)
        Xb, yb = pnp.array(Xq_tr[i], requires_grad=False), pnp.array(y_tr[i], requires_grad=False)
        w, b = opt.step(lambda w_, b_: nll(w_, b_, Xb, yb), w, b)
        if step % args.eval_every == 0 or step == args.vqc_steps:
            f1 = f1_score(y_va, onp.where(decision(w, b, Xq_va) >= 0, 1, -1), average="macro")
            if f1 > best:
                best, best_wb = f1, (onp.array(w), float(b))
    w_best = pnp.array(best_wb[0], requires_grad=False)
    return lambda X: decision(w_best, best_wb[1], X), best, int(onp.prod(shape)) + 1


# ----------------------------------------------------------------------------------- classical refs
def tuned_classical(X_tr, y_tr, X_va, y_va):
    out = {}
    grids = {"LogReg": [LogisticRegression(C=c, max_iter=2000) for c in (0.1, 1, 10)],
             "RF": [RandomForestClassifier(200, max_depth=d, random_state=0, n_jobs=-1) for d in (5, 10, None)]}
    for name, models in grids.items():
        fitted = [m.fit(X_tr, y_tr) for m in models]
        scores = [f1_score(y_va, m.predict(X_va), average="macro") for m in fitted]
        m = fitted[int(onp.argmax(scores))]
        out[name] = (lambda X, m=m: m.predict_proba(X)[:, 1] - 0.5)
    return out


def plot_gram(cfg, prm, Xq, y, path, title, n=20):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ia, ib = onp.flatnonzero(y == 1)[: n // 2], onp.flatnonzero(y == -1)[: n // 2]
    st = make_state_fn(cfg)({k_: pnp.array(v, requires_grad=False) for k_, v in prm.items()}, Xq[onp.r_[ia, ib]])
    K = onp.asarray(gram(st, st))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im = ax.imshow(K, vmin=0, vmax=1, cmap="viridis")
    ax.axhline(len(ia) - .5, color="w"); ax.axvline(len(ia) - .5, color="w")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("attack | benign"); ax.set_ylabel("attack | benign")
    fig.colorbar(im, ax=ax, fraction=.046, label=r"$|\langle x|x'\rangle|^2$")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="prefix of the .npz/.json, e.g. prepared/tasks/Spoofing_vs_Benign")
    p.add_argument("--features", choices=["qmel", "mrmr"], default="qmel", help="which selected top-k to use")
    p.add_argument("--custom-features", nargs="*", default=None)
    p.add_argument("--n-train", type=int, default=200, help="training rows per class")
    p.add_argument("--layers", type=int, default=2, help="feature-map layers L (data is re-uploaded L+1 times)")
    p.add_argument("--var-layers", type=int, default=2, help="StronglyEntanglingLayers in the VQC")
    p.add_argument("--qmel-steps", type=int, default=300)
    p.add_argument("--qmel-batch", type=int, default=0, help="rows per class per QMeL step (0 = full batch)")
    p.add_argument("--qmel-lr", type=float, default=0.03)
    p.add_argument("--qmel-init-std", type=float, default=0.1, help="QMeL starts at theta ~ N(0, std) (theta=0 has zero gradient)")
    p.add_argument("--no-input-scaling", action="store_true", help="ablation: freeze the input scales (old behaviour)")
    p.add_argument("--vqc-steps", type=int, default=300)
    p.add_argument("--vqc-batch", type=int, default=32)
    p.add_argument("--vqc-lr", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-rows", type=int, default=200, help="val rows per class for the QMeL val cost")
    p.add_argument("--n-ref", type=int, default=200, help="reference training states per class (fidelity clf)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default=None)
    args = p.parse_args()

    (Xc, yc), (Xv, yv), (Xt, yt), feats = load_task(args.task, args.features, args.custom_features)
    k = len(feats)
    tag = "_noscale" if args.no_input_scaling else ""
    out = args.out or os.path.join("results", f"{os.path.basename(args.task)}_{args.features}_n{args.n_train}{tag}")
    os.makedirs(out, exist_ok=True)
    cfg = EmbeddingConfig(n_features=k, n_qubits=k, n_layers=args.layers, use_linear=False)
    n_fm = n_quantum_params(cfg) + (0 if args.no_input_scaling else (args.layers + 1) * k)
    print(f"task {os.path.basename(args.task)} | features ({args.features}): {feats} | {k} qubits | "
          f"{args.n_train} train rows/class | feature-map params {n_fm}")

    rows, qrows = [], []
    for seed in args.seeds:
        t0 = time.time()
        rng = onp.random.default_rng(seed)
        idx = onp.concatenate([rng.permutation(onp.flatnonzero(yc == s))[: args.n_train] for s in (1, -1)])
        X_tr, y_tr = Xc[idx], yc[idx]
        lo, hi = onp.percentile(X_tr, 1, axis=0), onp.percentile(X_tr, 99, axis=0)
        A_tr, A_va, A_te = (to_angles(X, lo, hi) for X in (X_tr, Xv, Xt))
        Q_tr, Q_va, Q_te = A_tr, A_va, A_te   # the scales (init 1/(L+1)) spread each angle over the L+1 uploads
        print(f"\n=== seed {seed} ===")

        theta0 = init_params(cfg)               # = plain angle encoding
        theta_q, start, end, _ = train_qmel(cfg, Q_tr, y_tr, Q_va, yv, args, seed)
        qrows.append({"seed": seed, **{f"start_{k_}": v for k_, v in start.items()},
                      **{f"best_{k_}": v for k_, v in end.items()}})
        if seed == args.seeds[0]:
            plot_gram(cfg, theta0, Q_te, yt, os.path.join(out, "gram_test_no_qmel.png"), "test Gram, angle encoding (no QMeL)")
            plot_gram(cfg, theta_q, Q_te, yt, os.path.join(out, "gram_test_qmel.png"), "test Gram, QMeL-trained feature map")

        scores = {}
        f_noq, v1, n_par = train_vqc(cfg, theta0, Q_tr, y_tr, Q_va, yv, args, seed)
        scores["[1] VQC, no QMeL"] = f_noq(Q_te)
        f_q, v2, _ = train_vqc(cfg, theta_q, Q_tr, y_tr, Q_va, yv, args, seed)
        scores["[2] VQC + QMeL"] = f_q(Q_te)
        scores["[R] fidelity clf, no QMeL"] = fidelity_scores(cfg, theta0, Q_tr, y_tr, Q_te, args.n_ref, seed)
        scores["[3] QMeL alone (fidelity)"] = fidelity_scores(cfg, theta_q, Q_tr, y_tr, Q_te, args.n_ref, seed)
        for name, f in tuned_classical(A_tr, y_tr, A_va, yv).items():
            scores[f"[C] {name} (same features)"] = f(A_te)

        for arm, s in scores.items():
            rows.append({"seed": seed, "arm": arm, **metrics(yt, s)})
        print(f"  VQC best val macro-F1: no QMeL {v1:.4f} | QMeL {v2:.4f}   ({time.time() - t0:.0f}s)")
        print("  test macro-F1: " + " | ".join(f"{a.split(']')[0]}] {r['macro_f1']:.4f}"
                                              for a, r in ((r["arm"], r) for r in rows if r["seed"] == seed)))

    df, dq = pd.DataFrame(rows), pd.DataFrame(qrows)
    df.to_csv(os.path.join(out, "results_per_seed.csv"), index=False)
    dq.to_csv(os.path.join(out, "qmel_val_terms.csv"), index=False)
    cols = ["macro_f1", "acc", "recall_DR", "FPR", "roc_auc"]
    summ = df.groupby("arm", sort=False)[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(out, "summary.csv"))

    piv = df.pivot(index="seed", columns="arm", values="macro_f1")
    comps = [("[2] VQC + QMeL", "[1] VQC, no QMeL", "does QMeL make the VQC better?"),
             ("[3] QMeL alone (fidelity)", "[R] fidelity clf, no QMeL", "does QMeL improve the measurement-only classifier?"),
             ("[3] QMeL alone (fidelity)", "[1] VQC, no QMeL", "QMeL alone vs the normal VQC"),
             ("[3] QMeL alone (fidelity)", "[2] VQC + QMeL", "after QMeL, is a trainable circuit still needed?")]
    comp_rows = []
    for a, b, q in comps:
        d = (piv[a] - piv[b]).to_numpy()
        comp_rows.append({"comparison": f"{a.split(']')[0]}] - {b.split(']')[0]}]", "question": q,
                          "mean_diff": d.mean(), "std": d.std(ddof=1) if len(d) > 1 else 0.0,
                          "wins": f"{(d > 0).sum()}/{len(d)}", "per_seed": onp.round(d, 4).tolist()})
    dc = pd.DataFrame(comp_rows)
    dc.to_csv(os.path.join(out, "comparisons.csv"), index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(f"\n=== test metrics, mean/std over {len(args.seeds)} seeds ===\n{summ.to_string()}")
    print("\n=== QMeL on validation: start (angle encoding) -> best ===")
    print(dq[["seed", "start_val_cost", "best_val_cost", "start_tr_rho_sigma", "best_tr_rho_sigma",
              "start_tr_sigma2", "best_tr_sigma2"]].round(4).to_string(index=False))
    print("\n=== paired macro-F1 differences (positive = first arm better) ===")
    print(dc[["comparison", "question", "mean_diff", "std", "wins"]].round(4).to_string(index=False))
    print(f"\nVQC trainable params: {n_par} (identical in [1] and [2]); feature-map params trained by QMeL: "
          f"{n_fm}; train rows: {2 * args.n_train}\nsaved to {out}/")


if __name__ == "__main__":
    main()