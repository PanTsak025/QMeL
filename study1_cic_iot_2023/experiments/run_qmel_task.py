"""
QMeL vs no QMeL on a prepared CIC-IoT-2023 task (output of preprocessing/prepare_cic_iot_2023.py).

One feature map (k qubits, one feature per qubit, L layers, data re-uploaded L+1 times):
    theta  : ZZ entanglers + RY "local fields" between the data uploads           (L * (2k - 1) params)
    scale  : one input scale per feature and per upload, RX(scale[l, i] * x_i)    ((L + 1) * k params)
At theta = 0 and scale = 1/(L+1) the circuit is EXACTLY the plain angle encoding x_i -> RX(x_i),
whose fidelity kernel prod_i cos^2((x_i - x'_i)/2) is the one of the paper's RY-encoding VQC.

QMeL cost (--qmel-cost), with tr(rho^2), tr(sigma^2) = class purities and tr(rho sigma) = class overlap:
    hs          C = 1 - 0.5 * [tr rho^2 + tr sigma^2 - 2 tr(rho sigma)]           (Lloyd et al. 2020)
                can be lowered just by TIGHTENING both classes, even while their overlap grows
    normalized  C = tr(rho sigma) / sqrt(tr rho^2 * tr sigma^2)                   ("cosine" of the two ensembles)
                scale-free: tightening alone does not help, only real separation does
    lambda      C = 1 - 0.5 * [tr rho^2 + tr sigma^2 - 2 * lambda * tr(rho sigma)] (lambda > 1 weights the overlap)

Arms (identical circuit, identical training rows; only HOW the feature map is obtained differs):
    [1] VQC, no QMeL            angle encoding (fixed)              + trainable StronglyEntanglingLayers + <Z0>
    [2] VQC + QMeL              QMeL-trained map (then frozen)      + the same trainable block
    [D] QMeL + fine-tune        QMeL-trained map as the START, then map AND block trained on the classification loss
    [E] VQC, end-to-end         map AND block trained together on the classification loss from the angle encoding;
                                [D] and [E] get the same total budget (QMeL steps + VQC steps)
    [R] fidelity clf, no QMeL   angle encoding, f(x) = mean_a |<a|x>|^2 - mean_b |<b|x>|^2
    [3] QMeL alone              QMeL-trained map + the same fidelity classifier (no trained circuit, no SVM)
    [C] LogReg / RF             same k features, same rows, tuned on validation

Paired comparisons (per seed, Wilcoxon signed-rank, two-sided), on macro-F1 and ROC-AUC:
    [2] - [1]   does QMeL make the VQC better?                              <- main question
    [2] - [E]   is it the QMeL OBJECTIVE, or just having a trainable map?   <- attribution control
    [D] - [E]   is QMeL useful as an INITIALISATION?
    [D] - [2]   does fine-tuning after QMeL help?
    [3] - [R]   does QMeL make the measurement-only classifier better?
    [3] - [1]   QMeL alone vs the normal VQC
    [3] - [2]   after QMeL, is a trainable circuit still needed?

Single configuration:
    python experiments/run_qmel_task.py --task prepared/tasks/Spoofing_vs_Benign --features mrmr --k 8 \
        --n-train 100 --qmel-cost normalized --seeds 0 1 2 3 4 5 6 7 8 9
Sweeps over families / training sizes / qubits: experiments/sweep_qmel.py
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
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root (shared qmel/)
from qmel.embedding import EmbeddingConfig, gram, n_quantum_params  # noqa: E402
from qmel.metric_learning import hs_terms  # noqa: E402

ARMS = ["[1] VQC, no QMeL", "[2] VQC + QMeL", "[D] QMeL + fine-tune", "[E] VQC, end-to-end",
        "[R] fidelity clf, no QMeL", "[3] QMeL alone (fidelity)",
        "[C] LogReg (same features)", "[C] RF (same features)"]
COMPARISONS = [("[2]", "[1]", "does QMeL make the VQC better?"),
               ("[2]", "[E]", "QMeL objective vs end-to-end training of the same map"),
               ("[D]", "[E]", "QMeL as initialisation vs end-to-end from the angle encoding"),
               ("[D]", "[2]", "does fine-tuning after QMeL help?"),
               ("[3]", "[R]", "does QMeL improve the measurement-only classifier?"),
               ("[3]", "[1]", "QMeL alone vs the normal VQC"),
               ("[3]", "[2]", "after QMeL, is a trainable circuit still needed?")]
METRICS = ["macro_f1", "roc_auc"]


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
    """theta = 0, scale = 1/(L+1)  ->  exactly the plain angle encoding."""
    return {"theta": onp.zeros(n_quantum_params(cfg)),
            "scale": onp.full((cfg.n_layers + 1, cfg.n_qubits), 1.0 / (cfg.n_layers + 1))}


def make_state_fn(cfg):
    dev = qml.device("default.qubit", wires=cfg.n_qubits)

    @qml.qnode(dev, interface="autograd")
    def _state(a, theta, scale):
        feature_map(a, theta, scale, cfg)
        return qml.state()

    return lambda prm, A: _state(pnp.array(A, requires_grad=False), prm["theta"], prm["scale"])


def frozen(prm):
    return {k_: pnp.array(v, requires_grad=False) for k_, v in prm.items()}


# ----------------------------------------------------------------------------------- data
def load_task(prefix: str, which: str, k: int | None = None, custom: list[str] | None = None):
    """Features: `qmel` = QMeL-greedy order, `mrmr` = mRMR order (both nested: top-k = first k)."""
    d = onp.load(prefix + ".npz", allow_pickle=False)
    info = json.load(open(prefix + ".json"))
    names = list(d["feature_names"])
    if custom:
        feats = list(custom)
    elif which == "qmel":
        feats = info[next(k_ for k_ in info if k_.startswith("QMeL_greedy_top_"))]
    else:
        feats = info["mRMR_ranking"]
    if k:
        if k > len(feats):
            raise ValueError(f"{os.path.basename(prefix)}: only {len(feats)} ranked '{which}' features; "
                             f"rerun `prepare_cic_iot_2023.py task --attack ... --k {k}`")
        feats = feats[:k]
    idx = [names.index(f) for f in feats]
    pick = lambda s: (d[f"X_{s}"][:, idx], d[f"y_{s}"].astype(int))
    (Xc, yc), (Xv, yv), (Xt, yt) = pick("train"), pick("val"), pick("test")
    return {"Xc": Xc, "yc": yc, "Xv": Xv, "yv": yv, "Xt": Xt, "yt": yt, "feats": feats}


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
def qmel_cost(aa, bb, ab, kind="hs", lam=2.0):
    """aa = tr rho^2, bb = tr sigma^2, ab = tr(rho sigma)."""
    if kind == "hs":
        return 1 - 0.5 * (aa + bb - 2 * ab)
    if kind == "lambda":
        return 1 - 0.5 * (aa + bb - 2 * lam * ab)
    if kind == "normalized":
        return ab / pnp.sqrt(aa * bb)
    raise ValueError(kind)


def train_qmel(cfg, A_tr, y_tr, A_va, y_va, args, seed, verbose=True):
    """Minimise the QMeL cost (--qmel-cost); keep the parameters with the best VALIDATION cost.

    theta = 0 has zero gradient (symmetry), so theta starts at N(0, init_std); the input scales start
    exactly at the angle encoding. `start` reports the cost of the angle encoding itself."""
    state_fn = make_state_fn(cfg)
    rng = onp.random.default_rng(seed)
    A, B = A_tr[y_tr == 1], A_tr[y_tr == -1]
    va_a, va_b = A_va[y_va == 1][: args.eval_rows], A_va[y_va == -1][: args.eval_rows]
    p0 = init_params(cfg)

    def val_terms(prm):
        aa, bb, ab = hs_terms(state_fn(frozen(prm), va_a), state_fn(frozen(prm), va_b))
        return {"tr_rho2": float(aa), "tr_sigma2": float(bb), "tr_rho_sigma": float(ab),
                "val_cost": float(qmel_cost(aa, bb, ab, args.qmel_cost, args.qmel_lambda)),
                "hs_cost": float(qmel_cost(aa, bb, ab, "hs"))}

    start = val_terms(p0)
    theta = pnp.array(rng.normal(0, args.qmel_init_std, n_quantum_params(cfg)), requires_grad=True)
    scale = pnp.array(p0["scale"], requires_grad=not args.no_input_scaling)
    opt = qml.AdamOptimizer(args.qmel_lr)
    best, best_p = start["val_cost"], p0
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
            return qmel_cost(aa, bb, ab, args.qmel_cost, args.qmel_lambda)

        if args.no_input_scaling:
            theta = opt.step(lambda t: cost(t, scale), theta)
        else:
            theta, scale = opt.step(cost, theta, scale)
        if step % args.eval_every == 0 or step == args.qmel_steps:
            cur = {"theta": onp.array(theta), "scale": onp.array(scale)}
            v = val_terms(cur)
            if v["val_cost"] < best:
                best, best_p = v["val_cost"], cur
            if verbose:
                print(f"    [QMeL:{args.qmel_cost}] step {step:4d}  val C={v['val_cost']:.4f}  tr(rho^2)={v['tr_rho2']:.3f}  "
                      f"tr(sigma^2)={v['tr_sigma2']:.3f}  tr(rho sigma)={v['tr_rho_sigma']:.3f}")
    return best_p, start, val_terms(best_p)


def fidelity_scores(cfg, prm, A_ref, y_ref, A, n_ref, seed):
    """f(x) = mean_a |<a|x>|^2 - mean_b |<b|x>|^2 with up to n_ref training states per class."""
    state_fn = make_state_fn(cfg)
    rng = onp.random.default_rng(seed)
    S = lambda X: onp.asarray(state_fn(frozen(prm), X))
    Ra, Rb = A_ref[y_ref == 1], A_ref[y_ref == -1]
    Ra = Ra[rng.choice(len(Ra), min(n_ref, len(Ra)), replace=False)]
    Rb = Rb[rng.choice(len(Rb), min(n_ref, len(Rb)), replace=False)]
    Sa, Sb, Sx = S(Ra), S(Rb), S(A)
    return onp.asarray(gram(Sx, Sa)).mean(1) - onp.asarray(gram(Sx, Sb)).mean(1)


# ----------------------------------------------------------------------------------- VQC
def train_vqc(cfg, prm, A_tr, y_tr, A_va, y_va, args, seed, train_map=False, steps=None):
    """VQC = feature map + StronglyEntanglingLayers + <Z0> + bias, trained with log-loss (Adam).

    train_map=False : feature map frozen at `prm`, only the block (w, b) is trained      ([1], [2])
    train_map=True  : feature map (theta, scale) trained together with the block, starting
                      from `prm` ([D], the QMeL map) or, if prm is None, next to the angle encoding ([E])
    The best checkpoint on VALIDATION macro-F1 is kept."""
    dev = qml.device("default.qubit", wires=cfg.n_qubits)

    @qml.qnode(dev, interface="autograd")
    def circuit(xq, w, theta, scale):
        feature_map(xq, theta, scale, cfg)
        qml.StronglyEntanglingLayers(w, wires=range(cfg.n_qubits))
        return qml.expval(qml.PauliZ(0))

    rng = onp.random.default_rng(seed + 1000)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=args.var_layers, n_wires=cfg.n_qubits)
    w = pnp.array(rng.normal(0, 0.1, shape), requires_grad=True)
    b = pnp.array(0.0, requires_grad=True)
    if train_map and prm is None:   # [E]: start where QMeL starts, next to the angle encoding
        theta = pnp.array(rng.normal(0, args.qmel_init_std, n_quantum_params(cfg)), requires_grad=True)
        scale = pnp.array(init_params(cfg)["scale"], requires_grad=not args.no_input_scaling)
    elif train_map:                 # [D]: start from the QMeL-trained map
        theta = pnp.array(prm["theta"], requires_grad=True)
        scale = pnp.array(prm["scale"], requires_grad=not args.no_input_scaling)
    else:
        theta, scale = (pnp.array(prm[k_], requires_grad=False) for k_ in ("theta", "scale"))
    opt = qml.AdamOptimizer(args.vqc_lr)

    def decision(w, b, theta, scale, X):
        return onp.asarray(circuit(pnp.array(X, requires_grad=False), w,
                                   pnp.array(theta, requires_grad=False),
                                   pnp.array(scale, requires_grad=False))) + float(b)

    def nll(w, b, theta, scale, X, y):
        p = pnp.clip(0.5 + y * (circuit(X, w, theta, scale) + b) / 2, 1e-6, 1.0)
        return -pnp.mean(pnp.log(p))

    best, best_state = -1.0, None
    for step in range(1, (steps or args.vqc_steps) + 1):
        i = rng.choice(len(A_tr), min(args.vqc_batch, len(A_tr)), replace=False)
        Xb, yb = pnp.array(A_tr[i], requires_grad=False), pnp.array(y_tr[i], requires_grad=False)
        if train_map and not args.no_input_scaling:
            w, b, theta, scale = opt.step(lambda *a: nll(*a, Xb, yb), w, b, theta, scale)
        elif train_map:
            w, b, theta = opt.step(lambda w_, b_, t_: nll(w_, b_, t_, scale, Xb, yb), w, b, theta)
        else:
            w, b = opt.step(lambda w_, b_: nll(w_, b_, theta, scale, Xb, yb), w, b)
        if step % args.eval_every == 0 or step == (steps or args.vqc_steps):
            f1 = f1_score(y_va, onp.where(decision(w, b, theta, scale, A_va) >= 0, 1, -1), average="macro")
            if f1 > best:
                best, best_state = f1, tuple(onp.array(v) for v in (w, b, theta, scale))
    w_, b_, t_, s_ = best_state
    return (lambda X: decision(w_, b_, t_, s_, X)), best, int(onp.prod(shape)) + 1


# ----------------------------------------------------------------------------------- classical refs
def tuned_classical(X_tr, y_tr, X_va, y_va, seed):
    out = {}
    grids = {"LogReg": [LogisticRegression(C=c, max_iter=2000) for c in (0.1, 1, 10)],
             "RF": [RandomForestClassifier(200, max_depth=d, random_state=seed, n_jobs=1) for d in (5, 10, None)]}
    for name, models in grids.items():
        fitted = [m.fit(X_tr, y_tr) for m in models]
        scores = [f1_score(y_va, m.predict(X_va), average="macro") for m in fitted]
        m = fitted[int(onp.argmax(scores))]
        out[name] = (lambda X, m=m: m.predict_proba(X)[:, 1] - 0.5)
    return out


def plot_gram(cfg, prm, A, y, path, title, n=20):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ia, ib = onp.flatnonzero(y == 1)[: n // 2], onp.flatnonzero(y == -1)[: n // 2]
    st = make_state_fn(cfg)(frozen(prm), A[onp.r_[ia, ib]])
    K = onp.asarray(gram(st, st))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im = ax.imshow(K, vmin=0, vmax=1, cmap="viridis")
    ax.axhline(len(ia) - .5, color="w"); ax.axvline(len(ia) - .5, color="w")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("attack | benign"); ax.set_ylabel("attack | benign")
    fig.colorbar(im, ax=ax, fraction=.046, label=r"$|\langle x|x'\rangle|^2$")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------------- one seed
def run_seed(data, args, seed, n_train, verbose=True, plot_dir=None):
    """Train and evaluate every arm for one (configuration, seed). Returns (rows, qmel_row)."""
    Xc, yc, Xv, yv, Xt, yt = (data[k_] for k_ in ("Xc", "yc", "Xv", "yv", "Xt", "yt"))
    k = Xc.shape[1]
    cfg = EmbeddingConfig(n_features=k, n_qubits=k, n_layers=args.layers, use_linear=False)
    rng = onp.random.default_rng(seed)
    idx = onp.concatenate([rng.permutation(onp.flatnonzero(yc == s))[:n_train] for s in (1, -1)])
    X_tr, y_tr = Xc[idx], yc[idx]
    lo, hi = onp.percentile(X_tr, 1, axis=0), onp.percentile(X_tr, 99, axis=0)
    A_tr, A_va, A_te = (to_angles(X, lo, hi) for X in (X_tr, Xv, Xt))

    t0 = time.time()
    p0 = init_params(cfg)
    p_q, start, end = train_qmel(cfg, A_tr, y_tr, A_va, yv, args, seed, verbose=verbose)
    if plot_dir:
        plot_gram(cfg, p0, A_te, yt, os.path.join(plot_dir, "gram_test_no_qmel.png"), "test Gram, angle encoding (no QMeL)")
        plot_gram(cfg, p_q, A_te, yt, os.path.join(plot_dir, "gram_test_qmel.png"), "test Gram, QMeL-trained feature map")

    scores = {}
    f1_, _, n_par = train_vqc(cfg, p0, A_tr, y_tr, A_va, yv, args, seed)
    scores[ARMS[0]] = f1_(A_te)
    f2_, _, _ = train_vqc(cfg, p_q, A_tr, y_tr, A_va, yv, args, seed)
    scores[ARMS[1]] = f2_(A_te)
    fd_, _, _ = train_vqc(cfg, p_q, A_tr, y_tr, A_va, yv, args, seed, train_map=True, steps=args.vqc_steps)
    scores[ARMS[2]] = fd_(A_te)
    fe_, _, _ = train_vqc(cfg, None, A_tr, y_tr, A_va, yv, args, seed, train_map=True,
                          steps=args.qmel_steps + args.vqc_steps)
    scores[ARMS[3]] = fe_(A_te)
    scores[ARMS[4]] = fidelity_scores(cfg, p0, A_tr, y_tr, A_te, args.n_ref, seed)
    scores[ARMS[5]] = fidelity_scores(cfg, p_q, A_tr, y_tr, A_te, args.n_ref, seed)
    for name, f in tuned_classical(A_tr, y_tr, A_va, yv, seed).items():
        scores[f"[C] {name} (same features)"] = f(A_te)

    n_fm = n_quantum_params(cfg) + (0 if args.no_input_scaling else (args.layers + 1) * k)
    rows = [{"seed": seed, "arm": arm, **metrics(yt, s)} for arm, s in scores.items()]
    qrow = {"seed": seed, "qmel_cost": args.qmel_cost, **{f"start_{k_}": v for k_, v in start.items()},
            **{f"best_{k_}": v for k_, v in end.items()},
            "vqc_params": n_par, "feature_map_params": n_fm, "seconds": time.time() - t0}
    return rows, qrow


# ----------------------------------------------------------------------------------- statistics
def wilcoxon_p(d):
    d = onp.asarray(d, dtype=float)
    d = d[~onp.isnan(d)]
    if len(d) < 2 or onp.allclose(d, 0):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def holm(ps):
    ps = onp.asarray(ps, dtype=float)
    order, m, out, running = onp.argsort(ps), len(ps), onp.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * ps[i])
        out[i] = min(1.0, running)
    return out


def arm_of(tag):
    return next(a for a in ARMS if a.startswith(tag))


def paired_comparisons(df, keys=()):
    """Per configuration (keys) and comparison: mean diff, wins, Wilcoxon p over seeds, for each metric."""
    out = []
    groups = df.groupby(list(keys)) if keys else [((), df)]
    for g, sub in groups:
        g = g if isinstance(g, tuple) else (g,)
        for a, b, q in COMPARISONS:
            row = dict(zip(keys, g)) | {"comparison": f"{a} - {b}", "question": q}
            for m in METRICS:
                piv = sub.pivot(index="seed", columns="arm", values=m)
                if arm_of(a) not in piv.columns or arm_of(b) not in piv.columns:
                    d = onp.array([])           # arm not run in this configuration (e.g. older results)
                else:
                    d = (piv[arm_of(a)] - piv[arm_of(b)]).dropna().to_numpy()
                if len(d) == 0:
                    row |= {f"{m}_diff": onp.nan, f"{m}_std": onp.nan, f"{m}_wins": "0/0", f"{m}_p": onp.nan}
                    continue
                row |= {f"{m}_diff": d.mean(), f"{m}_std": d.std(ddof=1) if len(d) > 1 else 0.0,
                        f"{m}_wins": f"{(d > 0).sum()}/{len(d)}", f"{m}_p": wilcoxon_p(d)}
            out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------- CLI
def add_model_args(p):
    p.add_argument("--layers", type=int, default=2, help="feature-map layers L (data is re-uploaded L+1 times)")
    p.add_argument("--var-layers", type=int, default=2, help="StronglyEntanglingLayers in the VQC")
    p.add_argument("--qmel-steps", type=int, default=300)
    p.add_argument("--qmel-batch", type=int, default=0, help="rows per class per QMeL step (0 = full batch)")
    p.add_argument("--qmel-lr", type=float, default=0.03)
    p.add_argument("--qmel-cost", choices=["hs", "normalized", "lambda"], default="hs",
                   help="hs = Lloyd et al.; normalized = tr(rho sigma)/sqrt(tr rho^2 tr sigma^2); lambda = weighted overlap")
    p.add_argument("--qmel-lambda", type=float, default=2.0, help="overlap weight for --qmel-cost lambda")
    p.add_argument("--qmel-init-std", type=float, default=0.1, help="theta starts at N(0, std) (theta=0 has zero gradient)")
    p.add_argument("--no-input-scaling", action="store_true", help="ablation: freeze the input scales")
    p.add_argument("--vqc-steps", type=int, default=300)
    p.add_argument("--vqc-batch", type=int, default=32)
    p.add_argument("--vqc-lr", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-rows", type=int, default=200, help="val rows per class for the QMeL val cost")
    p.add_argument("--n-ref", type=int, default=200, help="reference training states per class (fidelity clf)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="prefix of the .npz/.json, e.g. prepared/tasks/Spoofing_vs_Benign")
    p.add_argument("--features", choices=["qmel", "mrmr"], default="qmel")
    p.add_argument("--k", type=int, default=None, help="qubits = number of features (first k of the ranking)")
    p.add_argument("--custom-features", nargs="*", default=None)
    p.add_argument("--n-train", type=int, default=200, help="training rows per class")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default=None)
    add_model_args(p)
    args = p.parse_args()

    data = load_task(args.task, args.features, args.k, args.custom_features)
    k = len(data["feats"])
    tag = ("_noscale" if args.no_input_scaling else "") + ("" if args.qmel_cost == "hs" else f"_{args.qmel_cost}")
    out = args.out or os.path.join("results", f"{os.path.basename(args.task)}_{args.features}_k{k}_n{args.n_train}{tag}")
    os.makedirs(out, exist_ok=True)
    print(f"task {os.path.basename(args.task)} | features ({args.features}): {data['feats']} | {k} qubits | "
          f"{args.n_train} train rows/class | QMeL cost: {args.qmel_cost}")

    rows, qrows = [], []
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        r, q = run_seed(data, args, seed, args.n_train, plot_dir=out if seed == args.seeds[0] else None)
        rows += r
        qrows.append(q)
        print(f"  test macro-F1: " + " | ".join(f"{x['arm'].split(']')[0]}] {x['macro_f1']:.4f}" for x in r)
              + f"   ({q['seconds']:.0f}s)")

    df, dq = pd.DataFrame(rows), pd.DataFrame(qrows)
    df.to_csv(os.path.join(out, "results_per_seed.csv"), index=False)
    dq.to_csv(os.path.join(out, "qmel_val_terms.csv"), index=False)
    summ = df.groupby("arm", sort=False)[["macro_f1", "acc", "recall_DR", "FPR", "roc_auc"]].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(out, "summary.csv"))
    dc = paired_comparisons(df)
    dc.to_csv(os.path.join(out, "comparisons.csv"), index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 60)
    print(f"\n=== test metrics, mean/std over {len(args.seeds)} seeds ===\n{summ.to_string()}")
    print(f"\n=== QMeL ({args.qmel_cost}) on validation: start (angle encoding) -> best ===")
    print(dq[["seed", "start_val_cost", "best_val_cost", "start_hs_cost", "best_hs_cost", "start_tr_rho_sigma",
              "best_tr_rho_sigma", "start_tr_sigma2", "best_tr_sigma2"]].round(4).to_string(index=False))
    print("\n=== paired differences over seeds (positive = first arm better; p = Wilcoxon two-sided) ===")
    show = ["comparison", "question"] + [f"{m}_{s}" for m in METRICS for s in ("diff", "wins", "p")]
    print(dc[show].round(4).to_string(index=False))
    print(f"\nVQC block params: {dq.vqc_params.iloc[0]} ([1], [2], [D], [E]); feature-map params: "
          f"{dq.feature_map_params.iloc[0]} (QMeL in [2]/[3], QMeL then classification loss in [D], "
          f"classification loss in [E]); "
          f"train rows: {2 * args.n_train}\nnote: with n seeds the smallest possible Wilcoxon p is 2/2^n "
          f"(5 seeds -> 0.0625, 10 seeds -> 0.002)\nsaved to {out}/")


if __name__ == "__main__":
    main()