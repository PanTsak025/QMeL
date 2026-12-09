"""
STEP 4 - Quantum Recon expert vs parameter-matched classical models, at the FROZEN configuration (DECISIONS.md D27, D28).

Frozen configuration (D27): per-source 10 s windows, k = 5, features D16 (full) with inputs D18, D15 for BoT-IoT,
chronological splits D19, alarm threshold = label-free 99th percentile of the monitored network's unlabelled
traffic at attack prevalence p = 0.1% (D25; 20 draws), source threshold reported alongside.

Settings (D28):
  pooled           train BoT-IoT + ToN-IoT, test on both test periods + UNSW-NB15 (false alarms only)
  leave-one-out    train ToN-IoT only, test on ALL BoT-IoT windows (the cross-dataset comparison) + UNSW-NB15

Models (D28), all trained on IDENTICAL rows (balanced, at most --cap windows per class per dataset):
  Q-VQC     5 qubits, one feature per qubit (angles in [0, pi]), feature map with L = 1 (data uploaded twice,
            per-upload input scales, ZZ + RY) + 2 StronglyEntanglingLayers + <Z0> + bias,
            all trained end-to-end on the log-loss  ->  9 + 10 + 30 + 1 = 50 parameters
  Q-QMeL    the same kind of feature map with L = 3 (27 + 20 = 47 parameters), trained with the QMeL cost
            (--qmel-cost, default "normalized" = tr(rho sigma) / sqrt(tr rho^2 tr sigma^2), Study 1: the Hilbert-
            Schmidt cost can be lowered by tightening the classes without separating them), read out with the
            fidelity classifier f(x) = mean_a |<a|x>|^2 - mean_b |<b|x>|^2 (--n-ref states per class, no trained params)
  MLP-50    1 tanh hidden layer of 7 units (50 parameters), Step 3 grid; RF and LogReg as references
Feature map, angle scaling and QMeL cost are those of Study 1 (study1_cic_iot_2023/experiments/run_qmel_task.py).
Quantum checkpoints are selected on validation (VQC: validation AUC; QMeL: validation QMeL cost); classical
hyper-parameters on validation AUC (Step 3 grid).

Usage (from study2_crossdataset/), quick check first, then the full run:
    python step4_quantum_expert.py --seeds 0 --out results/step4_check
    python step4_quantum_expert.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (shared qmel/)
from qmel.embedding import EmbeddingConfig, gram, n_quantum_params  # noqa: E402
from qmel.metric_learning import hs_terms  # noqa: E402
from step3_classical_baselines import (FEATURE_SETS, balanced_sample, chrono_split, load_windows,  # noqa: E402
                                       model_grid, safe_auc)
from step3d_prevalence_and_pooling import load_unlabelled, mixture_threshold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FEATS = FEATURE_SETS["full"]                                     # D27: frozen feature set
SETTINGS = {"pooled": ["BoT-IoT", "ToN-IoT"], "leave-one-out": ["ToN-IoT"]}


# ----------------------------------------------------------------------------------- feature map (Study 1)
def feature_map(a, theta, scale, cfg):
    """Lloyd-style map with per-upload input scales. a: (B, k) angles in [0, pi]."""
    n, L = cfg.n_qubits, cfg.n_layers
    t = 0
    for l in range(L):
        for i in range(n):
            qml.RX(scale[l, i] * a[..., i], wires=i)
        for i in range(n - 1):
            qml.IsingZZ(theta[t], wires=[i, i + 1]); t += 1
        for i in range(n):
            qml.RY(theta[t], wires=i); t += 1
    for i in range(n):
        qml.RX(scale[L, i] * a[..., i], wires=i)


def init_map(cfg, rng, std=0.1):
    """theta ~ N(0, std) (theta = 0 has zero gradient), scale = 1/(L+1) -> starts next to plain angle encoding."""
    return (pnp.array(rng.normal(0, std, n_quantum_params(cfg)), requires_grad=True),
            pnp.array(np.full((cfg.n_layers + 1, cfg.n_qubits), 1.0 / (cfg.n_layers + 1)), requires_grad=True))


def to_angles(X, lo, hi):
    """Each feature to [0, pi] with the 1st/99th percentile of the TRAINING rows (clipped), as in Study 1."""
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.pi * np.clip((X - lo) / span, 0.0, 1.0)


def batched(fn, A, chunk=4096):
    return np.concatenate([np.asarray(fn(A[i:i + chunk])) for i in range(0, len(A), chunk)]) if len(A) else np.array([])


# ----------------------------------------------------------------------------------- Q-VQC
def train_vqc(A_tr, y_tr, A_va, y_va, args, seed):
    cfg = EmbeddingConfig(n_features=5, n_qubits=5, n_layers=args.vqc_map_layers, use_linear=False)
    dev = qml.device("default.qubit", wires=5)

    @qml.qnode(dev, interface="autograd")
    def circuit(a, w, theta, scale):
        feature_map(a, theta, scale, cfg)
        qml.StronglyEntanglingLayers(w, wires=range(5))
        return qml.expval(qml.PauliZ(0))

    rng = np.random.default_rng(seed + 1000)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=args.var_layers, n_wires=5)
    w = pnp.array(rng.normal(0, 0.1, shape), requires_grad=True)
    b = pnp.array(0.0, requires_grad=True)
    theta, scale = init_map(cfg, rng)
    n_params = int(w.size + 1 + theta.size + scale.size)
    opt = qml.AdamOptimizer(args.vqc_lr)

    def nll(w, b, theta, scale, X, y):
        p = pnp.clip(0.5 + y * (circuit(X, w, theta, scale) + b) / 2, 1e-6, 1.0)
        return -pnp.mean(pnp.log(p))

    def scorer(state):
        w_, b_, t_, s_ = (pnp.array(v, requires_grad=False) for v in state)
        return lambda A: batched(lambda a: circuit(pnp.array(a, requires_grad=False), w_, t_, s_) + float(b_), A)

    va = np.r_[np.flatnonzero(y_va == 1)[:args.eval_rows], np.flatnonzero(y_va == -1)[:args.eval_rows]]
    best, best_state = -1.0, None
    for step in range(1, args.vqc_steps + 1):
        i = rng.choice(len(A_tr), min(args.vqc_batch, len(A_tr)), replace=False)
        Xb, yb = pnp.array(A_tr[i], requires_grad=False), pnp.array(y_tr[i], requires_grad=False)
        w, b, theta, scale = opt.step(lambda *a: nll(*a, Xb, yb), w, b, theta, scale)
        if step % args.eval_every == 0 or step == args.vqc_steps:
            state = tuple(np.array(v) for v in (w, b, theta, scale))
            auc = safe_auc(y_va[va], scorer(state)(A_va[va]))
            if auc > best:
                best, best_state = auc, state
    return scorer(best_state), {"n_params": n_params, "val_AUC_sel": best}


# ----------------------------------------------------------------------------------- Q-QMeL
def qmel_cost(aa, bb, ab, kind):
    return 1 - 0.5 * (aa + bb - 2 * ab) if kind == "hs" else ab / pnp.sqrt(aa * bb)


def train_qmel(A_tr, y_tr, A_va, y_va, args, seed):
    cfg = EmbeddingConfig(n_features=5, n_qubits=5, n_layers=args.qmel_map_layers, use_linear=False)
    dev = qml.device("default.qubit", wires=5)

    @qml.qnode(dev, interface="autograd")
    def state(a, theta, scale):
        feature_map(a, theta, scale, cfg)
        return qml.state()

    rng = np.random.default_rng(seed)
    theta, scale = init_map(cfg, rng)
    n_params = int(theta.size + scale.size)
    A, B = A_tr[y_tr == 1], A_tr[y_tr == -1]
    va_a, va_b = A_va[y_va == 1][:args.eval_rows], A_va[y_va == -1][:args.eval_rows]
    opt = qml.AdamOptimizer(args.qmel_lr)

    def terms(t, s, Xa, Xb):
        return hs_terms(state(Xa, t, s), state(Xb, t, s))

    def val_terms(t, s):
        t, s = pnp.array(t, requires_grad=False), pnp.array(s, requires_grad=False)
        aa, bb, ab = terms(t, s, va_a, va_b)
        return float(qmel_cost(aa, bb, ab, args.qmel_cost)), {"tr_rho2": float(aa), "tr_sigma2": float(bb),
                                                               "tr_rho_sigma": float(ab)}

    best, start_terms = val_terms(theta, scale)
    best_p = (np.array(theta), np.array(scale))
    for step in range(1, args.qmel_steps + 1):
        Xa = A[rng.choice(len(A), min(args.qmel_batch, len(A)), replace=False)]
        Xb = B[rng.choice(len(B), min(args.qmel_batch, len(B)), replace=False)]
        theta, scale = opt.step(lambda t, s: qmel_cost(*terms(t, s, Xa, Xb), args.qmel_cost), theta, scale)
        if step % args.eval_every == 0 or step == args.qmel_steps:
            c, _ = val_terms(theta, scale)
            if c < best:
                best, best_p = c, (np.array(theta), np.array(scale))
    _, end_terms = val_terms(*best_p)
    t_, s_ = (pnp.array(v, requires_grad=False) for v in best_p)
    S = lambda X: batched(lambda a: state(pnp.array(a, requires_grad=False), t_, s_), X)
    r = np.random.default_rng(seed + 7)
    Sa = S(A[r.choice(len(A), min(args.n_ref, len(A)), replace=False)])
    Sb = S(B[r.choice(len(B), min(args.n_ref, len(B)), replace=False)])

    def score(X):
        Sx = S(X)
        return np.asarray(gram(Sx, Sa)).mean(1) - np.asarray(gram(Sx, Sb)).mean(1)

    geo = {f"start_{k}": v for k, v in start_terms.items()} | {f"end_{k}": v for k, v in end_terms.items()}
    return score, {"n_params": n_params, "val_cost_sel": best, **geo}


# ----------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fp-only", nargs="*", default=["UNSW-NB15"])
    p.add_argument("--exclude-attacker-benign", nargs="*", default=["BoT-IoT"])            # D15
    p.add_argument("--window", type=int, default=10)                                       # D27
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--prevalence", type=float, default=0.001)                              # D27
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--cap", type=int, default=1000, help="training windows per class PER DATASET (D28)")
    p.add_argument("--max-unlabelled", type=int, default=50000,
                   help="max benign windows per target in the label-free mixture (random, seeded; D28)")
    p.add_argument("--vqc-map-layers", type=int, default=1)
    p.add_argument("--var-layers", type=int, default=2)
    p.add_argument("--vqc-steps", type=int, default=300)
    p.add_argument("--vqc-batch", type=int, default=64)
    p.add_argument("--vqc-lr", type=float, default=0.05)
    p.add_argument("--qmel-map-layers", type=int, default=3)
    p.add_argument("--qmel-cost", choices=["normalized", "hs"], default="normalized")
    p.add_argument("--qmel-steps", type=int, default=300)
    p.add_argument("--qmel-batch", type=int, default=64, help="rows per class per QMeL step")
    p.add_argument("--qmel-lr", type=float, default=0.03)
    p.add_argument("--n-ref", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-rows", type=int, default=1000, help="validation rows per class for checkpoint selection")
    p.add_argument("--mlp-hidden", type=int, default=7)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--classical-inputs", choices=["zscore", "angles"], default="zscore",
                help="D29 control: 'angles' feeds the classical models the SAME clipped [0, pi] inputs as the circuits")
    p.add_argument("--skip-quantum", action="store_true", help="train only the classical models (D29 control)")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results/step4")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    qt = 1 - args.fpr_target
    train_sets = ["BoT-IoT", "ToN-IoT"]

    data, unl = {}, {}
    for name in train_sets + args.fp_only:
        W, X, _ = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name] = (W, X[FEATS].to_numpy(float))
        Xu, att, t_u = load_unlabelled(args.prepared, name, args.window, name in args.exclude_attacker_benign)
        data[name + "_unl"] = (Xu[FEATS].to_numpy(float), att, t_u)

    rows, geo_rows = [], []
    t0 = time.time()
    for setting in args.settings:
        src = SETTINGS[setting]
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            tr_X, tr_y, va_X, va_y = [], [], [], []
            for d in src:
                W, X = data[d]
                tr = balanced_sample(W.index[(W.part == "train") & (W.y == 1)].to_numpy(),
                                     W.index[(W.part == "train") & (W.y == 0)].to_numpy(), args.cap, rng)
                va = W.index[W.part == "val"].to_numpy()
                tr_X.append(X[tr]); tr_y.append(W.y.to_numpy()[tr]); va_X.append(X[va]); va_y.append(W.y.to_numpy()[va])
            Xtr, ytr, Xva, yva = np.vstack(tr_X), np.concatenate(tr_y), np.vstack(va_X), np.concatenate(va_y)

            # input pipelines fitted on the training rows only: z-scores (classical), angles (quantum)
            sc = StandardScaler().fit(Xtr)
            lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
            Q = lambda X: to_angles(X, lo, hi)
            ytr_pm, yva_pm = 2 * ytr - 1, 2 * yva - 1

            scorers, info = {}, {}
            for mname, cands in model_grid(seed, args.mlp_hidden).items():
                CI = sc.transform if args.classical_inputs == "zscore" else Q              # D29 control
                fitted = [m.fit(CI(Xtr), ytr) for m in cands]
                vauc = [safe_auc(yva, m.predict_proba(CI(Xva))[:, 1]) for m in fitted]
                m = fitted[int(np.nanargmax(vauc))]
                name = {"MLP": "MLP-50"}.get(mname, mname)
                scorers[name] = (lambda X, m=m, CI=CI: m.predict_proba(CI(X))[:, 1])
                info[name] = {"n_params": (sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_))
                              if mname == "MLP" else np.nan}
            tq = time.time()
            if not args.skip_quantum:
                f, inf = train_vqc(Q(Xtr), ytr_pm, Q(Xva), yva_pm, args, seed)
                scorers["Q-VQC"], info["Q-VQC"] = (lambda X, f=f: f(Q(X))), inf
                f, inf = train_qmel(Q(Xtr), ytr_pm, Q(Xva), yva_pm, args, seed)
                scorers["Q-QMeL"], info["Q-QMeL"] = (lambda X, f=f: f(Q(X))), inf
                geo_rows.append({"setting": setting, "seed": seed, **inf})
            tq = time.time() - tq

            for mname, score in scorers.items():
                thr_src = float(np.quantile(score(Xva)[yva == 0], qt))
                for tgt in train_sets + args.fp_only:
                    in_src = tgt in src
                    W, X = data[tgt]
                    sel = (W.part == "test").to_numpy() if in_src else np.ones(len(W), bool)
                    Ws, s = W[sel], score(X[sel])
                    has_pos = tgt in train_sets
                    pos = s[(Ws.y == 1).to_numpy()] if has_pos else np.array([])
                    udp = s[Ws.udp_scan_dom.to_numpy()] if has_pos else np.array([])
                    neg = s[((Ws.y == 0) & Ws.clean).to_numpy()]
                    Xu, att, t_u = data[tgt + "_unl"]
                    keep = t_u >= Ws.win_start_ms.min() if in_src else np.ones(len(Xu), bool)
                    r = np.random.default_rng([seed, 99])
                    ben = np.flatnonzero(keep & ~att)
                    ben = r.choice(ben, min(len(ben), args.max_unlabelled), replace=False)
                    ia = np.flatnonzero(keep & att)
                    s_ben = score(Xu[ben])
                    s_att = score(Xu[ia]) if len(ia) else np.array([])
                    lf = [mixture_threshold(s_ben, s_att, args.prevalence, r, qt)[0] for _ in range(args.draws)]
                    auc = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) \
                        if len(pos) and len(neg) else np.nan
                    rec = lambda t: float((pos > t).mean()) if len(pos) else np.nan
                    rec_u = lambda t: float((udp > t).mean()) if len(udp) >= 30 else np.nan
                    fpr = lambda t: float((neg > t).mean())
                    rows.append({"setting": setting, "target": tgt,
                                 "role": ("seen (test period)" if in_src else "unseen") + ("" if has_pos else ", false alarms only"),
                                 "model": mname, "seed": seed, "n_params": info[mname]["n_params"], "AUC": auc,
                                 "recall|source": rec(thr_src), "FPR|source": fpr(thr_src),
                                 "recall|labelfree": float(np.mean([rec(t) for t in lf])),
                                 "recall_udp|labelfree": float(np.mean([rec_u(t) for t in lf])),
                                 "FPR|labelfree": float(np.mean([fpr(t) for t in lf]))})
            print(f"  [{setting}] seed {seed} done (quantum training {tq:.0f}s, total {time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step4_results_per_seed.csv"), index=False)
    G = pd.DataFrame(geo_rows)
    G.to_csv(os.path.join(args.out, "step4_qmel_geometry.csv"), index=False)
    keys = ["setting", "target", "role", "model"]
    cols = ["n_params", "AUC", "recall|source", "FPR|source", "recall|labelfree", "recall_udp|labelfree", "FPR|labelfree"]
    S = R.groupby(keys, sort=False)[cols].agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(args.out, "step4_summary.csv"))
    print(f"\n=== STEP 4 (frozen configuration D27; mean / std over {len(args.seeds)} seeds; "
          f"label-free threshold at p = {args.prevalence:g}, {args.draws} draws) ===")
    print(S.to_string())
    if len(G):
        print("\n=== Q-QMeL geometry on validation (start = angle-encoding-like map, end = selected checkpoint) ===")
        print(G.groupby("setting").mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    # per-seed paired view of the primary endpoint (D28): leave-one-out, target BoT-IoT, label-free recall
    P = R[(R.setting == "leave-one-out") & (R.target == "BoT-IoT")].pivot(index="seed", columns="model",
                                                                         values="recall|labelfree")
    if len(P):
        print("\n=== Primary endpoint per seed: leave-one-out ToN -> BoT, recall under the label-free threshold ===")
        print(P.round(3).to_string())
    json.dump({**vars(args), "features": FEATS}, open(os.path.join(args.out, "step4_settings.json"), "w"),
              indent=2, default=str)
    print(f"\nsaved {args.out}/step4_results_per_seed.csv, step4_summary.csv, step4_qmel_geometry.csv, step4_settings.json")


if __name__ == "__main__":
    main()