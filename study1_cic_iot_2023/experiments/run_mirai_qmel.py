"""
Does QMeL pre-training of the feature map help a VQC detect Mirai on CIC-IoT-2023?

Arms (same circuit, same qubits, same layers, same data, same seeds):
  A  VQC / random_frozen   : fixed random feature map, only the variational block is trained
  B  VQC / end2end         : feature map + variational block trained jointly (classification loss)
  C  VQC / qmel_frozen     : feature map pre-trained with QMeL (Hilbert-Schmidt), then frozen
  D  VQC / qmel_finetune   : QMeL pre-training, then all fine-tuned
  E  QMeL fidelity classifier (no variational block at all; Lloyd's optimal l2 measurement)
  F  classical references  : logistic regression, RBF-SVM, random forest on the SAME features

Usage
  python experiments/run_mirai_qmel.py --synthetic                         # smoke test
  python experiments/run_mirai_qmel.py --csv-dir /data/CICIoT2023/CSV --max-files 10
  python experiments/run_mirai_qmel.py --csv-dir ... --negative DDoS-UDP_Flood   # a harder task
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as onp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root (shared qmel/)

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from qmel import VQC, EmbeddingConfig, FidelityClassifier, QMeLEmbedding, gram, ids_metrics  # noqa: E402
from qmel.data import SUSPECT_FEATURES, load_cic_iot_2023, prepare_splits, synthetic_mirai_like  # noqa: E402


def plot_gram(emb: QMeLEmbedding, X, y, path, title, n=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ia, ib = onp.where(y == 1)[0][:n // 2], onp.where(y == -1)[0][:n // 2]
    idx = onp.concatenate([ia, ib])
    S = emb.embed(X[idx])
    K = onp.asarray(gram(S, S))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im = ax.imshow(K, vmin=0, vmax=1, cmap="viridis")
    ax.axhline(len(ia) - .5, color="w", lw=1); ax.axvline(len(ia) - .5, color="w", lw=1)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("attack | benign"); ax.set_ylabel("attack | benign")
    fig.colorbar(im, ax=ax, fraction=.046, label=r"$|\langle x|x'\rangle|^2$")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_seed(data, args, seed, outdir):
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    d = Xtr.shape[1]
    cfg = EmbeddingConfig(n_features=d, n_qubits=args.qubits, n_layers=args.emb_layers,
                          use_linear=not args.no_linear)
    res = {}

    # ---- QMeL pre-training ------------------------------------------------------
    t0 = time.time()
    qm = QMeLEmbedding(cfg, seed=seed, lr=args.qmel_lr, l2=args.l2)
    if seed == args.seeds[0]:
        plot_gram(qm, Xte, yte, os.path.join(outdir, "gram_test_before.png"), "Test Gram, untrained embedding")
    qm.fit(Xtr, ytr, steps=args.qmel_steps, batch_size=args.qmel_batch, X_val=Xva, y_val=yva,
           log_every=max(args.qmel_steps // 8, 1))
    qmel_time = time.time() - t0
    if seed == args.seeds[0]:
        plot_gram(qm, Xte, yte, os.path.join(outdir, "gram_test_after.png"), "Test Gram, QMeL-trained embedding")
    hs = {"train_cost": qm.cost(Xtr, ytr), "test_cost": qm.cost(Xte, yte), **{f"test_{k}": v for k, v in qm.terms(Xte, yte).items()}}
    print("[QMeL] final:", json.dumps({k: round(v, 4) for k, v in hs.items()}))

    fc = FidelityClassifier(qm, n_ref=args.n_ref, seed=seed).fit(Xtr, ytr)
    res["E_qmel_fidelity"] = ids_metrics(yte, fc.decision_function(Xte))

    # ---- VQC arms -----------------------------------------------------------------
    arms = {"A_vqc_random_frozen": "random_frozen", "B_vqc_end2end": "end2end",
            "C_vqc_qmel_frozen": "qmel_frozen", "D_vqc_qmel_finetune": "qmel_finetune"}
    n_params = {}
    for name, mode in arms.items():
        m = VQC(cfg, n_var_layers=args.var_layers, mode=mode, seed=seed, lr=args.vqc_lr,
                emb_params=qm.params if mode.startswith("qmel") else None)
        m.fit(Xtr, ytr, steps=args.vqc_steps, batch_size=args.vqc_batch, X_val=Xva, y_val=yva,
              log_every=max(args.vqc_steps // 4, 1))
        res[name] = ids_metrics(yte, m.decision_function(Xte))
        n_params[name] = m.n_trainable()

    # ---- classical references on the same features ---------------------------------
    for name, clf in {"F_logreg": LogisticRegression(max_iter=2000),
                      "F_svm_rbf": SVC(random_state=seed),
                      "F_random_forest": RandomForestClassifier(200, random_state=seed, n_jobs=-1)}.items():
        clf.fit(Xtr, ytr)
        s = clf.decision_function(Xte) if hasattr(clf, "decision_function") else clf.predict_proba(Xte)[:, 1] - .5
        res[name] = ids_metrics(yte, s)

    for r in res.values():
        r["seed"] = seed
    return res, hs, n_params, qmel_time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv-dir"); p.add_argument("--synthetic", action="store_true")
    p.add_argument("--max-files", type=int, default=5)
    p.add_argument("--positive", default="Mirai")
    p.add_argument("--negative", nargs="+", default=["BenignTraffic"])
    p.add_argument("--keep-suspect", action="store_true", help="keep IAT/Number/Weight (likely shortcut features)")
    p.add_argument("--n-train", type=int, default=300, help="per class")
    p.add_argument("--n-val", type=int, default=150, help="per class")
    p.add_argument("--n-test", type=int, default=1000, help="per class")
    p.add_argument("--select-k", type=int, default=8)
    p.add_argument("--pca-k", type=int, default=None)
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--emb-layers", type=int, default=3)
    p.add_argument("--var-layers", type=int, default=2)
    p.add_argument("--no-linear", action="store_true", help="no classical W layer (needs pca-k == qubits)")
    p.add_argument("--l2", type=float, default=0.0)
    p.add_argument("--qmel-steps", type=int, default=300)
    p.add_argument("--qmel-batch", type=int, default=16)
    p.add_argument("--qmel-lr", type=float, default=0.01)
    p.add_argument("--vqc-steps", type=int, default=200)
    p.add_argument("--vqc-batch", type=int, default=32)
    p.add_argument("--vqc-lr", type=float, default=0.02)
    p.add_argument("--n-ref", type=int, default=200)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="results/mirai_qmel")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.synthetic:
        df = synthetic_mirai_like(seed=0)
    else:
        assert args.csv_dir, "--csv-dir or --synthetic required"
        df = load_cic_iot_2023(args.csv_dir, args.positive, tuple(args.negative), max_files=args.max_files)
    print(df["label"].value_counts().to_string())

    rows, hs_all, meta = [], [], {}
    for seed in args.seeds:
        print(f"\n================ seed {seed} ================")
        data = prepare_splits(df, args.n_train, args.n_val, args.n_test, drop=None if args.keep_suspect else SUSPECT_FEATURES,
                              select_k=args.select_k, pca_k=args.pca_k, seed=seed)
        res, hs, n_params, t = run_seed(data, args, seed, args.out)
        for arm, r in res.items():
            rows.append({"arm": arm, **r})
        hs_all.append({"seed": seed, **hs, "qmel_seconds": t})
        meta = {"features": data["feature_names"], "n_trainable": n_params, "args": vars(args)}

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(args.out, "results_per_seed.csv"), index=False)
    pd.DataFrame(hs_all).to_csv(os.path.join(args.out, "qmel_costs.csv"), index=False)
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)

    cols = ["acc", "f1", "recall_DR", "FPR", "roc_auc", "pr_auc"]
    summary = df_res.groupby("arm")[cols].agg(["mean", "std"]).round(4)
    summary.to_csv(os.path.join(args.out, "summary.csv"))
    pd.set_option("display.width", 200)
    print("\n=== test metrics (mean / std over seeds) ===")
    print(summary.to_string())
    print("\n=== QMeL Hilbert-Schmidt costs ===")
    print(pd.DataFrame(hs_all).round(4).to_string(index=False))
    print("\ntrainable params per arm:", meta["n_trainable"], " | train samples:", 2 * args.n_train)


if __name__ == "__main__":
    main()
