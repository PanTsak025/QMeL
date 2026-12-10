"""
STEP 5b - Single confirmation run on CIDDS-001 with the FROZEN pipeline (DECISIONS.md D27, D31 + amendment).

Nothing is tuned on the confirmation dataset: models, features, inputs, training rows, seeds and the threshold rule are exactly
those of Step 4 (models trained on BoT-IoT + ToN-IoT, "pooled", and on ToN-IoT only, "ToN-only"). CIDDS-001 is
used ONLY as an unseen test network:
  recall      on its SCAN windows (>= k Recon flows from the source in the window), overall and per Recon variant
              (portScan, pingScan: dominant attack label of the window; pingScan is absent from BoT/ToN training)
  FPR         on its clean benign windows
  thresholds  label-free (99th percentile of an unlabelled target mixture with attack prevalence 0.1%, D25) and source
Models: Q-VQC, Q-QMeL (Step 4 definitions), MLP-50, LogReg, RF, Fourier-additive (Step 4b surrogate, 21 params).

Inputs: windows from Step 2b run on the flows of step5_cidds_to_netflow.py:
    python step2b_window_features.py --csv prepared/NF-CIDDS-001.csv --names CIDDS-001 --windows 10
Usage (from study2_crossdataset/):
    python step5b_confirm.py
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    import step4_quantum_expert as s4
except ImportError:                                           # the file may have been saved with a plural name
    import step4_quantum_experts as s4
from step3_classical_baselines import FEATURE_SETS, balanced_sample, chrono_split, load_windows, model_grid, safe_auc
from step3d_prevalence_and_pooling import load_unlabelled, mixture_threshold
from step4b_classical_surrogate import fourier

FEATS = FEATURE_SETS["full"]
SETTINGS = {"pooled": ["BoT-IoT", "ToN-IoT"], "ToN-only": ["ToN-IoT"]}


def window_variant(flows_csv, w, k):
    """Dominant attack label of every (source, window) from the converted flow file (step5_cidds_to_netflow.py)."""
    F = pd.read_csv(flows_csv, usecols=["IPV4_SRC_ADDR", "FLOW_START_MILLISECONDS", "Attack"])
    F = F[~F.Attack.astype(str).str.contains("benign", case=False)]
    F["win"] = F.FLOW_START_MILLISECONDS // (w * 1000)
    V = F.groupby(["IPV4_SRC_ADDR", "win"]).Attack.agg(lambda a: a.value_counts().index[0]).rename("variant")
    return V.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="CIDDS-001")
    p.add_argument("--flows-csv", default="prepared/NF-CIDDS-001.csv")
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--exclude-attacker-benign", nargs="*", default=["BoT-IoT"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--prevalence", type=float, default=0.001)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--cap", type=int, default=1000)
    p.add_argument("--max-unlabelled", type=int, default=50000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--skip-quantum", action="store_true")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results/step5_cidds")
    # Step 4 circuit hyper-parameters (frozen; same defaults as step4_quantum_expert.py)
    for a, v in (("vqc-map-layers", 1), ("var-layers", 2), ("vqc-steps", 300), ("vqc-batch", 64), ("qmel-map-layers", 3),
                 ("qmel-steps", 300), ("qmel-batch", 64), ("n-ref", 200), ("eval-every", 25), ("eval-rows", 1000),
                 ("mlp-hidden", 7)):
        p.add_argument(f"--{a}", type=int, default=v)
    p.add_argument("--vqc-lr", type=float, default=0.05)
    p.add_argument("--qmel-lr", type=float, default=0.03)
    p.add_argument("--qmel-cost", default="normalized")
    p.add_argument("--freqs", type=float, nargs="+", default=[0.5, 1.0])
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    qt = 1 - args.fpr_target

    data = {}
    for name in ["BoT-IoT", "ToN-IoT"]:
        W, X, _ = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name] = (W, X[FEATS].to_numpy(float))
    Wc, Xc, info = load_windows(args.prepared, args.target, args.window, args.k, False)
    Wc["IPV4_SRC_ADDR"] = Wc.IPV4_SRC_ADDR.astype(str)
    V = window_variant(args.flows_csv, args.window, args.k)
    V["IPV4_SRC_ADDR"] = V.IPV4_SRC_ADDR.astype(str)
    Wc = Wc.merge(V, on=["IPV4_SRC_ADDR", "win"], how="left")
    Xc = Xc[FEATS].to_numpy(float)
    Xu, att, _ = load_unlabelled(args.prepared, args.target, args.window, False)
    Xu = Xu[FEATS].to_numpy(float)
    pos_m, neg_m = (Wc.y == 1).to_numpy(), ((Wc.y == 0) & Wc.clean).to_numpy()
    print(f"=== {args.target} windows (w = {args.window} s, k = {args.k}): SCAN {pos_m.sum():,}, clean benign {neg_m.sum():,};"
          f" unlabelled pool {len(Xu):,} (attack windows {att.sum():,}) ===")
    print(Wc[pos_m].variant.value_counts().to_string())

    rows = []
    t0 = time.time()
    for setting in args.settings:
        src = SETTINGS[setting]
        for seed in args.seeds:
            rng = np.random.default_rng(seed)                                       # identical rows to Step 4
            tr_X, tr_y, va_X, va_y = [], [], [], []
            for d in src:
                W, X = data[d]
                tr = balanced_sample(W.index[(W.part == "train") & (W.y == 1)].to_numpy(),
                                     W.index[(W.part == "train") & (W.y == 0)].to_numpy(), args.cap, rng)
                va = W.index[W.part == "val"].to_numpy()
                tr_X.append(X[tr]); tr_y.append(W.y.to_numpy()[tr]); va_X.append(X[va]); va_y.append(W.y.to_numpy()[va])
            Xtr, ytr, Xva, yva = np.vstack(tr_X), np.concatenate(tr_y), np.vstack(va_X), np.concatenate(va_y)
            sc = StandardScaler().fit(Xtr)
            lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
            Q = lambda X: s4.to_angles(X, lo, hi)

            scorers = {}
            for mname, cands in model_grid(seed, args.mlp_hidden).items():
                fitted = [m.fit(sc.transform(Xtr), ytr) for m in cands]
                vauc = [safe_auc(yva, m.predict_proba(sc.transform(Xva))[:, 1]) for m in fitted]
                m = fitted[int(np.nanargmax(vauc))]
                scorers[{"MLP": "MLP-50"}.get(mname, mname)] = (lambda X, m=m: m.predict_proba(sc.transform(X))[:, 1])
            Ftr, Fva = fourier(Q(Xtr), args.freqs, False), fourier(Q(Xva), args.freqs, False)
            fitted = [LogisticRegression(C=c, max_iter=5000).fit(Ftr, ytr) for c in (0.01, 0.1, 1, 10)]
            m = fitted[int(np.nanargmax([safe_auc(yva, f.predict_proba(Fva)[:, 1]) for f in fitted]))]
            scorers["Fourier-additive"] = (lambda X, m=m: m.predict_proba(fourier(Q(X), args.freqs, False))[:, 1])
            if not args.skip_quantum:
                f, _ = s4.train_vqc(Q(Xtr), 2 * ytr - 1, Q(Xva), 2 * yva - 1, args, seed)
                scorers["Q-VQC"] = (lambda X, f=f: f(Q(X)))
                f, _ = s4.train_qmel(Q(Xtr), 2 * ytr - 1, Q(Xva), 2 * yva - 1, args, seed)
                scorers["Q-QMeL"] = (lambda X, f=f: f(Q(X)))

            for mname, score in scorers.items():
                thr_src = float(np.quantile(score(Xva)[yva == 0], qt))
                s = score(Xc)
                pos, neg = s[pos_m], s[neg_m]
                r = np.random.default_rng([seed, 99])
                ben = np.flatnonzero(~att)
                ben = r.choice(ben, min(len(ben), args.max_unlabelled), replace=False)
                s_ben, s_att = score(Xu[ben]), (score(Xu[att]) if att.any() else np.array([]))
                lf = [mixture_threshold(s_ben, s_att, args.prevalence, r, qt)[0] for _ in range(args.draws)]
                row = {"setting": setting, "model": mname, "seed": seed,
                       "AUC": float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])),
                       "recall|source": float((pos > thr_src).mean()), "FPR|source": float((neg > thr_src).mean()),
                       "recall|labelfree": float(np.mean([(pos > t).mean() for t in lf])),
                       "FPR|labelfree": float(np.mean([(neg > t).mean() for t in lf]))}
                for v in sorted(Wc.loc[pos_m, "variant"].dropna().unique()):
                    pv = s[pos_m & (Wc.variant == v).to_numpy()]
                    if len(pv) >= 10:
                        row[f"recall|labelfree|{v}"] = float(np.mean([(pv > t).mean() for t in lf]))
                rows.append(row)
            print(f"  [{setting}] seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step5_results_per_seed.csv"), index=False)
    main_cols = ["AUC", "recall|source", "FPR|source", "recall|labelfree", "FPR|labelfree"]
    S = R.groupby(["setting", "model"], sort=False)[main_cols].agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(args.out, "step5_summary.csv"))
    print(f"\n=== STEP 5b: frozen models on {args.target} (unseen), mean / std over {len(args.seeds)} seeds ===")
    print(S.to_string())
    var_cols = [c for c in R.columns if c.startswith("recall|labelfree|")]
    if var_cols:
        Vt = R.groupby(["setting", "model"], sort=False)[var_cols].mean().round(3)
        Vt.columns = [c.split("|")[-1] for c in Vt.columns]
        print("\n=== recall per Recon variant (label-free threshold, mean over seeds) ===")
        print(Vt.to_string())
    for setting in args.settings:
        P = R[R.setting == setting].pivot(index="seed", columns="model", values="recall|labelfree")
        print(f"\n=== {setting}: recall under the label-free threshold, per seed ===")
        print(P.round(3).to_string())
    json.dump({**vars(args), "features": FEATS, "target_windows": info}, open(os.path.join(args.out, "step5_settings.json"), "w"),
              indent=2, default=str)
    print(f"\nsaved {args.out}/step5_results_per_seed.csv, step5_summary.csv, step5_settings.json")


if __name__ == "__main__":
    main()