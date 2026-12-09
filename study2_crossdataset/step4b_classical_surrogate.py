"""
STEP 4b - Classical-surrogate check for the quantum experts (DECISIONS.md D30).

Question: is the circuits' cross-dataset behaviour (Step 4: ToN -> BoT recall 0.94 / 0.89, stable in 5/5 seeds,
where the parameter-matched MLP fails in 4/5) reproduced by a CLASSICAL model of the same function class?

Why this function class: a circuit whose inputs enter only through rotations RX(s * a_i) computes a truncated
Fourier series in the inputs (Schuld, Sweke & Meyer 2021). In Q-VQC every feature is uploaded twice, with scales
initialised at s = 1/2, so its frequencies per feature start at {1/2, 1} (in units of the angle a in [0, pi]);
entanglers create products of terms of different features. A linear model on explicit trigonometric features of
the SAME angles is therefore the classical surrogate of that model class (cf. classical surrogates of quantum
models, Schreiber et al. 2023 -- reference to verify).

Surrogates (all on the identical clipped angles and identical rows / seeds / thresholds as Step 4):
  Fourier-additive   cos(w a_i), sin(w a_i), w in --freqs, every feature           -> 5 * 2 * |freqs| features
  Fourier-pairwise   additive + products of the w = max(freqs) terms of every pair of features
                     (cos*cos, cos*sin, sin*cos, sin*sin)                           -> + 10 * 4 features
  each read out by L2 logistic regression (C grid chosen on validation AUC, as in Step 3);
  parameters = features + 1  (21 / 61 with the default freqs {0.5, 1})
Q-VQC / Q-QMeL / MLP-50 numbers are taken from Step 4 (results/step4/step4_results_per_seed.csv) for the
paired per-seed table; nothing quantum is re-run.

Usage (from study2_crossdataset/):
    python step4b_classical_surrogate.py
    python step4b_classical_surrogate.py --freqs 0.5 1 1.5 2 --out results/step4b_f4      # sensitivity
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from step3_classical_baselines import FEATURE_SETS, balanced_sample, chrono_split, load_windows, safe_auc
from step3d_prevalence_and_pooling import load_unlabelled, mixture_threshold

FEATS = FEATURE_SETS["full"]
SETTINGS = {"pooled": ["BoT-IoT", "ToN-IoT"], "leave-one-out": ["ToN-IoT"]}


def to_angles(X, lo, hi):
    """Identical to Step 4: each feature to [0, pi] with the training 1st/99th percentiles, clipped."""
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.pi * np.clip((X - lo) / span, 0.0, 1.0)


def fourier(A, freqs, pairwise):
    cols = [f(w * A) for w in freqs for f in (np.cos, np.sin)]
    if pairwise:
        w = max(freqs)
        C, S = np.cos(w * A), np.sin(w * A)
        for i, j in itertools.combinations(range(A.shape[1]), 2):
            cols += [(C[:, i] * C[:, j])[:, None], (C[:, i] * S[:, j])[:, None],
                     (S[:, i] * C[:, j])[:, None], (S[:, i] * S[:, j])[:, None]]
    return np.hstack(cols)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--freqs", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--fp-only", nargs="*", default=["UNSW-NB15"])
    p.add_argument("--exclude-attacker-benign", nargs="*", default=["BoT-IoT"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--prevalence", type=float, default=0.001)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--cap", type=int, default=1000)
    p.add_argument("--max-unlabelled", type=int, default=50000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--step4", default="results/step4/step4_results_per_seed.csv")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results/step4b")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    qt = 1 - args.fpr_target
    train_sets = ["BoT-IoT", "ToN-IoT"]

    data = {}
    for name in train_sets + args.fp_only:
        W, X, _ = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name] = (W, X[FEATS].to_numpy(float))
        Xu, att, t_u = load_unlabelled(args.prepared, name, args.window, name in args.exclude_attacker_benign)
        data[name + "_unl"] = (Xu[FEATS].to_numpy(float), att, t_u)

    rows = []
    t0 = time.time()
    for setting, src in SETTINGS.items():
        for seed in args.seeds:
            rng = np.random.default_rng(seed)                         # identical row sampling to Step 4
            tr_X, tr_y, va_X, va_y = [], [], [], []
            for d in src:
                W, X = data[d]
                tr = balanced_sample(W.index[(W.part == "train") & (W.y == 1)].to_numpy(),
                                     W.index[(W.part == "train") & (W.y == 0)].to_numpy(), args.cap, rng)
                va = W.index[W.part == "val"].to_numpy()
                tr_X.append(X[tr]); tr_y.append(W.y.to_numpy()[tr]); va_X.append(X[va]); va_y.append(W.y.to_numpy()[va])
            Xtr, ytr, Xva, yva = np.vstack(tr_X), np.concatenate(tr_y), np.vstack(va_X), np.concatenate(va_y)
            lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)

            for mname, pairwise in (("Fourier-additive", False), ("Fourier-pairwise", True)):
                F = lambda X, pw=pairwise: fourier(to_angles(X, lo, hi), args.freqs, pw)
                Ftr, Fva = F(Xtr), F(Xva)
                fitted = [LogisticRegression(C=c, max_iter=5000).fit(Ftr, ytr) for c in (0.01, 0.1, 1, 10)]
                vauc = [safe_auc(yva, m.predict_proba(Fva)[:, 1]) for m in fitted]
                m = fitted[int(np.nanargmax(vauc))]
                score = lambda X, m=m, F=F: m.predict_proba(F(X))[:, 1]
                thr_src = float(np.quantile(score(Xva)[yva == 0], qt))
                for tgt in train_sets + args.fp_only:
                    in_src = tgt in src
                    W, X = data[tgt]
                    sel = (W.part == "test").to_numpy() if in_src else np.ones(len(W), bool)
                    Ws, s = W[sel], score(X[sel])
                    has_pos = tgt in train_sets
                    pos = s[(Ws.y == 1).to_numpy()] if has_pos else np.array([])
                    neg = s[((Ws.y == 0) & Ws.clean).to_numpy()]
                    Xu, att, t_u = data[tgt + "_unl"]
                    keep = t_u >= Ws.win_start_ms.min() if in_src else np.ones(len(Xu), bool)
                    r = np.random.default_rng([seed, 99])               # identical mixture draws to Step 4
                    ben = np.flatnonzero(keep & ~att)
                    ben = r.choice(ben, min(len(ben), args.max_unlabelled), replace=False)
                    ia = np.flatnonzero(keep & att)
                    s_ben = score(Xu[ben])
                    s_att = score(Xu[ia]) if len(ia) else np.array([])
                    lf = [mixture_threshold(s_ben, s_att, args.prevalence, r, qt)[0] for _ in range(args.draws)]
                    auc = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) \
                        if len(pos) and len(neg) else np.nan
                    rec = lambda t: float((pos > t).mean()) if len(pos) else np.nan
                    fpr = lambda t: float((neg > t).mean())
                    rows.append({"setting": setting, "target": tgt,
                                 "role": ("seen (test period)" if in_src else "unseen") + ("" if has_pos else ", false alarms only"),
                                 "model": mname, "seed": seed, "n_params": Ftr.shape[1] + 1, "C": m.C, "AUC": auc,
                                 "recall|source": rec(thr_src), "FPR|source": fpr(thr_src),
                                 "recall|labelfree": float(np.mean([rec(t) for t in lf])),
                                 "FPR|labelfree": float(np.mean([fpr(t) for t in lf]))})
            print(f"  [{setting}] seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step4b_results_per_seed.csv"), index=False)
    cols = ["n_params", "AUC", "recall|source", "FPR|source", "recall|labelfree", "FPR|labelfree"]
    S = R.groupby(["setting", "target", "role", "model"], sort=False)[cols].agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(args.out, "step4b_summary.csv"))
    print(f"\n=== STEP 4b: classical Fourier surrogates (freqs {args.freqs}), mean / std over {len(args.seeds)} seeds ===")
    print(S.to_string())

    # paired per-seed tables with the Step 4 models (same seeds, rows, thresholds)
    if os.path.exists(args.step4):
        Q = pd.read_csv(args.step4)
        Q = Q[Q.model.isin(["Q-VQC", "Q-QMeL", "MLP-50", "LogReg", "RF"])]
        A = pd.concat([Q, R], ignore_index=True)
        for setting, tgt in (("leave-one-out", "BoT-IoT"), ("pooled", "ToN-IoT")):
            P = A[(A.setting == setting) & (A.target == tgt)].pivot(index="seed", columns="model", values="recall|labelfree")
            print(f"\n=== {setting}, target {tgt}: recall under the label-free threshold, per seed (Step 4 + 4b) ===")
            print(P.round(3).to_string())
            print("mean: " + "  ".join(f"{c} {v:.3f}" for c, v in P.mean().items()))
    else:
        print(f"\n(Step 4 results not found at {args.step4}: paired tables skipped)")
    json.dump({**vars(args), "features": FEATS}, open(os.path.join(args.out, "step4b_settings.json"), "w"),
              indent=2, default=str)
    print(f"\nsaved {args.out}/step4b_results_per_seed.csv, step4b_summary.csv, step4b_settings.json")


if __name__ == "__main__":
    main()