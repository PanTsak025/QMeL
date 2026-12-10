"""
STEP 6 - B1 learning curves and B2 unseen variants (DECISIONS.md D32), at the frozen configuration (D27).

  B1  --part B1   training size n in {10, 25, 50, 100, 250, 500, 1000} windows PER CLASS PER DATASET (nested: the
                  rows of a smaller n are a subset of those of a larger n within a seed), settings "pooled"
                  (BoT+ToN) and "ToN-only" (-> BoT unseen), 10 seeds. Reports per model the plateau size n* and the
                  data-efficiency comparisons defined in D32.
  B2  --part B2   leave-one-variant-out, variants defined from LABELS (protocol of the scan flows):
                    TCP->UDP   train on TCP-dominated scan windows only (+ all benign), recall on BoT UDP scan windows
                    UDP->TCP   train on UDP-dominated scan windows only (+ all benign), recall on TCP scan windows
                  (fast->slow = ToN-only in B1; port scan -> ping sweep = CIDDS-001, Step 5b)
Models (Step 4 definitions): Q-VQC, Q-QMeL, MLP-50, LogReg, RF, Fourier-additive (21 parameters).
Validation / threshold sets are the full source validation sets for every n (identical for all models; D32 limitation).
Label-free threshold: 99th percentile of an unlabelled mixture of the evaluated target at p = 0.1% (D25).

Long runs are RESUMABLE: every finished (part, setting, n, seed) is appended to the results file and skipped on restart.

Usage (from study2_crossdataset/):
    python step6_learning_curves_variants.py --part B1
    python step6_learning_curves_variants.py --part B2 --sizes 1000
    python step6_learning_curves_variants.py --part B1 --report-only        # recompute tables from saved rows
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
from step3_classical_baselines import FEATURE_SETS, chrono_split, load_windows, model_grid, safe_auc
from step3d_prevalence_and_pooling import load_unlabelled, mixture_threshold
from step4b_classical_surrogate import fourier

FEATS = FEATURE_SETS["full"]
TRAIN_SETS = ["BoT-IoT", "ToN-IoT"]
B1_SETTINGS = {"pooled": ["BoT-IoT", "ToN-IoT"], "ToN-only": ["ToN-IoT"]}
B2_SETTINGS = {"TCP->UDP": "tcp", "UDP->TCP": "udp"}
QUANTUM = ["Q-VQC", "Q-QMeL"]
CLASSICAL_SMALL = ["LogReg", "Fourier-additive", "MLP-50"]      # classical models of no larger size than the circuits


# ----------------------------------------------------------------------------------- training
def nested_rows(W, scan_mask, n, seed):
    """First n of a seeded permutation of the TRAIN-part scan and benign windows -> nested across n."""
    out = []
    for cls_mask in (scan_mask, W.y == 0):
        idx = W.index[(W.part == "train") & cls_mask].to_numpy()
        out.append(np.random.default_rng([seed, int(cls_mask.sum())]).permutation(idx)[:n])
    return np.concatenate(out)


def fit_models(Xtr, ytr, Xva, yva, seed, args):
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
    return scorers


# ----------------------------------------------------------------------------------- evaluation
def evaluate(score, thr_src, data, tgt, in_src, seed, args, recall_mask=None):
    """Recall on SCAN windows (or on recall_mask over ALL windows of tgt), FPR on clean benign, label-free + source."""
    W, X = data[tgt]
    sel = (W.part == "test").to_numpy() if in_src else np.ones(len(W), bool)
    s_all = score(X)
    has_pos = tgt in TRAIN_SETS
    if recall_mask is not None:
        pos = s_all[recall_mask]
    else:
        pos = s_all[sel & (W.y == 1).to_numpy()] if has_pos else np.array([])
    neg = s_all[sel & ((W.y == 0) & W.clean).to_numpy()]
    Xu, att, t_u = data[tgt + "_unl"]
    keep = t_u >= W.win_start_ms[sel].min() if in_src else np.ones(len(Xu), bool)
    r = np.random.default_rng([seed, 99])
    ben = np.flatnonzero(keep & ~att)
    ben = r.choice(ben, min(len(ben), args.max_unlabelled), replace=False)
    ia = np.flatnonzero(keep & att)
    s_ben, s_att = score(Xu[ben]), (score(Xu[ia]) if len(ia) else np.array([]))
    lf = [mixture_threshold(s_ben, s_att, args.prevalence, r, 1 - args.fpr_target)[0] for _ in range(args.draws)]
    rec = lambda t: float((pos > t).mean()) if len(pos) else np.nan
    return {"AUC": float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
            if len(pos) and len(neg) else np.nan,
            "recall|labelfree": float(np.mean([rec(t) for t in lf])),
            "FPR|labelfree": float(np.mean([(neg > t).mean() for t in lf])),
            "recall|source": rec(thr_src), "FPR|source": float((neg > thr_src).mean()), "n_pos": int(len(pos))}


# ----------------------------------------------------------------------------------- D32 analysis
def plateau(m):
    """Smallest n with mean >= m(n_max) - 0.02 at n and at every larger n (D32)."""
    ns = sorted(m.index)
    ref = m[ns[-1]] - 0.02
    for i, n in enumerate(ns):
        if all(m[k] >= ref for k in ns[i:]):
            return n
    return ns[-1]


def b1_report(R, out):
    rows, eff = [], []
    keys = [("ToN-only", "BoT-IoT"), ("pooled", "ToN-IoT"), ("pooled", "BoT-IoT")]
    for setting, tgt in keys:
        D = R[(R.setting == setting) & (R.target == tgt)]
        if D.empty:
            continue
        M = D.groupby(["model", "n"])["recall|labelfree"].mean().unstack("n")
        Sd = D.groupby(["model", "n"])["recall|labelfree"].std().unstack("n")
        print(f"\n=== B1 learning curve: {setting} -> {tgt}, recall under the label-free threshold (mean over seeds; std below) ===")
        print(M.round(3).to_string()); print(Sd.round(3).to_string())
        for model in M.index:
            m = M.loc[model].dropna()
            logn = np.log10(m.index.to_numpy(float))
            aulc = float(np.trapezoid(m.to_numpy(), logn) / (logn[-1] - logn[0])) if len(m) > 1 else np.nan
            rows.append({"setting": setting, "target": tgt, "model": model, "plateau_n": plateau(m),
                         "recall_at_plateau": float(m[plateau(m)]), "recall_at_max_n": float(m.iloc[-1]), "AULC": aulc})
        # data-efficiency comparisons (D32): every quantum vs every small classical model
        P = D.pivot_table(index=["n", "seed"], columns="model", values="recall|labelfree")
        U = R[(R.setting == setting) & (R.target == "UNSW-NB15")].groupby(["model", "n"])["FPR|labelfree"].mean()
        for q in [c for c in QUANTUM if c in P]:
            for c in [c for c in CLASSICAL_SMALL + ["RF"] if c in P]:
                diff = (P[q] - P[c]).groupby(level="n")
                d_mean, wins, nseed = diff.mean(), (P[q] > P[c]).groupby(level="n").sum(), diff.size()
                ok = [(d_mean[n] >= 0.05) and (wins[n] >= int(np.ceil(0.7 * nseed[n])))
                      and (U.get((q, n), np.nan) <= 0.02) for n in d_mean.index]
                consec = any(ok[i] and ok[i + 1] for i in range(len(ok) - 1))
                eff.append({"setting": setting, "target": tgt, "quantum": q, "classical": c,
                            **{f"diff_n{n}": round(float(d_mean[n]), 3) for n in d_mean.index},
                            **{f"wins_n{n}": f"{int(wins[n])}/{int(nseed[n])}" for n in d_mean.index},
                            "more_data_efficient(D32)": consec})
    T, E = pd.DataFrame(rows), pd.DataFrame(eff)
    T.to_csv(os.path.join(out, "step6_B1_plateau.csv"), index=False)
    E.to_csv(os.path.join(out, "step6_B1_efficiency.csv"), index=False)
    print("\n=== B1 plateau size n* (smallest n within 0.02 of the n = max value, D32) and area under the learning curve ===")
    print(T.round(3).to_string(index=False))
    print("\n=== B1 data-efficiency (quantum minus classical recall; seed wins; D32 claim needs >= 0.05 and >= 7/10 wins"
          "\n    at 2 consecutive n with UNSW FPR <= 2%; a quantum benefit is claimed only vs the BEST small classical) ===")
    print(E.to_string(index=False))
    if len(E):
        V = (E[E.classical.isin(CLASSICAL_SMALL)].groupby(["setting", "target", "quantum"])["more_data_efficient(D32)"]
             .all().rename("quantum benefit vs ALL small classical models (D32)"))
        print("\n=== D32 verdict: a quantum data-efficiency benefit requires the criterion against EVERY small classical model ===")
        print(V.to_string())
    U = R[R.target == "UNSW-NB15"].groupby(["setting", "model", "n"])["FPR|labelfree"].mean().unstack("n")
    print("\n=== UNSW-NB15 false-alarm rate (label-free threshold) ===")
    print(U.round(3).to_string())


def b2_report(R, out):
    S = R.groupby(["setting", "n", "target", "model"])[["recall|labelfree", "FPR|labelfree", "AUC", "n_pos"]] \
        .agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(out, "step6_B2_summary.csv"))
    print("\n=== B2 unseen variants (recall on the held-out variant, label-free threshold; mean / std over seeds) ===")
    print(S.to_string())


# ----------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["B1", "B2"], required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--settings", nargs="+", default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--fp-only", nargs="*", default=["UNSW-NB15"])
    p.add_argument("--exclude-attacker-benign", nargs="*", default=["BoT-IoT"])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--prevalence", type=float, default=0.001)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--max-unlabelled", type=int, default=50000)
    p.add_argument("--skip-quantum", action="store_true")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results/step6")
    for a, v in (("vqc-map-layers", 1), ("var-layers", 2), ("vqc-steps", 300), ("vqc-batch", 64), ("qmel-map-layers", 3),
                 ("qmel-steps", 300), ("qmel-batch", 64), ("n-ref", 200), ("eval-every", 25), ("eval-rows", 1000),
                 ("mlp-hidden", 7)):
        p.add_argument(f"--{a}", type=int, default=v)
    p.add_argument("--vqc-lr", type=float, default=0.05)
    p.add_argument("--qmel-lr", type=float, default=0.03)
    p.add_argument("--qmel-cost", default="normalized")
    p.add_argument("--freqs", type=float, nargs="+", default=[0.5, 1.0])
    args = p.parse_args()
    args.sizes = args.sizes or ([10, 25, 50, 100, 250, 500, 1000] if args.part == "B1" else [1000])
    settings = args.settings or list(B1_SETTINGS if args.part == "B1" else B2_SETTINGS)
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
    res_path = os.path.join(args.out, f"step6_{args.part}_results_per_seed.csv")
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame()

    if not args.report_only:
        data = {}
        for name in TRAIN_SETS + args.fp_only:
            W, X, _ = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
            W["part"] = chrono_split(W)
            data[name] = (W, X[FEATS].to_numpy(float))
            Xu, att, t_u = load_unlabelled(args.prepared, name, args.window, name in args.exclude_attacker_benign)
            data[name + "_unl"] = (Xu[FEATS].to_numpy(float), att, t_u)
        t0 = time.time()
        for setting in settings:
            for n in args.sizes:
                for seed in args.seeds:
                    if len(done) and ((done.setting == setting) & (done.n == n) & (done.seed == seed)).any():
                        continue
                    tr_X, tr_y, va_X, va_y = [], [], [], []
                    src = B1_SETTINGS[setting] if args.part == "B1" else TRAIN_SETS
                    for d in src:
                        W, X = data[d]
                        scan = W.y == 1
                        if args.part == "B2":                                     # D32 B2: label-defined variant
                            scan = scan & (~W.udp_scan_dom if B2_SETTINGS[setting] == "tcp" else W.udp_scan_dom)
                        tr = nested_rows(W, scan, n, seed)
                        va = W.index[W.part == "val"].to_numpy()
                        tr_X.append(X[tr]); tr_y.append(W.y.to_numpy()[tr])
                        va_X.append(X[va]); va_y.append(W.y.to_numpy()[va])
                    Xtr, ytr, Xva, yva = np.vstack(tr_X), np.concatenate(tr_y), np.vstack(va_X), np.concatenate(va_y)
                    if len(np.unique(ytr)) < 2:
                        print(f"  [{setting}] n={n} seed {seed}: only one class available, skipped"); continue
                    scorers = fit_models(Xtr, ytr, Xva, yva, seed, args)
                    rows = []
                    for mname, score in scorers.items():
                        thr_src = float(np.quantile(score(Xva)[yva == 0], 1 - args.fpr_target))
                        base = {"part": args.part, "setting": setting, "n": n, "seed": seed, "model": mname,
                                "train_rows": len(ytr)}
                        if args.part == "B1":
                            for tgt in TRAIN_SETS + args.fp_only:
                                rows.append({**base, "target": tgt,
                                             **evaluate(score, thr_src, data, tgt, tgt in src, seed, args)})
                        else:
                            held_udp = B2_SETTINGS[setting] == "tcp"                     # TCP->UDP tests UDP scans
                            for tgt in TRAIN_SETS:
                                W = data[tgt][0]
                                m = ((W.y == 1) & (W.udp_scan_dom if held_udp else ~W.udp_scan_dom)).to_numpy()
                                if m.sum() >= 30:
                                    rows.append({**base, "target": f"{tgt} {'UDP' if held_udp else 'TCP'} scans (held out)",
                                                 **evaluate(score, thr_src, data, tgt, True, seed, args, recall_mask=m)})
                            rows.append({**base, "target": "UNSW-NB15",
                                         **evaluate(score, thr_src, data, "UNSW-NB15", False, seed, args)})
                    new = pd.DataFrame(rows)
                    new.to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
                    done = pd.concat([done, new], ignore_index=True)
                    print(f"  [{args.part} {setting}] n={n} seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.read_csv(res_path)
    (b1_report if args.part == "B1" else b2_report)(R, args.out)
    json.dump({**vars(args), "features": FEATS}, open(os.path.join(args.out, f"step6_{args.part}_settings.json"), "w"),
              indent=2, default=str)
    print(f"\nsaved {res_path} and the step6_{args.part}_* tables in {args.out}")


if __name__ == "__main__":
    main()