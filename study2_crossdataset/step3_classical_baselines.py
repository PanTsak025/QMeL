"""
STEP 3 - Classical baselines for the Recon expert: in-dataset vs cross-dataset (window level).

Implements DECISIONS.md D15-D21:
  D15  BoT-IoT benign windows of attacking machines are excluded (unreliable labels)       --exclude-attacker-benign
  D16  features: short_distinct_dports, short_distinct_dsts, bytes_per_pkt, log_flows (intensity), halfopen_share (TCP)
       + ablation without the intensity feature log_flows
  D17  detection and false alarms measured separately; UNSW-NB15 benign machines = unseen network for false alarms
  D18  inputs: log(1 + x) for counts and bytes_per_pkt; halfopen_share = 0 when a window has no TCP flow;
       scaling fitted on the training rows only
  D19  splits: in-dataset = chronological per class (first 60% train, next 20% validation, last 20% test);
       cross-dataset = train + tune on the source's train/validation, test on ALL usable target windows
  D20  alarm threshold = 99th percentile of the source's VALIDATION benign scores (1% false-alarm target),
       applied unchanged to every test set; alarm if score > threshold (strict, so that ties at the threshold,
       e.g. many random-forest scores of exactly 0, are not flagged)
  D21  models: logistic regression, random forest, MLP with ~50 parameters (to be matched to the quantum expert);
       hyper-parameters chosen on source validation AUC only; 5 seeds; identical training rows for all models

Windows come from Step 2b (prepared/windows_<name>_w<w>.parquet). Labels per window:
  SCAN   >= k Recon flows from the source in the window          BENIGN  no attack flow at all (others dropped)
  clean benign = benign window of a machine that never sends an attack flow (at this window size)

Usage (from study2_crossdataset/):
    python step3_classical_baselines.py --train BoT-IoT ToN-IoT --fp-only UNSW-NB15 --exclude-attacker-benign BoT-IoT
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = ["short_distinct_dports", "short_distinct_dsts", "bytes_per_pkt", "log_flows", "halfopen_share"]
LOG1P = ["short_distinct_dports", "short_distinct_dsts", "bytes_per_pkt"]          # D18
FEATURE_SETS = {"full": FEATURES, "no_intensity": [f for f in FEATURES if f != "log_flows"]}


# ----------------------------------------------------------------------------------- data
def load_windows(prepared, name, w, k, exclude_attacker_benign):
    W = pd.read_parquet(os.path.join(prepared, f"windows_{name}_w{w}.parquet"))
    attacking = set(W.loc[W.attack_flows > 0, "IPV4_SRC_ADDR"].astype(str))
    W["attacker_host"] = W.IPV4_SRC_ADDR.astype(str).isin(attacking)
    W["y"] = np.where(W.scan_flows >= k, 1, np.where(W.attack_flows == 0, 0, -1))
    n0 = len(W)
    W = W[W.y >= 0].copy()                                           # drop AMBIGUOUS
    excluded = 0
    if exclude_attacker_benign:                                      # D15
        m = (W.y == 0) & W.attacker_host
        excluded = int(m.sum())
        W = W[~m]
    W["clean"] = ~W.attacker_host
    W["udp_scan_dom"] = (W.y == 1) & (W.udp_scan > 0.5)
    X = W[FEATURES].copy()
    X["halfopen_share"] = X["halfopen_share"].fillna(0.0)            # D18: no TCP flow -> no half-open connection
    for c in LOG1P:
        X[c] = np.log1p(X[c])
    ok = X.notna().all(axis=1)
    W, X = W[ok], X[ok]
    info = {"windows_total": n0, "SCAN": int((W.y == 1).sum()), "BENIGN": int((W.y == 0).sum()),
            "BENIGN_clean": int(((W.y == 0) & W.clean).sum()), "SCAN_udp_dominated": int(W.udp_scan_dom.sum()),
            "excluded_attacker_benign(D15)": excluded, "dropped_missing": int((~ok).sum())}
    return W.reset_index(drop=True), X.reset_index(drop=True), info


def chrono_split(W, fr=(0.6, 0.2)):
    """D19: per class, sort by window start time; first 60% train, next 20% validation, last 20% test."""
    part = pd.Series("test", index=W.index)
    for cls in (0, 1):
        idx = W.index[W.y == cls][np.argsort(W.loc[W.y == cls, "win_start_ms"].to_numpy(), kind="stable")]
        n = len(idx)
        a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
        part[idx[:a]] = "train"; part[idx[a:b]] = "val"
    return part


# ----------------------------------------------------------------------------------- models
def model_grid(seed, mlp_hidden):
    return {
        "LogReg": [LogisticRegression(C=c, class_weight="balanced", max_iter=2000) for c in (0.01, 0.1, 1, 10)],
        "RF": [RandomForestClassifier(200, max_depth=d, class_weight="balanced", random_state=seed, n_jobs=-1)
               for d in (4, 8, None)],
        "MLP": [MLPClassifier((mlp_hidden,), activation="tanh", alpha=a, max_iter=2000, random_state=seed)
                for a in (1e-4, 1e-3, 1e-2)],
    }


def balanced_sample(idx_pos, idx_neg, cap, rng):
    """Same rows for every model: at most `cap` per class, chosen with the seed."""
    p = rng.choice(idx_pos, min(cap, len(idx_pos)), replace=False)
    n = rng.choice(idx_neg, min(cap, len(idx_neg)), replace=False)
    return np.r_[p, n]


def safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def evaluate(score, thr, sets):
    """sets: dict name -> (scores of positives or None, scores of negatives or None)."""
    out = {}
    for name, (pos, neg) in sets.items():
        if pos is not None and len(pos):
            out[f"recall_{name}"] = float((pos > thr).mean())
        if neg is not None and len(neg):
            out[f"FPR_{name}"] = float((neg > thr).mean())
        if pos is not None and neg is not None and len(pos) and len(neg):
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            out[f"AUC_{name}"] = float(roc_auc_score(y, np.r_[pos, neg]))
    return out


# ----------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, help="datasets with SCAN and BENIGN windows")
    p.add_argument("--fp-only", nargs="*", default=[], help="datasets used only for false alarms (clean benign)")
    p.add_argument("--exclude-attacker-benign", nargs="*", default=[], help="D15: datasets whose attacker-machine benign windows are dropped")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--cap", type=int, default=20000, help="max training windows per class")
    p.add_argument("--mlp-hidden", type=int, default=7, help="7 hidden units -> 50 parameters with 5 inputs")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

    data, info = {}, {}
    for name in args.train + args.fp_only:
        W, X, inf = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name], info[name] = (W, X), inf
    print("=== USABLE WINDOWS (w = %d s, k = %d) ===" % (args.window, args.k))
    print(pd.DataFrame(info).T.to_string())
    for name in args.train:
        W = data[name][0]
        print(f"  {name} split sizes: " + ", ".join(
            f"{pt} SCAN {((W.part == pt) & (W.y == 1)).sum():,} / BENIGN {((W.part == pt) & (W.y == 0)).sum():,}"
            for pt in ("train", "val", "test")))

    rows = []
    t0 = time.time()
    for fs_name, feats in FEATURE_SETS.items():
        for src in args.train:
            Ws, Xs = data[src]
            Xs = Xs[feats]
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                tr = balanced_sample(Ws.index[(Ws.part == "train") & (Ws.y == 1)].to_numpy(),
                                     Ws.index[(Ws.part == "train") & (Ws.y == 0)].to_numpy(), args.cap, rng)
                va = Ws.index[Ws.part == "val"].to_numpy()
                sc = StandardScaler().fit(Xs.loc[tr])                                   # D18
                Xtr, ytr = sc.transform(Xs.loc[tr]), Ws.y.to_numpy()[tr]
                Xva, yva = sc.transform(Xs.loc[va]), Ws.y.to_numpy()[va]
                for mname, cands in model_grid(seed, args.mlp_hidden).items():
                    fitted = [m.fit(Xtr, ytr) for m in cands]
                    vauc = [safe_auc(yva, m.predict_proba(Xva)[:, 1]) for m in fitted]
                    m = fitted[int(np.nanargmax(vauc))]                                 # D21: tuned on validation AUC
                    s_va = m.predict_proba(Xva)[:, 1]
                    thr = float(np.quantile(s_va[yva == 0], 1 - args.fpr_target))        # D20
                    nparams = (sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_)) if mname == "MLP" else np.nan
                    score = lambda W, X: m.predict_proba(sc.transform(X))[:, 1]
                    for tgt in args.train + args.fp_only:
                        Wt, Xt = data[tgt]
                        Xt = Xt[feats]
                        if tgt == src:
                            sel = Wt.part == "test"; setting = "in-dataset"
                        else:
                            sel = pd.Series(True, index=Wt.index); setting = "cross-dataset"
                        s = score(Wt[sel], Xt[sel])
                        Wsel = Wt[sel]
                        pos = s[(Wsel.y == 1).to_numpy()]
                        pos_udp = s[(Wsel.udp_scan_dom).to_numpy()]
                        neg_clean = s[((Wsel.y == 0) & Wsel.clean).to_numpy()]
                        neg_all = s[(Wsel.y == 0).to_numpy()]
                        sets = {"vs_clean_benign": (pos if tgt in args.train else None, neg_clean),
                                "vs_all_benign": (pos if tgt in args.train else None, neg_all),
                                "udp_scans": (pos_udp if len(pos_udp) >= 30 else None, None)}
                        rows.append({"features": fs_name, "model": mname, "source": src, "target": tgt,
                                     "setting": setting if tgt in args.train else "false-alarm only",
                                     "seed": seed, "threshold": thr, "val_AUC": float(np.nanmax(vauc)),
                                     "mlp_params": nparams, **evaluate(s, thr, sets)})
                print(f"  [{fs_name}] source {src} seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step3_results_per_seed.csv"), index=False)
    metrics = [c for c in ["AUC_vs_clean_benign", "recall_vs_clean_benign", "FPR_vs_clean_benign",
                           "recall_udp_scans", "AUC_vs_all_benign", "FPR_vs_all_benign"] if c in R]
    S = R.groupby(["features", "setting", "source", "target", "model"])[metrics].agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(args.out, "step3_summary.csv"))

    print("\n=== RESULTS (mean / std over seeds). Threshold = 1% false alarms on SOURCE validation benign (D20) ===")
    print("    recall_* = detection rate on SCAN windows;  FPR_* = false-alarm rate on benign windows")
    for fs in FEATURE_SETS:
        print(f"\n--- feature set: {fs} {FEATURE_SETS[fs]}")
        print(S.loc[fs].to_string())

    # generalisation gap: recall on target with a target-trained model (in-dataset) vs a source-trained one
    gap = []
    for fs in FEATURE_SETS:
        for model in R.model.unique():
            for tgt in args.train:
                r_in = R[(R.features == fs) & (R.model == model) & (R.setting == "in-dataset") & (R.target == tgt)]
                for src in [s for s in args.train if s != tgt]:
                    r_x = R[(R.features == fs) & (R.model == model) & (R.source == src) & (R.target == tgt)]
                    gap.append({"features": fs, "model": model, "target": tgt, "source": src,
                                "AUC_in": r_in.AUC_vs_clean_benign.mean(), "AUC_cross": r_x.AUC_vs_clean_benign.mean(),
                                "recall_in": r_in.recall_vs_clean_benign.mean(), "recall_cross": r_x.recall_vs_clean_benign.mean(),
                                "FPR_in": r_in.FPR_vs_clean_benign.mean(), "FPR_cross": r_x.FPR_vs_clean_benign.mean()})
    G = pd.DataFrame(gap)
    G["recall_drop"] = G.recall_in - G.recall_cross
    G.to_csv(os.path.join(args.out, "step3_generalisation_gap.csv"), index=False)
    print("\n=== GENERALISATION GAP on each target (clean benign): in-dataset model vs model trained on the other dataset ===")
    print(G.round(3).to_string(index=False))
    json.dump({**vars(args), "features": FEATURE_SETS, "usable_windows": info},
              open(os.path.join(args.out, "step3_settings.json"), "w"), indent=2, default=str)
    print(f"\nsaved {args.out}/step3_results_per_seed.csv, step3_summary.csv, step3_generalisation_gap.csv, step3_settings.json")


if __name__ == "__main__":
    main()