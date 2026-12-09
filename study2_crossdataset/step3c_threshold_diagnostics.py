"""
STEP 3c - Why does cross-dataset detection fail? Ranking vs threshold (calibration), and which scans are missed.

Background (Step 3, DECISIONS.md "Step 3 results"): cross-dataset AUC stays 0.93-0.99, but a threshold fixed on the
SOURCE gives either almost no detections (ToN-IoT -> BoT-IoT) or almost only false alarms (BoT-IoT -> ToN-IoT).
Implements DECISIONS.md D22-D23 (declared POST HOC, decided after seeing the Step 3 results):

  D22  three thresholds, all = 99th percentile (1% false-alarm target) of a different score distribution:
         source      source VALIDATION benign windows                      (= Step 3, deployable)
         label_free  ALL windows of the target, labels unused               (deployable: needs only unlabelled traffic;
                                                                             valid when attacks are rare in the target)
         oracle      the target's clean benign windows                      (NOT deployable: upper bound that isolates
                                                                             the loss due to calibration alone)
       "All windows" = every window built by Step 2b, including ambiguous, other-attack and attacker-machine windows,
       i.e. what a deployed system would actually see. The attack contamination of each target is reported.
  D23  diagnostics of missed scans: (a) quantiles of the raw window features per group (TCP scans, UDP scans,
       clean benign, busy clean benign) in every dataset; (b) positive-class shift: per-feature AUC of the target's
       scans vs the source's scans; (c) medians of the target scans that are detected vs missed (first seed).

Models, features, splits, seeds and training rows are IDENTICAL to Step 3 (functions imported from
step3_classical_baselines.py), so the "source" rows reproduce the Step 3 numbers.

Usage (from study2_crossdataset/):
    python step3c_threshold_diagnostics.py --train BoT-IoT ToN-IoT --fp-only UNSW-NB15 --exclude-attacker-benign BoT-IoT
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from step3_classical_baselines import (FEATURE_SETS, FEATURES, LOG1P, balanced_sample, chrono_split, load_windows,
                                       model_grid, safe_auc)

RAW = ["flows", "short_distinct_dports", "short_distinct_dsts", "distinct_dports", "bytes_per_pkt",
       "halfopen_share", "tcp_share", "udp_share", "noreply_share", "short_share"]
THRESHOLDS = ("source", "label_free", "oracle")


def transform(W):
    """Same input transformation as Step 3 (D18)."""
    X = W[FEATURES].copy()
    X["halfopen_share"] = X["halfopen_share"].fillna(0.0)
    for c in LOG1P:
        X[c] = np.log1p(X[c])
    return X


def load_unlabelled(prepared, name, w, k):
    """Every window of the dataset, labels ignored (D22 label_free)."""
    W = pd.read_parquet(os.path.join(prepared, f"windows_{name}_w{w}.parquet"))
    X = transform(W)
    ok = X.notna().all(axis=1)
    info = {"windows_all": int(len(W)), "share_SCAN": float((W.scan_flows >= k).mean()),
            "share_any_attack": float((W.attack_flows > 0).mean()), "dropped_missing": int((~ok).sum())}
    return X[ok].reset_index(drop=True), info


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else np.nan


def rates(s_pos, s_tcp, s_udp, s_neg, thr):
    out = {}
    if s_pos is not None and len(s_pos):
        out["recall"] = float((s_pos > thr).mean())
    if s_tcp is not None and len(s_tcp) >= 30:
        out["recall_tcp"] = float((s_tcp > thr).mean())
    if s_udp is not None and len(s_udp) >= 30:
        out["recall_udp"] = float((s_udp > thr).mean())
    if s_neg is not None and len(s_neg):
        out["FPR_clean"] = float((s_neg > thr).mean())
    return out


def feature_groups(W, name, k):
    scan = W.y == 1
    g = {f"{name}: SCAN TCP": scan & ~W.udp_scan_dom, f"{name}: SCAN UDP": W.udp_scan_dom,
         f"{name}: clean benign": (W.y == 0) & W.clean,
         f"{name}: clean benign busy (>= k flows)": (W.y == 0) & W.clean & (W.flows >= k)}
    return {n: m for n, m in g.items() if m.sum() > 0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--fp-only", nargs="*", default=[])
    p.add_argument("--exclude-attacker-benign", nargs="*", default=[])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--cap", type=int, default=20000)
    p.add_argument("--mlp-hidden", type=int, default=7)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--min-oracle-benign", type=int, default=100,
                   help="min clean benign windows to compute an oracle 99th percentile")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    qt = 1 - args.fpr_target

    data, unl, info = {}, {}, {}
    for name in args.train + args.fp_only:
        W, X, inf = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name] = (W, X)
        unl[name], uinf = load_unlabelled(args.prepared, name, args.window, args.k)
        info[name] = {**inf, **uinf}
    print("=== WINDOWS (w = %d s, k = %d). share_SCAN / share_any_attack = contamination of the unlabelled target ==="
          % (args.window, args.k))
    print(pd.DataFrame(info).T.to_string())

    # ------------------------------------------------------------------ D22: three thresholds
    rows, missed = [], []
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
                sc = StandardScaler().fit(Xs.loc[tr])
                Xtr, ytr = sc.transform(Xs.loc[tr]), Ws.y.to_numpy()[tr]
                Xva, yva = sc.transform(Xs.loc[va]), Ws.y.to_numpy()[va]
                for mname, cands in model_grid(seed, args.mlp_hidden).items():
                    fitted = [m.fit(Xtr, ytr) for m in cands]
                    vauc = [safe_auc(yva, m.predict_proba(Xva)[:, 1]) for m in fitted]
                    m = fitted[int(np.nanargmax(vauc))]
                    thr_src = q(m.predict_proba(Xva)[:, 1][yva == 0], qt)
                    for tgt in args.train + args.fp_only:
                        Wt, Xt = data[tgt]
                        is_in = tgt == src
                        sel = (Wt.part == "test") if is_in else pd.Series(True, index=Wt.index)
                        Wsel = Wt[sel]
                        s = m.predict_proba(sc.transform(Xt[sel][feats]))[:, 1]
                        has_pos = tgt in args.train
                        pos = s[(Wsel.y == 1).to_numpy()] if has_pos else None
                        tcp = s[((Wsel.y == 1) & ~Wsel.udp_scan_dom).to_numpy()] if has_pos else None
                        udp = s[Wsel.udp_scan_dom.to_numpy()] if has_pos else None
                        neg = s[((Wsel.y == 0) & Wsel.clean).to_numpy()]
                        thr = {"source": thr_src,
                               "label_free": np.nan if is_in else
                               q(m.predict_proba(sc.transform(unl[tgt][feats]))[:, 1], qt),
                               "oracle": q(neg, qt) if len(neg) >= args.min_oracle_benign else np.nan}
                        setting = "in-dataset" if is_in else ("cross-dataset" if has_pos else "false-alarm only")
                        auc = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) \
                            if has_pos and len(pos) and len(neg) else np.nan
                        for tname in THRESHOLDS:
                            if np.isnan(thr[tname]):
                                continue
                            rows.append({"features": fs_name, "model": mname, "source": src, "target": tgt,
                                         "setting": setting, "seed": seed, "threshold_type": tname,
                                         "threshold": thr[tname], "AUC_clean": auc,
                                         **rates(pos, tcp, udp, neg, thr[tname])})
                        # D23 (c): detected vs missed target scans, first seed, source threshold
                        if has_pos and not is_in and seed == args.seeds[0]:
                            sc_mask = (Wsel.y == 1).to_numpy()
                            det = pos > thr_src
                            Wp = Wsel[sc_mask]
                            for lab, mm in (("detected", det), ("missed", ~det)):
                                if mm.sum():
                                    missed.append({"features": fs_name, "model": mname, "source": src, "target": tgt,
                                                   "group": lab, "windows": int(mm.sum()),
                                                   "share_udp": float(Wp.udp_scan_dom.to_numpy()[mm].mean()),
                                                   **{f: float(np.nanmedian(Wp[f].to_numpy(dtype=float)[mm]))
                                                      for f in RAW if f in Wp}})
                print(f"  [{fs_name}] source {src} seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step3c_results_per_seed.csv"), index=False)
    metrics = [c for c in ["AUC_clean", "recall", "recall_tcp", "recall_udp", "FPR_clean", "threshold"] if c in R]
    S = R.groupby(["features", "setting", "source", "target", "model", "threshold_type"])[metrics] \
        .agg(["mean", "std"]).round(3)
    S.to_csv(os.path.join(args.out, "step3c_summary.csv"))

    # compact comparison: one row per direction/model, mean over seeds, the three thresholds side by side
    M = R.groupby(["features", "setting", "source", "target", "model", "threshold_type"])[
        [c for c in ["recall", "recall_tcp", "recall_udp", "FPR_clean"] if c in R]].mean()
    C = M.unstack("threshold_type")
    C.columns = [f"{a}|{b}" for a, b in C.columns]
    order = [f"{a}|{b}" for a in ["recall", "recall_tcp", "recall_udp", "FPR_clean"] for b in THRESHOLDS
             if f"{a}|{b}" in C.columns]
    C = C[order].round(3)
    C.to_csv(os.path.join(args.out, "step3c_threshold_comparison.csv"))
    print("\n=== D22: THRESHOLD COMPARISON (mean over seeds). source = Step 3; label_free = 99th pct of ALL unlabelled"
          "\n    target windows (deployable); oracle = 99th pct of target clean benign (upper bound, NOT deployable) ===")
    for fs in FEATURE_SETS:
        print(f"\n--- feature set: {fs}")
        print(C.loc[fs].to_string())

    # ------------------------------------------------------------------ D23 (a), (b): feature diagnostics
    G, shift = [], []
    for name in args.train + args.fp_only:
        W = data[name][0]
        for gname, mask in feature_groups(W, name, args.k).items():
            row = {"group": gname, "windows": int(mask.sum())}
            for f in RAW:
                if f in W:
                    v = W.loc[mask, f].astype(float).dropna()
                    row[f] = f"{q(v, .25):.3g} / {q(v, .5):.3g} / {q(v, .75):.3g}" if len(v) else "-"
            G.append(row)
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(args.out, "step3c_feature_groups.csv"), index=False)
    print("\n=== D23 (a): raw window features per group, quartiles Q1 / median / Q3 ===")
    print(G.to_string(index=False))

    for a in args.train:
        for b in args.train:
            if a == b:
                continue
            Wa, Wb = data[a][0], data[b][0]
            for kind, ma, mb in (("TCP scans", (Wa.y == 1) & ~Wa.udp_scan_dom, (Wb.y == 1) & ~Wb.udp_scan_dom),
                                 ("target TCP scans vs source clean benign", (Wa.y == 1) & ~Wa.udp_scan_dom,
                                  (Wb.y == 0) & Wb.clean)):
                row = {"target": a, "source": b, "comparison": kind, "n_target": int(ma.sum()), "n_source": int(mb.sum())}
                for f in RAW:
                    if f in Wa:
                        x, y = Wa.loc[ma, f].astype(float).dropna(), Wb.loc[mb, f].astype(float).dropna()
                        row[f] = float(roc_auc_score(np.r_[np.ones(len(x)), np.zeros(len(y))], np.r_[x, y])) \
                            if len(x) >= 10 and len(y) >= 10 else np.nan
                shift.append(row)
    SH = pd.DataFrame(shift)
    SH.to_csv(os.path.join(args.out, "step3c_positive_shift_auc.csv"), index=False)
    print("\n=== D23 (b): per-feature AUC, target windows vs source windows (0.5 = same distribution;"
          "\n    > 0.5 = larger in the target). Row 1 per pair: positive-class shift. Row 2: target scans vs source benign ===")
    print(SH.round(3).to_string(index=False))

    MS = pd.DataFrame(missed)
    MS.to_csv(os.path.join(args.out, "step3c_missed_vs_detected.csv"), index=False)
    print(f"\n=== D23 (c): medians of target SCAN windows detected vs missed (seed {args.seeds[0]}, source threshold) ===")
    print(MS.round(3).to_string(index=False))

    json.dump({**vars(args), "features": FEATURE_SETS, "windows": info},
              open(os.path.join(args.out, "step3c_settings.json"), "w"), indent=2, default=str)
    print(f"\nsaved {args.out}/step3c_results_per_seed.csv, step3c_summary.csv, step3c_threshold_comparison.csv,"
          f" step3c_feature_groups.csv, step3c_positive_shift_auc.csv, step3c_missed_vs_detected.csv, step3c_settings.json")


if __name__ == "__main__":
    main()