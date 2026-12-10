"""
STEP 5c - Which CIDDS-001 scans are missed? Per-run diagnostic of the Step 5b confirmation (DECISIONS.md D36, POST HOC).

Step 5b (D35): on CIDDS-001 the frozen pooled models keep false alarms at 0.8% but catch only ~0.56-0.63 of the scan
windows, and almost no ping sweeps. This script explains WHICH scan windows are missed; it changes no result and no
model. It reproduces the Step 5b training exactly (same rows, seeds, models, label-free threshold) and reports:
  (a) recall per scan RUN (CIDDS attackID) with the run's parameters (attackDescription, e.g. nmap options), its
      number of windows and the median window features -> are the missed windows specific runs (e.g. slow scans)?
  (b) medians of CIDDS scan windows detected vs missed (mean detection over seeds and models >= 0.5 vs < 0.5)
  (c) positive-class shift: per-feature AUC of CIDDS port-scan windows vs BoT-IoT and ToN-IoT TCP scan windows, and
      vs CIDDS clean benign windows (0.5 = same distribution), as in D23
Needs the flow file WITH attackID / attackDescription (step5_cidds_to_netflow.py after the D36 change).

Usage (from study2_crossdataset/):
    python step5c_cidds_missed_scans.py                    # classical models (LogReg, RF, MLP-50, Fourier-additive)
    python step5c_cidds_missed_scans.py --with-quantum     # + Q-VQC, Q-QMeL (slower)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from step3_classical_baselines import FEATURE_SETS, balanced_sample, chrono_split, load_windows
from step3d_prevalence_and_pooling import load_unlabelled, mixture_threshold
from step6_learning_curves_variants import fit_models

FEATS = FEATURE_SETS["full"]
RAW = ["flows", "short_distinct_dports", "short_distinct_dsts", "distinct_dports", "bytes_per_pkt", "halfopen_share",
       "tcp_share", "udp_share", "noreply_share"]


def window_runs(flows_csv, w):
    """Dominant scan run (attackID, type, description) of every (source, window), from Recon flows only."""
    F = pd.read_csv(flows_csv, usecols=["IPV4_SRC_ADDR", "FLOW_START_MILLISECONDS", "Attack", "attackID",
                                        "attackDescription"], dtype={"attackID": str, "attackDescription": str})
    F = F[F.Attack.isin(["portScan", "pingScan"])]
    F["win"] = F.FLOW_START_MILLISECONDS // (w * 1000)
    g = F.groupby(["IPV4_SRC_ADDR", "win"])
    V = g.attackID.agg(lambda a: a.value_counts().index[0]).rename("run").reset_index()
    runs = (F.groupby("attackID").agg(type=("Attack", "first"), description=("attackDescription", "first"),
                                      flows=("Attack", "size"), start_ms=("FLOW_START_MILLISECONDS", "min"),
                                      end_ms=("FLOW_START_MILLISECONDS", "max"))
            .reset_index().rename(columns={"attackID": "run"}))
    runs["duration_s"] = (runs.end_ms - runs.start_ms) / 1000
    runs["flows_per_s"] = runs.flows / runs.duration_s.clip(lower=1)
    return V, runs.drop(columns=["start_ms", "end_ms"])


def shift_auc(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 10 or len(b) < 10:
        return np.nan
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a.to_numpy(), b.to_numpy()]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="CIDDS-001")
    p.add_argument("--flows-csv", default="prepared/NF-CIDDS-001.csv")
    p.add_argument("--with-quantum", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results/step5c_cidds")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 60)
    # frozen Step 4 / 5b settings (D27, D28)
    args = SimpleNamespace(mlp_hidden=7, freqs=[0.5, 1.0], skip_quantum=not a.with_quantum, vqc_map_layers=1,
                           var_layers=2, vqc_steps=300, vqc_batch=64, vqc_lr=0.05, qmel_map_layers=3, qmel_steps=300,
                           qmel_batch=64, qmel_lr=0.03, qmel_cost="normalized", n_ref=200, eval_every=25, eval_rows=1000)
    cap, qt, prev, draws, max_unl = 1000, 0.99, 0.001, 20, 50000

    data = {}
    for name in ["BoT-IoT", "ToN-IoT"]:
        W, X, _ = load_windows(a.prepared, name, a.window, a.k, name == "BoT-IoT")
        W["part"] = chrono_split(W)
        data[name] = (W, X[FEATS].to_numpy(float))
    Wc, Xc, _ = load_windows(a.prepared, a.target, a.window, a.k, False)
    Wc["IPV4_SRC_ADDR"] = Wc.IPV4_SRC_ADDR.astype(str)
    V, runs = window_runs(a.flows_csv, a.window)
    V["IPV4_SRC_ADDR"] = V.IPV4_SRC_ADDR.astype(str)
    Wc = Wc.merge(V, on=["IPV4_SRC_ADDR", "win"], how="left")
    Xc = Xc[FEATS].to_numpy(float)
    Xu, att, _ = load_unlabelled(a.prepared, a.target, a.window, False)
    Xu = Xu[FEATS].to_numpy(float)
    pos_m = (Wc.y == 1).to_numpy()
    neg_m = ((Wc.y == 0) & Wc.clean).to_numpy()

    det = {}                                                   # model -> list over seeds of detection (0/1) per scan window
    t0 = time.time()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)                      # identical rows to Steps 4 / 5b (pooled)
        tr_X, tr_y, va_X, va_y = [], [], [], []
        for d in ["BoT-IoT", "ToN-IoT"]:
            W, X = data[d]
            tr = balanced_sample(W.index[(W.part == "train") & (W.y == 1)].to_numpy(),
                                 W.index[(W.part == "train") & (W.y == 0)].to_numpy(), cap, rng)
            va = W.index[W.part == "val"].to_numpy()
            tr_X.append(X[tr]); tr_y.append(W.y.to_numpy()[tr]); va_X.append(X[va]); va_y.append(W.y.to_numpy()[va])
        scorers = fit_models(np.vstack(tr_X), np.concatenate(tr_y), np.vstack(va_X), np.concatenate(va_y), seed, args)
        for mname, score in scorers.items():
            r = np.random.default_rng([seed, 99])
            ben = np.flatnonzero(~att)
            ben = r.choice(ben, min(len(ben), max_unl), replace=False)
            s_ben, s_att = score(Xu[ben]), (score(Xu[att]) if att.any() else np.array([]))
            lf = [mixture_threshold(s_ben, s_att, prev, r, qt)[0] for _ in range(draws)]
            s = score(Xc[pos_m])
            det.setdefault(mname, []).append(np.mean([s > t for t in lf], axis=0))   # detection prob. per window
        print(f"  seed {seed} done ({time.time() - t0:.0f}s)")

    S = Wc[pos_m].reset_index(drop=True)
    for m, v in det.items():
        S[f"det|{m}"] = np.mean(v, axis=0)
    mcols = [c for c in S if c.startswith("det|")]
    S["det|mean"] = S[mcols].mean(axis=1)

    # (a) per run
    R = (S.groupby("run").agg(windows=("det|mean", "size"), **{c.split("|")[1]: (c, "mean") for c in mcols + ["det|mean"]},
                              **{f"med_{f}": (f, "median") for f in ["flows", "short_distinct_dports", "short_distinct_dsts",
                                                                      "bytes_per_pkt", "halfopen_share"]})
         .reset_index().merge(runs, on="run", how="left").sort_values("mean"))
    R.to_csv(os.path.join(a.out, "step5c_recall_per_run.csv"), index=False)
    print("\n=== (a) recall per CIDDS scan run (label-free threshold, mean over seeds; 'mean' = over models), lowest first ===")
    show = ["run", "type", "windows", "mean"] + [c.split("|")[1] for c in mcols] + \
           ["med_flows", "med_short_distinct_dports", "med_short_distinct_dsts", "med_bytes_per_pkt",
            "med_halfopen_share", "flows_per_s", "duration_s", "description"]
    print(R[show].round(3).to_string(index=False))
    w_by_run = R.assign(missed=R.windows * (1 - R["mean"]))
    top = w_by_run.sort_values("missed", ascending=False)
    share = top.missed.cumsum() / top.missed.sum()
    print(f"\n{int((share <= 0.8).sum()) + 1} of {len(R)} runs account for 80% of the missed scan windows.")

    # (b) detected vs missed windows
    S["group"] = np.where(S["det|mean"] >= 0.5, "detected", "missed")
    M = S.groupby("group")[RAW].median()
    M.insert(0, "windows", S.groupby("group").size())
    M.to_csv(os.path.join(a.out, "step5c_detected_vs_missed.csv"))
    print("\n=== (b) medians of CIDDS scan windows detected (>= 0.5) vs missed (< 0.5), mean detection over models ===")
    print(M.round(3).to_string())

    # (c) positive-class shift (D23 style)
    rows = []
    cps = S[S.run.isin(runs.loc[runs.type == "portScan", "run"])]
    ben = Wc[neg_m]
    for name in ["BoT-IoT", "ToN-IoT"]:
        W = data[name][0]
        ref = W[(W.y == 1) & ~W.udp_scan_dom]
        rows.append({"comparison": f"CIDDS portScan vs {name} TCP scans", **{f: shift_auc(cps[f], ref[f]) for f in RAW}})
    rows.append({"comparison": "CIDDS portScan vs CIDDS clean benign", **{f: shift_auc(cps[f], ben[f]) for f in RAW}})
    rows.append({"comparison": "CIDDS MISSED scans vs CIDDS clean benign",
                 **{f: shift_auc(S.loc[S.group == "missed", f], ben[f]) for f in RAW}})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(a.out, "step5c_shift_auc.csv"), index=False)
    print("\n=== (c) per-feature AUC (0.5 = same distribution; > 0.5 = larger in the first group) ===")
    print(C.round(3).to_string(index=False))
    json.dump({**vars(a), "frozen": vars(args)}, open(os.path.join(a.out, "step5c_settings.json"), "w"), indent=2, default=str)
    print(f"\nsaved {a.out}/step5c_recall_per_run.csv, step5c_detected_vs_missed.csv, step5c_shift_auc.csv")


if __name__ == "__main__":
    main()