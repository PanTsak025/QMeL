"""
STEP 2c - Is the collapse of the volume-matched AUC in BoT-IoT a LABEL problem or a FEATURE problem?

Background (Step 2b, DECISIONS.md D14): against benign windows with >= k flows ("busy benign"), every candidate
feature drops to AUC ~ 0.5 in BoT-IoT, while in ToN-IoT the features still separate. In BoT-IoT 93% of benign
flows come from machines that also scan. Two explanations:
  (1) label noise: busy "benign" windows of attacking machines are in fact scanning -> features separate again
      when busy benign windows come only from machines that NEVER send attack traffic;
  (2) feature insufficiency: busy benign traffic genuinely looks like scanning -> AUC stays ~ 0.5 also there.

Uses only the windows saved by Step 2b (prepared/windows_<name>_w<w>.parquet); no CSV is reloaded.
A machine is "attacking" if it sends >= 1 attack flow (any family) in any window of that window size.

Comparisons (SCAN windows vs ...):
  B_all              all benign windows                         (= Step 2b main AUC)
  B_busy             benign windows with >= k flows             (= Step 2b volume-matched AUC)
  B_busy_clean       busy benign windows of NEVER-attacking machines
  B_busy_attacker    busy benign windows of attacking machines

Usage (from study2_crossdataset/):
    python step2c_label_check.py --names BoT-IoT ToN-IoT
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FEATURES = ["log_flows", "distinct_dports", "short_distinct_dports", "short_distinct_dsts", "bytes_per_pkt",
            "noreply_share", "short_share", "halfopen_share", "halfopen_distinct_dports"]


def auc(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 10 or len(b) < 10:
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a.to_numpy(), b.to_numpy()])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250)
    rows, meds = [], []

    for name in args.names:
        W = pd.read_parquet(os.path.join(args.prepared, f"windows_{name}_w{args.window}.parquet"))
        attacking = set(W.loc[W.attack_flows > 0, "IPV4_SRC_ADDR"].astype(str))
        att_host = W.IPV4_SRC_ADDR.astype(str).isin(attacking)
        scan = W.scan_flows >= args.k
        benign = W.attack_flows == 0
        busy = W.flows >= args.k
        groups = {"B_all": benign, "B_busy": benign & busy,
                  "B_busy_clean": benign & busy & ~att_host, "B_busy_attacker": benign & busy & att_host}
        print(f"\n######## {name} (window {args.window} s, k = {args.k}): {len(attacking)} attacking machines")
        print("  windows: SCAN %d | " % scan.sum() + " | ".join(f"{g} {m.sum():,}" for g, m in groups.items()))
        for f in FEATURES:
            if f not in W:
                continue
            rows.append({"dataset": name, "feature": f,
                         **{f"AUC_vs_{g}": auc(W.loc[scan, f], W.loc[m, f]) for g, m in groups.items()}})
        for label, m in {"SCAN": scan, "B_busy_clean": groups["B_busy_clean"],
                         "B_busy_attacker": groups["B_busy_attacker"]}.items():
            meds.append({"dataset": name, "group": label, "windows": int(m.sum()),
                         **{f: W.loc[m, f].median() for f in FEATURES if f in W}})
        top = W.loc[groups["B_busy_attacker"], "IPV4_SRC_ADDR"].astype(str).value_counts().head(5)
        if len(top):
            print("  attacking machines with the most busy 'benign' windows: " +
                  ", ".join(f"{ip} ({n})" for ip, n in top.items()))

    R = pd.DataFrame(rows)
    M = pd.DataFrame(meds)
    R.to_csv(os.path.join(args.out, "step2c_label_check_auc.csv"), index=False)
    M.to_csv(os.path.join(args.out, "step2c_label_check_medians.csv"), index=False)
    print("\n=== AUC of SCAN windows vs each benign group (0.5 = indistinguishable) ===")
    print(R.round(3).to_string(index=False))
    print("\n=== Medians: SCAN vs busy benign of never-attacking vs attacking machines ===")
    print(M.round(3).to_string(index=False))
    print("\nReading: if AUC_vs_B_busy_clean is far from 0.5 while AUC_vs_B_busy_attacker is ~0.5, the busy 'benign'"
          "\nwindows of attacking machines behave like scans -> label noise (explanation 1). If both are ~0.5 ->"
          "\nthe features cannot separate busy benign traffic from scanning (explanation 2).")
    print(f"\nsaved {args.out}/step2c_label_check_auc.csv, step2c_label_check_medians.csv")


if __name__ == "__main__":
    main()