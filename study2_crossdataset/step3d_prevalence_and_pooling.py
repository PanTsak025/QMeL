"""
STEP 3d - Last classical step before freezing the pipeline (DECISIONS.md D25, D26).

  D26  coverage by pooling: train on BoT-IoT + ToN-IoT together (each source alone is kept for comparison).
       A single dataset covers one scan variant (slow vs fast) and one slice of benign behaviour (Step 3c, D24).
       Rate-normalised features are NOT added: the only one tested, dport_diversity, failed the pre-registered
       invariance rule in Step 2b, so adding ratios now would bypass that rule.
  D25  label-free threshold at realistic attack prevalence: for every target, keep all its benign windows
       (attack_flows == 0, as a sensor would see them) and add randomly drawn attack windows (any family, incl.
       ambiguous scan windows) so that attacks are p = 1% or 0.1% of the mixture; threshold = 99th percentile of
       the model scores on that unlabelled mixture (20 draws). Recall is measured on ALL scan windows of the
       evaluated target part, FPR on its clean benign windows. Only the threshold depends on the mixture.

Everything else is identical to Step 3 (features D16, inputs D18, splits D19, models D21, seeds, D15 for BoT-IoT).
Targets that are part of the training source are evaluated on their chronological TEST part, and their
label-free mixture is drawn only from windows that start at or after the first test window (no reuse of the
training period). Other targets are evaluated on all their windows. UNSW-NB15: false alarms only (D11).

Usage (from study2_crossdataset/):
    python step3d_prevalence_and_pooling.py --train BoT-IoT ToN-IoT --fp-only UNSW-NB15 --exclude-attacker-benign BoT-IoT
    python step3d_prevalence_and_pooling.py ... --window 60 --out results/w60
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

from step3_classical_baselines import FEATURE_SETS, balanced_sample, chrono_split, load_windows, model_grid, safe_auc
from step3c_threshold_diagnostics import transform


def load_unlabelled(prepared, name, w, exclude_attacker_benign):
    """All windows, labels used only to split benign / attack for the D25 mixture (not for the threshold).
    D15 consistency: for datasets whose attacker-machine benign windows are unreliable (BoT-IoT), those windows
    are dropped from the mixture, exactly as they are dropped from training and evaluation."""
    W = pd.read_parquet(os.path.join(prepared, f"windows_{name}_w{w}.parquet"))
    att = (W.attack_flows > 0).to_numpy()
    keep = np.ones(len(W), bool)
    if exclude_attacker_benign:
        attacking = set(W.loc[att, "IPV4_SRC_ADDR"].astype(str))
        keep = att | ~W.IPV4_SRC_ADDR.astype(str).isin(attacking).to_numpy()
    X = transform(W)
    ok = X.notna().all(axis=1).to_numpy() & keep
    return X[ok].reset_index(drop=True), att[ok], W.win_start_ms.to_numpy()[ok]


def mixture_threshold(s_ben, s_att, p, rng, qt):
    n_att = min(int(round(p / (1 - p) * len(s_ben))), len(s_att))
    mix = np.r_[s_ben, rng.choice(s_att, n_att, replace=False)] if n_att else s_ben
    return float(np.quantile(mix, qt)), n_att


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--fp-only", nargs="*", default=[])
    p.add_argument("--exclude-attacker-benign", nargs="*", default=[])
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fpr-target", type=float, default=0.01)
    p.add_argument("--prevalence", type=float, nargs="+", default=[0.01, 0.001])
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--cap", type=int, default=20000, help="max training windows per class PER DATASET")
    p.add_argument("--mlp-hidden", type=int, default=7)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    qt = 1 - args.fpr_target

    data, unl = {}, {}
    for name in args.train + args.fp_only:
        W, X, _ = load_windows(args.prepared, name, args.window, args.k, name in args.exclude_attacker_benign)
        W["part"] = chrono_split(W)
        data[name] = (W, X)
        unl[name] = load_unlabelled(args.prepared, name, args.window, name in args.exclude_attacker_benign)
    sources = [[s] for s in args.train] + [list(args.train)]                       # D26: each alone + pooled

    rows = []
    t0 = time.time()
    for fs_name, feats in FEATURE_SETS.items():
        for src in sources:
            src_name = "+".join(src)
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                Xtr, ytr, Xva, yva = [], [], [], []
                for d in src:                                                      # same per-dataset sampling as Step 3
                    W, X = data[d]
                    tr = balanced_sample(W.index[(W.part == "train") & (W.y == 1)].to_numpy(),
                                         W.index[(W.part == "train") & (W.y == 0)].to_numpy(), args.cap, rng)
                    va = W.index[W.part == "val"].to_numpy()
                    Xtr.append(X.loc[tr, feats]); ytr.append(W.y.to_numpy()[tr])
                    Xva.append(X.loc[va, feats]); yva.append(W.y.to_numpy()[va])
                Xtr, ytr, Xva, yva = pd.concat(Xtr), np.concatenate(ytr), pd.concat(Xva), np.concatenate(yva)
                sc = StandardScaler().fit(Xtr)
                Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
                for mname, cands in model_grid(seed, args.mlp_hidden).items():
                    fitted = [m.fit(Xtr_s, ytr) for m in cands]
                    vauc = [safe_auc(yva, m.predict_proba(Xva_s)[:, 1]) for m in fitted]
                    m = fitted[int(np.nanargmax(vauc))]
                    thr_src = float(np.quantile(m.predict_proba(Xva_s)[:, 1][yva == 0], qt))
                    for tgt in args.train + args.fp_only:
                        Wt, Xt = data[tgt]
                        in_src = tgt in src
                        sel = (Wt.part == "test") if in_src else pd.Series(True, index=Wt.index)
                        Ws = Wt[sel]
                        s = m.predict_proba(sc.transform(Xt.loc[sel, feats]))[:, 1]
                        has_pos = tgt in args.train
                        pos = s[(Ws.y == 1).to_numpy()] if has_pos else np.array([])
                        neg = s[((Ws.y == 0) & Ws.clean).to_numpy()]
                        # unlabelled pool for D25 (test period only when the target was seen in training)
                        Xu, att, t_u = unl[tgt]
                        keep = t_u >= Ws.win_start_ms.min() if in_src else np.ones(len(Xu), bool)
                        su = m.predict_proba(sc.transform(Xu.loc[keep, feats]))[:, 1]
                        s_ben, s_att = su[~att[keep]], su[att[keep]]
                        base = {"features": fs_name, "source": src_name, "target": tgt,
                                "setting": ("seen" if in_src else "unseen") + ("" if has_pos else " (false alarms only)"),
                                "model": mname, "seed": seed,
                                "AUC": float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
                                if len(pos) and len(neg) else np.nan}
                        thrs = {"source": [thr_src]}
                        n_inj = {}
                        for prev in args.prevalence:
                            r = np.random.default_rng([seed, int(prev * 1e6)])
                            out = [mixture_threshold(s_ben, s_att, prev, r, qt) for _ in range(args.draws)]
                            thrs[f"labelfree_p{prev:g}"] = [o[0] for o in out]
                            n_inj[f"labelfree_p{prev:g}"] = out[0][1]
                        for tname, tlist in thrs.items():
                            rec = [float((pos > t).mean()) for t in tlist] if len(pos) else [np.nan]
                            fpr = [float((neg > t).mean()) for t in tlist]
                            rows.append({**base, "threshold": tname, "recall": float(np.mean(rec)),
                                         "FPR_clean": float(np.mean(fpr)), "attacks_injected": n_inj.get(tname, np.nan)})
                print(f"  [{fs_name}] source {src_name} seed {seed} done ({time.time() - t0:.0f}s)")

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "step3d_results_per_seed.csv"), index=False)
    keys = ["features", "source", "target", "setting", "model"]
    A = R[R.threshold == "source"].groupby(keys).AUC.mean().round(3)
    M = R.groupby(keys + ["threshold"])[["recall", "FPR_clean"]].mean().unstack("threshold")
    M.columns = [f"{a}|{b}" for a, b in M.columns]
    order = [f"{a}|{b}" for b in ["source"] + [f"labelfree_p{x:g}" for x in args.prevalence] for a in ("recall", "FPR_clean")]
    S = pd.concat([A, M[order].round(3)], axis=1)
    S.to_csv(os.path.join(args.out, "step3d_summary.csv"))
    print(f"\n=== STEP 3d (w = {args.window} s). Mean over {len(args.seeds)} seeds (label-free: also over {args.draws} draws)."
          f"\n    source = 99th pct of source validation benign; labelfree_pX = 99th pct of an unlabelled target mixture"
          f"\n    with attack prevalence X. 'seen' = target is (part of) the training source -> its test period ===")
    for fs in FEATURE_SETS:
        print(f"\n--- feature set: {fs}")
        print(S.loc[fs].to_string())
    json.dump({**vars(args), "features": FEATURE_SETS, "sources": ["+".join(s) for s in sources]},
              open(os.path.join(args.out, "step3d_settings.json"), "w"), indent=2, default=str)
    print(f"\nsaved {args.out}/step3d_results_per_seed.csv, step3d_summary.csv, step3d_settings.json")


if __name__ == "__main__":
    main()