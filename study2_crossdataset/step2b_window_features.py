"""
STEP 2b - Candidate behaviour features for the Recon expert, and a cross-dataset invariance check.

Decisions implemented (see DECISIONS.md): D1 (IPs/ports/time only for grouping), D6 (candidate features),
D7 (per-source windows, label "at least k scan flows"), D11 (family = Reconnaissance; features split into
protocol-independent CORE and TCP-only AUX so that UDP scans are not invisible by construction), D12 (benign
windows: main = no attack flow at all; sensitivity = only from hosts that never send attack flows).

For every dataset, window size w and threshold k:
  labels per (source IP, window):
    SCAN       >= k family (Recon) flows from that source in the window (other traffic allowed: a scanner may
               also send background traffic)
    BENIGN     no attack flow of any kind from that source in the window
    AMBIGUOUS  everything else (1..k-1 scan flows, or other attack families without scanning) -> counted, not used
  features per window (computed from ALL flows of the source in the window, no deduplication: D3)
  report per feature: median SCAN vs BENIGN, single-feature ROC-AUC (0.5 = no separation; < 0.5 = lower in scans),
  the same on UDP-dominated SCAN windows, and the cross-dataset invariance verdict.

Pre-registered invariance rule (fixed before looking at results):
  a feature is INVARIANT if, for the main setting, its AUC lies on the SAME side of 0.5 in EVERY dataset
  AND |AUC - 0.5| >= 0.10 in every dataset.

Main setting (D7, fixed in advance): w = 10 s, k = 5. Other (w, k) are sensitivity analyses.

POST-HOC robustness checks (added after the first run, recorded in DECISIONS.md as post hoc):
  * volume-matched AUC: SCAN windows have >= k scan flows by definition, while BENIGN windows may have 1 flow.
    Count features are therefore partly high by construction. AUC_volume_matched compares SCAN windows only with
    BENIGN windows that also have >= k flows; the invariance verdict is repeated on it.
  * redundancy: Spearman correlation between the features that pass, per dataset (near-duplicates are dropped later).

TCP flags: FIN=1 SYN=2 RST=4 PSH=8 ACK=16.  ICMP_TYPE in nProbe = type * 256 + code; type 3 = destination unreachable.

Usage (from study2_crossdataset/):
    python step2b_window_features.py \
        --csv ../data/NetFlow-v3/NF-BoT-IoT-v3.csv ../data/NetFlow-v3/NF-ToN-IoT-v3.csv \
        --names BoT-IoT ToN-IoT --family "recon|scan"
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SYN, ACK = 2, 16
NEEDED = ["FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL",
          "IN_PKTS", "OUT_PKTS", "IN_BYTES", "CLIENT_TCP_FLAGS", "TCP_FLAGS", "ICMP_TYPE", "Attack"]

CORE = {  # protocol-independent: defined for TCP, UDP and ICMP probes alike
    "log_flows": "log(1 + flows from the source in the window)",
    "flows_per_s": "flows per second",
    "distinct_dports": "distinct destination ports",
    "distinct_dsts": "distinct destination hosts",
    "dport_diversity": "distinct destination ports / flows",
    "short_share": "share of flows with <= 2 packets in (probe-like)",
    "noreply_share": "share of flows with no packet back",
    "short_distinct_dports": "distinct destination ports among short flows",
    "short_distinct_dsts": "distinct destination hosts among short flows",
    "bytes_per_pkt": "mean bytes per incoming packet",
    "log_icmp_unreach_rcvd": "log(1 + ICMP 'destination unreachable' flows sent TO this source in the window)",
}
TCP_AUX = {  # only meaningful for TCP scans
    "halfopen_share": "share of TCP flows with client SYN and no client ACK",
    "halfopen_distinct_dports": "distinct destination ports among half-open TCP flows",
}
CONTEXT = {  # reported for interpretation, NOT candidate features (protocol mix is likely dataset-specific)
    "tcp_share": "share of TCP flows", "udp_share": "share of UDP flows",
}


def load(csv, family_re):
    cols = pd.read_csv(csv, nrows=5).columns
    use = [c for c in NEEDED if c in cols]
    dt = {c: ("category" if c in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack") else
              "int64" if c == "FLOW_START_MILLISECONDS" else "float32") for c in use}
    d = pd.read_csv(csv, usecols=use, dtype=dt, low_memory=False)
    att = d["Attack"].astype(str)
    fam = sorted(a for a in att.unique() if re.search(family_re, a, re.I))
    ben = sorted(a for a in att.unique() if re.search(r"benign|normal", a, re.I))
    d["is_scan"] = att.isin(fam).to_numpy()
    d["is_attack"] = (~att.isin(ben)).to_numpy()
    cf = d["CLIENT_TCP_FLAGS"] if "CLIENT_TCP_FLAGS" in d else d["TCP_FLAGS"]
    cf = cf.fillna(0).astype("int32")
    d["tcp"] = (d.PROTOCOL == 6).to_numpy()
    d["udp"] = (d.PROTOCOL == 17).to_numpy()
    d["short"] = (d.IN_PKTS <= 2).to_numpy()
    d["noreply"] = (d.OUT_PKTS == 0).to_numpy()
    d["halfopen"] = (d.tcp & ((cf & SYN) > 0) & ((cf & ACK) == 0)).to_numpy()
    icmp_t = d["ICMP_TYPE"].fillna(0).astype("int64") // 256 if "ICMP_TYPE" in d else 0
    d["icmp_unreach"] = ((d.PROTOCOL == 1) & (icmp_t == 3)).to_numpy()
    return d.drop(columns=["Attack", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "ICMP_TYPE"], errors="ignore"), fam, ben


def windows(d, w):
    """One row per (source IP, window) with label counts and candidate features."""
    win = d.FLOW_START_MILLISECONDS // (w * 1000)
    g = d.assign(win=win).groupby(["IPV4_SRC_ADDR", "win"], observed=True)
    W = g.agg(flows=("is_scan", "size"), scan_flows=("is_scan", "sum"), attack_flows=("is_attack", "sum"),
              distinct_dports=("L4_DST_PORT", "nunique"), distinct_dsts=("IPV4_DST_ADDR", "nunique"),
              short_share=("short", "mean"), noreply_share=("noreply", "mean"),
              tcp_share=("tcp", "mean"), udp_share=("udp", "mean"),
              in_bytes=("IN_BYTES", "sum"), in_pkts=("IN_PKTS", "sum"))
    # scan-protocol mix: share of the window's SCAN flows that are UDP (for the UDP breakdown only)
    W["udp_scan"] = 0.0
    sc = d[d.is_scan].assign(win=win[d.is_scan])
    if len(sc):
        W["udp_scan"] = sc.groupby(["IPV4_SRC_ADDR", "win"], observed=True).udp.mean().reindex(W.index).fillna(0).to_numpy()
    sh = d[d.short].assign(win=win[d.short]).groupby(["IPV4_SRC_ADDR", "win"], observed=True)
    W["short_distinct_dports"] = sh.L4_DST_PORT.nunique().reindex(W.index).fillna(0).to_numpy()
    W["short_distinct_dsts"] = sh.IPV4_DST_ADDR.nunique().reindex(W.index).fillna(0).to_numpy()
    tc = d[d.tcp].assign(win=win[d.tcp]).groupby(["IPV4_SRC_ADDR", "win"], observed=True)
    W["halfopen_share"] = tc.halfopen.mean().reindex(W.index).to_numpy()          # NaN if no TCP flow
    ho = d[d.halfopen].assign(win=win[d.halfopen]).groupby(["IPV4_SRC_ADDR", "win"], observed=True)
    W["halfopen_distinct_dports"] = ho.L4_DST_PORT.nunique().reindex(W.index).fillna(0).to_numpy()
    # ICMP unreachable replies are flows FROM the probed host TO the scanner -> count them per destination
    un = d[d.icmp_unreach].assign(win=win[d.icmp_unreach]).groupby(["IPV4_DST_ADDR", "win"], observed=True).size()
    un.index = un.index.set_names(["IPV4_SRC_ADDR", "win"])
        # align on plain (IP string, window) keys: robustness only (results unchanged); reindexing two categorical
    # MultiIndexes with different code widths fails in recent pandas when there are few ICMP replies
    plain = lambda ix: pd.MultiIndex.from_arrays([ix.get_level_values(0).astype(str), ix.get_level_values(1)])
    un.index = plain(un.index)
    W["log_icmp_unreach_rcvd"] = np.log1p(un.reindex(plain(W.index)).fillna(0).to_numpy())
    W["log_flows"] = np.log1p(W.flows)
    W["flows_per_s"] = W.flows / w
    W["dport_diversity"] = W.distinct_dports / W.flows
    W["bytes_per_pkt"] = W.in_bytes / W.in_pkts.replace(0, np.nan)
    return W.drop(columns=["in_bytes", "in_pkts"])


def auc(scan, ben):
    s, b = scan.dropna(), ben.dropna()
    if len(s) < 10 or len(b) < 10:
        return np.nan
    y = np.r_[np.ones(len(s)), np.zeros(len(b))]
    return roc_auc_score(y, np.r_[s.to_numpy(), b.to_numpy()])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", nargs="+", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--family", default="recon|scan")
    p.add_argument("--windows", type=int, nargs="+", default=[10, 60])
    p.add_argument("--k", type=int, nargs="+", default=[3, 5, 10])
    p.add_argument("--main-window", type=int, default=10)
    p.add_argument("--main-k", type=int, default=5)
    p.add_argument("--min-udp-windows", type=int, default=30, help="min UDP-dominated scan windows to report their AUC")
    p.add_argument("--prepared", default="prepared")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    assert len(args.csv) == len(args.names)
    os.makedirs(args.prepared, exist_ok=True); os.makedirs(args.out, exist_ok=True)
    feats = {**CORE, **TCP_AUX, **CONTEXT}
    counts, rows, main_windows = [], [], {}

    for csv, name in zip(args.csv, args.names):
        print(f"\n######## {name}: loading {csv}")
        d, fam, ben = load(csv, args.family)
        print(f"  flows {len(d):,} | family labels {fam} | benign labels {ben}")
        attacker_hosts = set(d.loc[d.is_attack, "IPV4_SRC_ADDR"].astype(str))
        for w in args.windows:
            W = windows(d, w)
            path = os.path.join(args.prepared, f"windows_{name}_w{w}.parquet")
            W.reset_index().assign(win_start_ms=lambda x: x.win * w * 1000).to_parquet(path, index=False)
            never_att = ~W.index.get_level_values(0).astype(str).isin(attacker_hosts)
            for k in args.k:
                scan = W.scan_flows >= k
                benign = W.attack_flows == 0
                amb = ~scan & ~benign
                udp_dom = scan & (W.udp_scan > 0.5)
                vm = W.flows >= k                                   # volume-matched subset (post hoc)
                counts.append({"dataset": name, "window_s": w, "k": k, "SCAN": int(scan.sum()),
                               "SCAN_udp_dominated": int(udp_dom.sum()), "BENIGN": int(benign.sum()),
                               "BENIGN_with_>=k_flows": int((benign & vm).sum()),
                               "BENIGN_never_attacking_hosts": int((benign & never_att).sum()),
                               "AMBIGUOUS": int(amb.sum())})
                for f in feats:
                    rows.append({"dataset": name, "window_s": w, "k": k, "feature": f,
                                 "group": "core" if f in CORE else "tcp_aux" if f in TCP_AUX else "context",
                                 "median_SCAN": W.loc[scan, f].median(), "median_BENIGN": W.loc[benign, f].median(),
                                 "AUC": auc(W.loc[scan, f], W.loc[benign, f]),
                                 "AUC_clean_benign": auc(W.loc[scan, f], W.loc[benign & never_att, f]),
                                 "AUC_volume_matched": auc(W.loc[scan & vm, f], W.loc[benign & vm, f]),
                                 "AUC_udp_scans": auc(W.loc[udp_dom, f], W.loc[benign, f])
                                 if udp_dom.sum() >= args.min_udp_windows else np.nan})
            if w == args.main_window:   # keep the main-setting windows for the redundancy table
                mk = (W.scan_flows >= args.main_k) | (W.attack_flows == 0)
                main_windows[name] = W.loc[mk, list(CORE) + list(TCP_AUX)]
            print(f"  window {w:>3d} s: {len(W):,} source-windows -> saved {path}")

    C = pd.DataFrame(counts)
    R = pd.DataFrame(rows)
    C.to_csv(os.path.join(args.out, "step2b_window_counts.csv"), index=False)
    R.to_csv(os.path.join(args.out, "step2b_feature_separation.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)

    print("\n=== WINDOW COUNTS per dataset, window size and k ===")
    print(C.to_string(index=False))

    main = R[(R.window_s == args.main_window) & (R.k == args.main_k)]
    print(f"\n=== FEATURE SEPARATION, main setting (w = {args.main_window} s, k = {args.main_k}) ===")
    print("    AUC: 0.5 = no separation, > 0.5 = higher in SCAN windows, < 0.5 = lower in SCAN windows")
    tab = main.pivot_table(index=["group", "feature"], columns="dataset",
                           values=["median_SCAN", "median_BENIGN", "AUC", "AUC_volume_matched", "AUC_clean_benign",
                                   "AUC_udp_scans"])
    print(tab.round(3).to_string())

    def verdicts(col, label):
        out = []
        for (grp, f), s in main.groupby(["group", "feature"]):
            a = s.set_index("dataset")[col]
            ok = a.notna().all() and (np.sign(a - 0.5).nunique() == 1) and ((a - 0.5).abs() >= 0.10).all()
            out.append({"group": grp, "feature": f, "description": feats[f],
                        **{f"{label}_{k}": round(v, 3) for k, v in a.items()},
                        "direction": "higher in SCAN" if (a > 0.5).all() else "lower in SCAN" if (a < 0.5).all() else "mixed",
                        f"INVARIANT_{label}": bool(ok) if grp != "context" else "n/a (context)"})
        return pd.DataFrame(out)

    print("\n=== INVARIANCE VERDICT (pre-registered rule: same side of 0.5 in every dataset, |AUC-0.5| >= 0.10 in each) ===")
    V = verdicts("AUC", "AUC")
    VM = verdicts("AUC_volume_matched", "AUCvm")
    V = V.merge(VM[["feature"] + [c for c in VM.columns if c.startswith("AUCvm") or c.startswith("INVARIANT")]],
                on="feature").sort_values(["group", "INVARIANT_AUC"], ascending=[True, False])
    V.to_csv(os.path.join(args.out, "step2b_invariance_verdict.csv"), index=False)
    print("    INVARIANT_AUC = pre-registered verdict; INVARIANT_AUCvm = same rule on volume-matched windows (post hoc)")
    print(V.drop(columns=["description"]).to_string(index=False))

    passed = [f for f in V.loc[V.INVARIANT_AUC == True, "feature"]]  # noqa: E712
    print("\n=== REDUNDANCY (post hoc): Spearman correlation between features that passed, per dataset ===")
    for name, Wm in main_windows.items():
        c = Wm[passed].corr(method="spearman").round(2)
        c.to_csv(os.path.join(args.out, f"step2b_feature_correlation_{name}.csv"))
        print(f"\n  {name}:\n" + c.to_string())

    stab = R[R.group != "context"].groupby("feature").AUC.agg(["min", "max"]).round(3)
    print("\n=== SENSITIVITY: AUC range of each feature over all datasets, window sizes and k ===")
    print(stab.to_string())
    json.dump({"main_window": args.main_window, "main_k": args.main_k, "datasets": args.names,
               "invariance_rule": "same side of 0.5 in every dataset and |AUC-0.5| >= 0.10 in each"},
              open(os.path.join(args.out, "step2b_settings.json"), "w"), indent=2)
    print(f"\nsaved {args.out}/step2b_window_counts.csv, step2b_feature_separation.csv, step2b_invariance_verdict.csv")


if __name__ == "__main__":
    main()