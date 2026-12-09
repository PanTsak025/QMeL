"""
STEP 2 - Diagnostics: turn open questions from Step 1 into evidence BEFORE any cleaning decision.
Nothing in the data is changed. Every check states which decision (DECISIONS.md) it informs.

  A. Missing values         (D5) do the NaN bytes-per-second values come from zero-duration flows?
  B. Attacker sources       (D1, D7) what else do the family's source IPs send? any benign from them?
  C. Capture sessions       (D4) are there separate capture periods? how are classes spread over them?
  D. Family profile         (D6) protocols, TCP flags, packets per flow, destination ports, fan-out
  E. Window purity          (D7) for windows per grouping key x time window: how mixed are the labels?
                                 keys: source IP | (source IP, destination IP) | (source IP, destination port)

TCP flag bits (NetFlow TCP_FLAGS = OR of all flags seen in the flow):
  FIN=1  SYN=2  RST=4  PSH=8  ACK=16  URG=32

Usage:
    cd study2_crossdataset
    python step2_diagnostics.py --csv ../data/NetFlow-v3/NF-UNSW-NB15-v3.csv --family "recon|scan"
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

FIN, SYN, RST, PSH, ACK = 1, 2, 4, 8, 16
WANTED = ["FLOW_START_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
          "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
          "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
          "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "Label", "Attack"]


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--family", default="recon|scan")
    p.add_argument("--windows", type=int, nargs="+", default=[10, 60, 300], help="window sizes in seconds")
    p.add_argument("--session-gap-hours", type=float, default=6.0,
                   help="a pause longer than this between consecutive flows starts a new capture session")
    p.add_argument("--groupings", nargs="+", default=["src", "src_dst", "src_dport"],
                   choices=["src", "src_dst", "src_dport"], help="grouping keys for the window-purity check (E)")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {}

    cols = pd.read_csv(args.csv, nrows=5).columns
    use = [c for c in WANTED if c in cols]
    print(f"loading {len(use)} columns: {use}")
    # compact dtypes so large datasets (e.g. ToN-IoT, ~27M flows) fit in memory
    dtypes = {c: ("category" if c in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack") else
                  "int64" if c == "FLOW_START_MILLISECONDS" else "float32") for c in use}
    d = pd.read_csv(args.csv, usecols=use, dtype=dtypes, low_memory=False)
    d["Attack"] = d["Attack"].astype(str)
    for c in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR"):
        d[c] = d[c].astype(str)
    fam = sorted(a for a in d.Attack.unique() if re.search(args.family, a, re.I))
    ben = sorted(a for a in d.Attack.unique() if re.search(r"benign|normal", a, re.I))
    d["cls"] = np.where(d.Attack.isin(fam), "FAMILY", np.where(d.Attack.isin(ben), "BENIGN", "OTHER_ATTACK"))
    d["is_fam"], d["is_ben"], d["is_oth"] = (d.cls == "FAMILY") * 1.0, (d.cls == "BENIGN") * 1.0, (d.cls == "OTHER_ATTACK") * 1.0
    print(f"rows {len(d):,} | family labels {fam} | benign labels {ben}\n")

    # ---------------------------------------------------------------- A
    print("=== A. MISSING VALUES (-> D5) ===")
    for c in ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]:
        if c not in d:
            continue
        na = d[c].isna() | ~np.isfinite(d[c].astype(float))
        if not na.any():
            print(f"  {c}: no missing values"); continue
        dur = {k: float((d.loc[na, k] == 0).mean()) for k in ["FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT"] if k in d}
        dur_all = {k: float((d[k] == 0).mean()) for k in dur}
        print(f"  {c}: {na.sum():,} missing")
        for k in dur:
            print(f"     share with {k} == 0: among missing {pct(dur[k])} | among all rows {pct(dur_all[k])}")
        print(f"     class mix of missing rows: {d.loc[na, 'cls'].value_counts(normalize=True).round(3).to_dict()}")
        report[f"A_{c}"] = {"missing": int(na.sum()), "zero_duration_share": dur, "class_mix": d.loc[na, "cls"].value_counts().to_dict()}

    # ---------------------------------------------------------------- B
    print("\n=== B. WHAT DO THE FAMILY'S SOURCE IPs SEND? (-> D1, D7) ===")
    src = d.loc[d.cls == "FAMILY", "IPV4_SRC_ADDR"].unique()
    mix = d[d.IPV4_SRC_ADDR.isin(src)].groupby("IPV4_SRC_ADDR").Attack.value_counts().unstack(fill_value=0)
    print(f"  {len(src)} source IPs send family flows. Everything they send (flows per label):")
    print(mix.to_string())
    ben_from_att = int(d[(d.IPV4_SRC_ADDR.isin(src)) & (d.cls == "BENIGN")].shape[0])
    print(f"  benign flows sent BY these IPs: {ben_from_att:,}")
    as_dst = d[d.IPV4_DST_ADDR.isin(src)].cls.value_counts().to_dict()
    print(f"  flows where these IPs are the DESTINATION, by class: {as_dst}")
    sub = lambda ip: ".".join(str(ip).split(".")[:3]) + ".0/24"
    subnets = d.assign(net=d.IPV4_SRC_ADDR.map(sub)).groupby(["net", "cls"]).size().unstack(fill_value=0)
    print("  flows per SOURCE /24 subnet and class:\n" + subnets.to_string())
    report["B"] = {"family_sources": list(map(str, src)), "label_mix": mix.to_dict(), "benign_from_family_sources": ben_from_att,
                   "family_sources_as_destination": as_dst, "subnets": subnets.to_dict()}

    # ---------------------------------------------------------------- C
    print(f"\n=== C. CAPTURE SESSIONS (gap > {args.session_gap_hours} h starts a new one) (-> D4) ===")
    t = d.FLOW_START_MILLISECONDS.sort_values().to_numpy()
    gaps = np.diff(t) / 3.6e6
    cut = t[1:][gaps > args.session_gap_hours]
    bounds = [t[0], *cut, t[-1] + 1]
    d["session"] = np.searchsorted(np.array(bounds[1:-1]), d.FLOW_START_MILLISECONDS.to_numpy(), side="right")
    sess = d.groupby("session").agg(start=("FLOW_START_MILLISECONDS", "min"), end=("FLOW_START_MILLISECONDS", "max"))
    sess["start"] = pd.to_datetime(sess.start, unit="ms"); sess["end"] = pd.to_datetime(sess.end, unit="ms")
    sess = sess.join(d.groupby(["session", "cls"]).size().unstack(fill_value=0))
    print(sess.to_string())
    print(f"  largest gaps between consecutive flows (hours): {np.round(np.sort(gaps)[-5:][::-1], 1).tolist()}")
    report["C"] = {"sessions": sess.astype(str).to_dict(orient="index")}

    # ---------------------------------------------------------------- D
    print("\n=== D. WHAT DOES THE FAMILY LOOK LIKE? family vs benign (-> D6) ===")
    def profile(g):
        f = g.TCP_FLAGS.astype(int)
        cf = g.CLIENT_TCP_FLAGS.astype(int) if "CLIENT_TCP_FLAGS" in g else f
        sf = g.SERVER_TCP_FLAGS.astype(int) if "SERVER_TCP_FLAGS" in g else f
        tcp = g.PROTOCOL == 6
        out = {
            "flows": len(g),
            "TCP share": (g.PROTOCOL == 6).mean(), "UDP share": (g.PROTOCOL == 17).mean(), "ICMP share": (g.PROTOCOL == 1).mean(),
            "<=2 packets in (share)": (g.IN_PKTS <= 2).mean(),
            "no reply (OUT_PKTS == 0)": (g.OUT_PKTS == 0).mean(),
            "TCP: client SYN, no ACK (half-open)": ((cf & SYN > 0) & (cf & ACK == 0))[tcp].mean() if tcp.any() else np.nan,
            "TCP: server answered RST": ((sf & RST) > 0)[tcp].mean() if tcp.any() else np.nan,
            "TCP: handshake but no PSH (no data)": (((f & SYN) > 0) & ((f & ACK) > 0) & ((f & PSH) == 0))[tcp].mean() if tcp.any() else np.nan,
            "median IN_PKTS": g.IN_PKTS.median(), "median OUT_PKTS": g.OUT_PKTS.median(),
            "median IN_BYTES": g.IN_BYTES.median(), "median duration ms": g.FLOW_DURATION_MILLISECONDS.median(),
            "distinct dst ports": g.L4_DST_PORT.nunique(), "distinct dst hosts": g.IPV4_DST_ADDR.nunique(),
        }
        return pd.Series(out)
    prof = pd.DataFrame({c: profile(d[d.cls == c]) for c in ["FAMILY", "BENIGN", "OTHER_ATTACK"]})
    print(prof.to_string(float_format=lambda x: f"{x:.3f}"))
    for c in ["FAMILY", "BENIGN"]:
        top = d[d.cls == c].L4_DST_PORT.value_counts(normalize=True).head(10)
        print(f"  top destination ports, {c}: " + ", ".join(f"{int(k)} ({v:.1%})" for k, v in top.items()))
        if "L7_PROTO" in d:
            l7 = d[d.cls == c].L7_PROTO.value_counts(normalize=True).head(6)
            print(f"  top L7_PROTO, {c}: " + ", ".join(f"{k} ({v:.1%})" for k, v in l7.items()))
    # fan-out per (source, minute)
    d["minute"] = d.FLOW_START_MILLISECONDS // 60_000
    fo = d.groupby(["IPV4_SRC_ADDR", "minute"]).agg(flows=("cls", "size"), ports=("L4_DST_PORT", "nunique"),
                                                   hosts=("IPV4_DST_ADDR", "nunique"),
                                                   fam=("is_fam", "mean"), ben=("is_ben", "mean"))
    for name, m in [("minutes where the source sends ONLY family flows", fo.fam == 1), ("minutes where the source sends ONLY benign flows", fo.ben == 1)]:
        q = fo[m][["flows", "ports", "hosts"]].quantile([.1, .5, .9]).round(1)
        print(f"  fan-out per source per minute, {name} ({m.sum():,} source-minutes):\n" + q.to_string())
    report["D"] = prof.astype(float).to_dict()

    # ---------------------------------------------------------------- E
    print("\n=== E. WINDOW PURITY per grouping key x time window (-> D7) ===")
    keys = {"src": ["IPV4_SRC_ADDR"], "src_dst": ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"],
            "src_dport": ["IPV4_SRC_ADDR", "L4_DST_PORT"]}
    report["E"] = {}
    for gname in args.groupings:
        rows = []
        for w in args.windows:
            s = d.assign(win=d.FLOW_START_MILLISECONDS // (w * 1000)).groupby(keys[gname] + ["win"], observed=True).agg(
                n=("cls", "size"), fam=("is_fam", "mean"), ben=("is_ben", "mean"), oth=("is_oth", "mean"))
            hasfam = s[s.fam > 0]
            rows.append({"window_s": w, "windows": len(s), "windows_with_family": len(hasfam),
                         "family_pure (=100% family)": (hasfam.fam == 1).mean(),
                         "family_majority (>50%)": (hasfam.fam > .5).mean(),
                         "median family share in those": hasfam.fam.median(),
                         "family windows also containing benign": (hasfam.ben > 0).mean(),
                         "family windows also containing OTHER attacks": (hasfam.oth > 0).mean(),
                         "median flows per family window": hasfam.n.median(),
                         "family windows with < 5 flows": (hasfam.n < 5).mean(),
                         "benign-only windows": (s.ben == 1).mean(),
                         "median flows per benign-only window": s[s.ben == 1].n.median()})
        E = pd.DataFrame(rows).set_index("window_s")
        print(f"\n  grouping key: {gname} = {keys[gname]}")
        print(E.T.to_string(float_format=lambda x: f"{x:.3f}"))
        report["E"][gname] = E.to_dict(orient="index")

    name = os.path.splitext(os.path.basename(args.csv))[0]
    path = os.path.join(args.out, f"{name}_step2_diagnostics.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()