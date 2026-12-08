"""
STEP 1 - Look at one NetFlow dataset before doing anything with it.

Question: what is in the file? We check, and print WHY each check matters:
  1. columns and types              -> which raw signals exist (flags, packets, bytes, timing, IPs, ports)
  2. rows, NaN / inf per column     -> data quality
  3. labels (binary Label + Attack) -> which classes exist, how big the Recon class is, how imbalanced
  4. key columns present?           -> can we build behaviour WINDOWS (needs source IP + flow start time)?
  5. exact duplicates and conflicts -> leakage risk (same feature vector twice) and unlearnable rows
  6. attackers and time span        -> are attacks done by a few IPs / in a few time blocks?
                                       (if yes: IPs and time are SHORTCUTS, and random splits LEAK)
  7. first look at Recon vs Benign  -> medians of a few raw columns, to build intuition

Nothing is modified or saved except a small JSON summary. Reads the CSV in chunks (works for large files).

Usage:
    cd study2_crossdataset && python step1_inventory.py --csv ../data/NetFlow-v3/NF-UNSW-NB15-v3.csv --family "recon|scan"
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

# columns that identify WHO/WHEN rather than describe behaviour (excluded from the duplicate check)
ID_LIKE = re.compile(r"(ADDR|_IP$|^IP|PORT|FLOW_START|FLOW_END|_START_|_END_|TIMESTAMP|^TS$|FLOW_ID)", re.I)
KEY_COLUMNS = {
    "source IP":        (r"SRC.*ADDR|SRC_IP", "group flows per attacker/host into behaviour windows"),
    "destination IP":   (r"DST.*ADDR|DST_IP", "count how many hosts a source touches (fan-out)"),
    "destination port": (r"DST_PORT", "count how many ports a source probes (fan-out)"),
    "flow start time":  (r"FLOW_START|START_MILLI|TIMESTAMP", "cut traffic into time windows; time-based splits"),
    "TCP flags":        (r"TCP_FLAGS", "failed probes show up as SYN-only / RST patterns"),
    "packets":          (r"IN_PKTS|OUT_PKTS", "scans use tiny flows (1-2 packets)"),
    "bytes":            (r"IN_BYTES|OUT_BYTES", "scans use small, similar probes"),
    "duration":         (r"DURATION", "scans use very short flows"),
}


def find(cols, pattern):
    return [c for c in cols if re.search(pattern, c, re.I)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--family", default="recon", help="keyword(s) for the attack family, regex, e.g. 'recon|scan'")
    p.add_argument("--chunksize", type=int, default=1_000_000)
    p.add_argument("--sample-per-class", type=int, default=50_000, help="rows kept per class for the medians")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fam_re = re.compile(args.family, re.I)

    head = pd.read_csv(args.csv, nrows=1000)
    cols = list(head.columns)
    label_col = next((c for c in cols if c.lower() == "label"), None)
    attack_col = next((c for c in cols if c.lower() in ("attack", "attack_cat", "category", "type")), None)
    print(f"=== 1. COLUMNS ({len(cols)}) ===  file: {args.csv}")
    for c in cols:
        print(f"  {c:40s} {str(head[c].dtype)}")
    print(f"  label column: {label_col!r}   attack-name column: {attack_col!r}")

    print("\n=== 4. KEY COLUMNS FOR BEHAVIOUR WINDOWS (present? -> why we need it) ===")
    key_found = {}
    for name, (pat, why) in KEY_COLUMNS.items():
        hit = find(cols, pat)
        key_found[name] = hit
        print(f"  {'OK ' if hit else 'MISSING'} {name:17s} {hit}  -> {why}")

    num_cols = [c for c in cols if c not in (label_col, attack_col) and pd.api.types.is_numeric_dtype(head[c])]
    beh_cols = [c for c in num_cols if not ID_LIKE.search(c)]          # behaviour-only columns
    src_col = (key_found["source IP"] or [None])[0]
    t_col = (key_found["flow start time"] or [None])[0]

    n, bad = 0, pd.Series(0, index=num_cols, dtype="int64")
    label_counts, attack_counts = {}, {}
    hashes, attacks = [], []
    src_per_class, time_per_class = {}, {}
    samples = {}
    for chunk in pd.read_csv(args.csv, chunksize=args.chunksize, low_memory=False):
        n += len(chunk)
        X = chunk[num_cols].apply(pd.to_numeric, errors="coerce")
        bad += (~np.isfinite(X.to_numpy(dtype="float64"))).sum(axis=0)
        if label_col:
            for k, v in chunk[label_col].value_counts().items():
                label_counts[str(k)] = label_counts.get(str(k), 0) + int(v)
        att = chunk[attack_col].astype(str) if attack_col else chunk[label_col].astype(str)
        for k, v in att.value_counts().items():
            attack_counts[k] = attack_counts.get(k, 0) + int(v)
        # duplicates on behaviour columns only (IPs, ports, timestamps excluded)
        hashes.append(pd.util.hash_pandas_object(chunk[beh_cols], index=False).to_numpy())
        attacks.append(att.to_numpy())
        for a, sub in chunk.groupby(att):
            if src_col:
                src_per_class.setdefault(a, {})
                for ip, v in sub[src_col].value_counts().items():
                    src_per_class[a][ip] = src_per_class[a].get(ip, 0) + int(v)
            if t_col:
                t = pd.to_numeric(sub[t_col], errors="coerce")
                lo, hi = time_per_class.get(a, (np.inf, -np.inf))
                time_per_class[a] = (min(lo, t.min()), max(hi, t.max()))
            have = len(samples.get(a, []))
            if have < args.sample_per_class:
                samples[a] = pd.concat([samples.get(a, pd.DataFrame()), sub.head(args.sample_per_class - have)])
        print(f"  ... read {n:,} rows", end="\r")

    print(f"\n\n=== 2. ROWS AND DATA QUALITY ===\n  rows: {n:,}")
    nz = bad[bad > 0]
    print("  NaN/inf per column: " + ("none" if nz.empty else nz.to_string()))

    print("\n=== 3. LABELS ===")
    if label_col:
        print(f"  {label_col}: {label_counts}")
    ac = pd.Series(attack_counts).sort_values(ascending=False)
    fam = [a for a in ac.index if fam_re.search(a)]
    print((ac.to_frame("rows").assign(share_pct=lambda d: (100 * d.rows / n).round(3))).to_string())
    print(f"  -> family /{args.family}/ matches: {fam}  ({int(ac[fam].sum()) if fam else 0:,} rows)")
    benign = [a for a in ac.index if re.search(r"benign|normal", a, re.I)]

    print("\n=== 5. EXACT DUPLICATES (behaviour columns only) AND LABEL CONFLICTS ===")
    H, A = np.concatenate(hashes), np.concatenate(attacks)
    d = pd.DataFrame({"h": H, "a": A})
    uniq = d.drop_duplicates()
    per_vec = uniq.groupby("h").a.nunique()
    conflict = set(per_vec[per_vec > 1].index)
    dup_rate = 1 - len(uniq) / len(d)
    print(f"  behaviour columns used ({len(beh_cols)}): {beh_cols}")
    print(f"  rows that are exact copies of an earlier row with the same label: {dup_rate:.1%}")
    for a in [*fam, *benign]:
        s = d[d.a == a]
        print(f"    {a:20s} {1 - s.drop_duplicates().shape[0] / max(len(s), 1):.1%} duplicates")
    print(f"  feature vectors carrying >1 label: {len(conflict):,} "
          f"({d.h.isin(conflict).mean():.2%} of rows)")
    if conflict:
        pairs = uniq[uniq.h.isin(conflict)].groupby("h").a.apply(lambda s: " | ".join(sorted(s)))
        print("  most common conflicts:\n" + pairs.value_counts().head(5).to_string())

    print("\n=== 6. WHO ATTACKS, AND WHEN ===")
    for a in [*fam, *benign]:
        if src_col and a in src_per_class:
            s = pd.Series(src_per_class[a]).sort_values(ascending=False)
            print(f"  {a}: {len(s):,} distinct source IPs; top 3 send {s.head(3).sum() / s.sum():.1%} of its flows "
                  f"-> {list(s.head(3).index)}")
        if t_col and a in time_per_class:
            lo, hi = time_per_class[a]
            print(f"     time span: {pd.to_datetime(lo, unit='ms')} -> {pd.to_datetime(hi, unit='ms')}")

    print("\n=== 7. FIRST LOOK: MEDIANS, family vs benign (sample) ===")
    look = [c for c in beh_cols if re.search(r"PKTS|BYTES|DURATION|FLAGS|IAT", c, re.I)][:12]
    tab = pd.DataFrame({a: samples[a][look].apply(pd.to_numeric, errors="coerce").median()
                        for a in [*fam, *benign] if a in samples})
    print(tab.round(2).to_string())

    summary = {"csv": args.csv, "rows": n, "columns": cols, "label_col": label_col, "attack_col": attack_col,
               "family_labels": fam, "benign_labels": benign, "key_columns": key_found,
               "behaviour_columns": beh_cols, "attack_counts": attack_counts,
               "duplicate_rate": dup_rate, "conflict_vectors": len(conflict)}
    name = os.path.splitext(os.path.basename(args.csv))[0]
    with open(os.path.join(args.out, f"{name}_inventory.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nsaved {os.path.join(args.out, name + '_inventory.json')}")


if __name__ == "__main__":
    main()