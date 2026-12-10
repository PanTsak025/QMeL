"""
STEP 5 - Convert CIDDS-001 (OpenStack part) into the NetFlow-v3-style columns read by Step 2b (DECISIONS.md D31 amendment).

CIDDS-001 (Ring et al. 2017, technical report v0.1) ships UNIDIRECTIONAL NetFlow records with
  Date first seen, Duration, Proto, Src IP, Src Port, Dest IP, Dest Port, Packets, Bytes, Flags,
  class (normal / attacker / victim / suspicious / unknown), attackType (portScan, pingScan, dos, bruteForce), ...
Only the OpenStack ("internal") traffic is used: it is fully labelled (normal / attacker / victim). The external-server
traffic is not, by the authors' own account ("unknown" / "suspicious" labels), so it is left out.

Bidirectional flows (RFC 5103 convention; NetFlow v3 flows are bidirectional): a record R is a RESPONSE if a record
with the reversed 5-tuple started within --stitch-tol-ms BEFORE it (ICMP: reversed (src, dst) pair, since the ICMP type
sits in the port field). A response is folded into its initiator (OUT_PKTS / OUT_BYTES) and removed. If both start in
the same millisecond, the record whose source port is the lower one (a service port) is the response.
--no-stitch keeps every record as its own flow (sensitivity run, D31 amendment).

Column mapping to Step 2b:
  IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, PROTOCOL (6/17/1)   from Src IP, Dest IP, Dest Port, Proto
  FLOW_START_MILLISECONDS                                        Date first seen (ms)
  IN_PKTS, IN_BYTES / OUT_PKTS, OUT_BYTES                        initiator record / stitched response record
  CLIENT_TCP_FLAGS / TCP_FLAGS                                    initiator flags / OR of both directions ('.AP.SF')
  ICMP_TYPE                                                      type * 256 + code from the ICMP "Dest Port" (e.g. 8.0)
  Attack                                                         "Benign" for class normal, otherwise attackType
                                                                 (Recon family = portScan, pingScan; dos / bruteForce
                                                                 are other attacks, used only in the label-free mixture)

Usage (from study2_crossdataset/):
    python step5_cidds_to_netflow.py --csv ~/Downloads/CIDDS-001/traffic/OpenStack/CIDDS-001-internal-week1.csv \\
        ~/Downloads/CIDDS-001/traffic/OpenStack/CIDDS-001-internal-week2.csv --out prepared/NF-CIDDS-001.csv
    then: python step2b_window_features.py --csv prepared/NF-CIDDS-001.csv --names CIDDS-001 --windows 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

ALIASES = {  # normalised header -> role (header spellings differ between the report and the files)
    "datefirstseen": "start", "duration": "duration", "proto": "proto",
    "srcip": "src", "srcipaddr": "src", "srcport": "sport", "srcpt": "sport",
    "dstip": "dst", "dstipaddr": "dst", "destip": "dst", "destipaddr": "dst",
    "dstport": "dport", "dstpt": "dport", "destport": "dport", "destpt": "dport",
    "packets": "pkts", "bytes": "bytes", "flags": "flags", "class": "cls", "attacktype": "atype",
    "attackid": "aid", "attackdescription": "adesc",
}
FLAG_BITS = {"U": 32, "A": 16, "P": 8, "R": 4, "S": 2, "F": 1}
PROTO = {"TCP": 6, "UDP": 17, "ICMP": 1}


def norm(c):
    return re.sub(r"[^a-z]", "", c.lower())


def parse_bytes(s):
    s = s.str.strip()
    mult = np.select([s.str.endswith("M"), s.str.endswith("K"), s.str.endswith("G")], [1e6, 1e3, 1e9], 1.0)
    return (pd.to_numeric(s.str.replace(r"[KMG]$", "", regex=True).str.strip(), errors="coerce") * mult).round()


def parse_flags(s):
    s = s.astype(str).str.strip()
    out = np.zeros(len(s), dtype=np.int32)
    for ch, bit in FLAG_BITS.items():
        out |= np.where(s.str.contains(ch, regex=False), bit, 0).astype(np.int32)
    return out


def load_file(path, chunksize):
    head = pd.read_csv(path, nrows=0).columns
    role = {c: ALIASES[norm(c)] for c in head if norm(c) in ALIASES}
    missing = {"start", "duration", "proto", "src", "sport", "dst", "dport", "pkts", "bytes", "flags", "cls", "atype"} \
        - set(role.values())
    if missing:
        raise SystemExit(f"{os.path.basename(path)}: cannot find columns for {sorted(missing)}; header = {list(head)}")
    parts = []
    for ch in pd.read_csv(path, usecols=list(role), dtype=str, chunksize=chunksize):
        ch = ch.rename(columns=role)
        cls = ch["cls"].str.strip().str.lower()
        ch = ch[cls.isin(["normal", "attacker", "victim"])]                        # internal traffic is fully labelled
        cls = ch["cls"].str.strip().str.lower()
        proto = ch["proto"].str.strip().str.upper().map(PROTO).fillna(0).astype(np.int16)
        dport_raw = pd.to_numeric(ch["dport"].str.strip(), errors="coerce").fillna(0)
        icmp = proto == 1
        typ, code = np.floor(dport_raw), np.round((dport_raw - np.floor(dport_raw)) * 10)
        parts.append(pd.DataFrame({
            "IPV4_SRC_ADDR": ch["src"].str.strip().to_numpy(), "IPV4_DST_ADDR": ch["dst"].str.strip().to_numpy(),
            "L4_SRC_PORT": np.where(icmp, 0, pd.to_numeric(ch["sport"].str.strip(), errors="coerce").fillna(0)).astype(np.int32),
            "L4_DST_PORT": np.where(icmp, 0, dport_raw).astype(np.int32),
            "PROTOCOL": proto.to_numpy(),
            "FLOW_START_MILLISECONDS": pd.to_datetime(ch["start"].str.strip()).to_numpy(dtype="datetime64[ms]").astype(np.int64),
            "DURATION_MS": (pd.to_numeric(ch["duration"].str.strip(), errors="coerce").fillna(0) * 1000).round().astype(np.int64).to_numpy(),
            "PKTS": pd.to_numeric(ch["pkts"].str.strip(), errors="coerce").fillna(0).astype(np.int64).to_numpy(),
            "BYTES": parse_bytes(ch["bytes"]).fillna(0).astype(np.int64).to_numpy(),
            "FLAGS": parse_flags(ch["flags"]),
            "ICMP_TYPE": np.where(icmp, typ * 256 + code, 0).astype(np.int32),
                        # attacker records carry the attack type; victim records (replies of attacked hosts that could not be
            # paired with their request) are attack traffic but NOT the behaviour of a scanner -> own label (D34)
            "Attack": np.where(cls == "normal", "Benign",
                                np.where(cls == "attacker", ch["atype"].str.strip(), "VictimReply")),
                        # scan-run identifiers, kept for the per-run diagnostic only (Step 5c, D36); "---" outside attacks
            "attackID": (np.where(cls == "attacker", ch["aid"].str.strip(), "---") if "aid" in ch else "---"),
            "attackDescription": (np.where(cls == "attacker", ch["adesc"].str.strip(), "---") if "adesc" in ch else "---"),
            "capture": os.path.basename(path)}))
    return pd.concat(parts, ignore_index=True)


def stitch(D, tol_ms):
    """Mark responses (reversed key, started within tol_ms before) and fold them into their initiators."""
    D = D.sort_values("FLOW_START_MILLISECONDS", kind="stable").reset_index(drop=True)
    D["rid"] = np.arange(len(D))
    icmp = D.PROTOCOL == 1
    k = lambda a, b, pa, pb: (D.PROTOCOL.astype(str) + "|" + D[a] + "|" + D[b] + "|"
                              + np.where(icmp, 0, D[pa]).astype(str) + "|" + np.where(icmp, 0, D[pb]).astype(str))
    D["key"] = k("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT")
    D["rkey"] = k("IPV4_DST_ADDR", "IPV4_SRC_ADDR", "L4_DST_PORT", "L4_SRC_PORT")
    left = D[["rid", "rkey", "FLOW_START_MILLISECONDS"]].rename(columns={"rkey": "k"})
    right = D[["rid", "key", "FLOW_START_MILLISECONDS"]].rename(columns={"key": "k", "rid": "partner"})
    m = pd.merge_asof(left, right.assign(t=right.FLOW_START_MILLISECONDS), on="FLOW_START_MILLISECONDS", by="k",
                      direction="backward", tolerance=tol_ms, allow_exact_matches=True)
    m = m.dropna(subset=["partner"])
    m["partner"] = m.partner.astype(np.int64)
    strict = m.t < m.FLOW_START_MILLISECONDS
    tie = (m.t == m.FLOW_START_MILLISECONDS) & (D.L4_SRC_PORT.to_numpy()[m.rid] < D.L4_DST_PORT.to_numpy()[m.rid])
    resp = m[strict | tie]
    resp = resp[~resp.partner.isin(resp.rid)]                                      # an initiator is never a response
    resp = resp.drop_duplicates("partner")                                         # one response per initiator
    D["OUT_PKTS"], D["OUT_BYTES"], D["OUT_FLAGS"] = 0, 0, 0
    D.loc[resp.partner.to_numpy(), "OUT_PKTS"] = D.PKTS.to_numpy()[resp.rid]
    D.loc[resp.partner.to_numpy(), "OUT_BYTES"] = D.BYTES.to_numpy()[resp.rid]
    D.loc[resp.partner.to_numpy(), "OUT_FLAGS"] = D.FLAGS.to_numpy()[resp.rid]
    # the attack label of a pair is the initiator's unless only the response carries one (e.g. 'victim' replies)
    lab_r = D.Attack.to_numpy()[resp.rid]
    ini = resp.partner.to_numpy()
    upd = (D.Attack.to_numpy()[ini] == "Benign") & (lab_r != "Benign")
    D.loc[ini[upd], "Attack"] = lab_r[upd]
    for c in ("attackID", "attackDescription"):
        D.loc[ini[upd], c] = D[c].to_numpy()[resp.rid][upd]
    return D.drop(index=resp.rid.to_numpy()).drop(columns=["rid", "key", "rkey"]), int(len(resp))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", nargs="+", required=True, help="CIDDS-001 OpenStack (internal) week files")
    p.add_argument("--stitch-tol-ms", type=int, default=1000)
    p.add_argument("--no-stitch", action="store_true")
    p.add_argument("--l2-header-bytes", type=int, default=0,
                help="bytes subtracted per packet to go from layer-2 to IP-layer byte counts (D37: CIDDS-001 = 14, "
                    "the Ethernet header; 0 = bytes as exported, the D35 run)")
    p.add_argument("--chunksize", type=int, default=1_000_000)
    p.add_argument("--out", default="prepared/NF-CIDDS-001.csv")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, log, parts = time.time(), [], []
    for path in args.csv:
        D = load_file(os.path.expanduser(path), args.chunksize)
        n0 = len(D)
        if args.no_stitch:
            D["OUT_PKTS"], D["OUT_BYTES"], D["OUT_FLAGS"], n_resp = 0, 0, 0, 0
        else:
            D, n_resp = stitch(D, args.stitch_tol_ms)
        D = D.rename(columns={"PKTS": "IN_PKTS", "BYTES": "IN_BYTES", "FLAGS": "CLIENT_TCP_FLAGS"})
        D["TCP_FLAGS"] = D.CLIENT_TCP_FLAGS | D.OUT_FLAGS
        if args.l2_header_bytes:                                   # D37: layer-2 -> IP-layer bytes
            D["IN_BYTES"] = (D.IN_BYTES - args.l2_header_bytes * D.IN_PKTS).clip(lower=0)
            D["OUT_BYTES"] = (D.OUT_BYTES - args.l2_header_bytes * D.OUT_PKTS).clip(lower=0)
        D["FLOW_END_MILLISECONDS"] = D.FLOW_START_MILLISECONDS + D.DURATION_MS
        D = D.drop(columns=["OUT_FLAGS", "DURATION_MS"])
        log.append({"file": os.path.basename(path), "records": n0, "responses_folded": n_resp, "flows": len(D),
                    **{f"flows_{k}": int(v) for k, v in D.Attack.value_counts().items()}})
        print(f"  {os.path.basename(path)}: {n0:,} records -> {len(D):,} flows ({n_resp:,} responses folded, "
              f"{time.time() - t0:.0f}s)")
        parts.append(D)
    D = pd.concat(parts, ignore_index=True)
    D.to_csv(args.out, index=False)
    base = os.path.splitext(args.out)[0]
    json.dump({**vars(args), "files": log}, open(base + "_conversion.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print("\n=== flows per label ===")
    print(D.Attack.value_counts().to_string())
    print("\n=== sources of Recon flows (portScan / pingScan); the report names 192.168.220.16 (week 1) and "
          "192.168.220.15 (week 2) as internal attackers ===")
    rec = D[D.Attack.isin(["portScan", "pingScan"])]
    src = rec.groupby(["capture", "IPV4_SRC_ADDR", "Attack"]).size().rename("flows").reset_index()
    print(src.sort_values("flows", ascending=False).head(15).to_string(index=False))
    print(f"({len(src)} source/label rows in total; sources with a single Recon flow: {(src.flows == 1).sum()})")
    sh = (D.IN_PKTS <= 2)
    print("\n=== flows per label and file (after pairing) ===")
    print(pd.DataFrame(log).set_index("file").filter(like="flows_").fillna(0).astype(int).T.to_string())
    print(f"\nsanity: share of flows with a stitched reply {(D.OUT_PKTS > 0).mean():.3f}; short flows (<= 2 packets) "
          f"benign {sh[D.Attack == 'Benign'].mean():.3f} / portScan {sh[D.Attack == 'portScan'].mean():.3f}")
    print(f"saved {args.out}, {base}_conversion.json")


if __name__ == "__main__":
    main()