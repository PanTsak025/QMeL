"""
CIC-IoT-2023 (merged CSV release, 63 files) -> clean, de-duplicated, leakage-free pools
and a QMeL-ready binary task (Benign vs one attack family).

The cleaning follows the protocol of our paper
"Dataset Shortcuts and Apparent Quantum Advantage in IoT Intrusion Detection" (Sec. 3):
  * drop rows with NaN / +-inf
  * hash every row's features (cast to float64) with a 64-bit hash
  * exact duplicates are kept ONCE
  * feature vectors that appear with MORE THAN ONE label are removed entirely (no model can learn them;
    in this release they are mostly identical flood records labelled both DDoS and DoS)
  * split by content: test  <=>  hash % 5 == 0   (identical rows can never sit on both sides;
    no seed, no dependence on file order)
  * all feature statistics are fitted on the TRAIN pool only
  * Spearman |rho| >= 0.999 redundant columns dropped, log1p where it lowers |skewness|,
    negative inter-arrival times set to 0
  * window-size artefacts (`Number`, and window sums such as `Tot sum`) excluded by default:
    benign/Recon/Spoofing/BruteForce/Web use 10-packet windows, DDoS/DoS/Mirai use 100-packet windows,
    so these columns encode the label by construction.

Run it in stages so you can inspect every step (each stage writes a report to <out>/reports):

    python preprocessing/prepare_cic_iot_2023.py inventory --data CIC-IOT-2023
    python preprocessing/prepare_cic_iot_2023.py dedup     --data CIC-IOT-2023
    python preprocessing/prepare_cic_iot_2023.py write     --data CIC-IOT-2023
    python preprocessing/prepare_cic_iot_2023.py task      --attack Mirai --k 4

Outputs (all under --out, default `prepared/`, which is git-ignored):
    reports/01_inventory_labels.csv     rows per original label and family, NaN/inf counts
    reports/02_dedup_per_label.csv      duplicates / label conflicts / clean rows per label
    reports/02_dedup_per_family.csv     same per family + the naive-random-split leak bound
    reports/02_conflict_pairs.csv       which labels share identical feature vectors
    reports/03_pools_per_family.csv     train / test rows per family after the hash split
    pools/<Family>.parquet              all clean rows of a family (+ label, split, hash, order_key)
    reports/04_features_<Attack>.csv    feature audit: why dropped, log or not, single-feature stump F1,
                                        mutual information, mRMR rank, QMeL-greedy step
    tasks/<Attack>_vs_Benign.npz        X/y for train-candidates, validation and fixed test
    tasks/<Attack>_vs_Benign.json       feature lists, transforms, selected features
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd

FAMILIES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "BruteForce", "Web"]
WINDOW_ARTEFACTS = ["Number", "Tot sum"]          # encode the 10- vs 100-packet window, not behaviour
PAPER_REFERENCE = {"raw": 45_019_234, "duplicate_share": 0.533, "conflicts": 1_152_528, "clean": 19_852_712}


# ----------------------------------------------------------------------------------- helpers
def family_of(label: str) -> str | None:
    """Map one of the 34 original labels to one of 8 families (robust to case / separators)."""
    s = re.sub(r"[^a-z]", "", str(label).lower())
    if "benign" in s:
        return "Benign"
    if s.startswith("ddos"):
        return "DDoS"
    if s.startswith("dos"):
        return "DoS"
    if s.startswith("mirai"):
        return "Mirai"
    if s.startswith("recon") or "vulnerabilityscan" in s:
        return "Recon"
    if "spoofing" in s:
        return "Spoofing"
    if "bruteforce" in s:
        return "BruteForce"
    if any(k in s for k in ("sqlinjection", "xss", "uploadingattack", "commandinjection",
                            "backdoormalware", "browserhijacking")):
        return "Web"
    return None


def list_files(data_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {data_dir}")
    return files


def read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, engine="pyarrow")
    except Exception:
        return pd.read_csv(path, low_memory=False)


def label_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.strip().lower() == "label":
            return c
    raise KeyError(f"no label column in {list(df.columns)[:5]}...")


def split_valid(df: pd.DataFrame, feats: list[str]):
    """Return (float64 feature matrix, label array) for rows without NaN/inf, plus #invalid."""
    X = df[feats].to_numpy(dtype="float64", copy=True)
    ok = np.isfinite(X).all(axis=1)
    lab = df[label_column(df)].astype(str).to_numpy()
    return X[ok], lab[ok], int((~ok).sum())


def row_hash(X: np.ndarray) -> np.ndarray:
    """64-bit content hash of each float64 row (identical rows -> identical hash)."""
    X = X + 0.0  # turns -0.0 into 0.0 so they hash identically
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(dtype=np.uint64)


def order_key(h: np.ndarray) -> np.ndarray:
    """Second, decorrelated hash used to draw rows in a content-defined order (splitmix64 finaliser)."""
    with np.errstate(over="ignore"):
        k = h ^ (h >> np.uint64(33))
        k = k * np.uint64(0xFF51AFD7ED558CCD)
        k = k ^ (k >> np.uint64(33))
        k = k * np.uint64(0xC4CEB9FE1A85EC53)
        k = k ^ (k >> np.uint64(33))
    return k


def out_paths(out: str):
    p = {k: os.path.join(out, k) for k in ("reports", "pools", "tasks")}
    for d in p.values():
        os.makedirs(d, exist_ok=True)
    return p


def load_meta(out: str) -> dict:
    path = os.path.join(out, "meta.json")
    if not os.path.exists(path):
        raise FileNotFoundError("run the `inventory` stage first")
    return json.load(open(path))


# ----------------------------------------------------------------------------------- stage 1
def stage_inventory(args):
    P = out_paths(args.out)
    files = list_files(args.data)
    print(f"[1/inventory] {len(files)} CSV files in {args.data}")
    feats, label_counts, per_file, invalid_total = None, {}, [], 0
    t0 = time.time()
    for i, f in enumerate(files):
        df = read_csv(f)
        lc = label_column(df)
        cols = [c for c in df.columns if c != lc]
        if feats is None:
            feats = cols
            non_numeric = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
            if non_numeric:
                raise ValueError(f"non-numeric feature columns: {non_numeric}")
        elif cols != feats:
            raise ValueError(f"{os.path.basename(f)}: columns differ from the first file")
        X = df[feats].to_numpy(dtype="float64")
        n_bad = int((~np.isfinite(X).all(axis=1)).sum())
        invalid_total += n_bad
        for lab, n in df[lc].astype(str).value_counts().items():
            label_counts[lab] = label_counts.get(lab, 0) + int(n)
        per_file.append({"file": os.path.basename(f), "rows": len(df), "nan_or_inf_rows": n_bad})
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)}: {len(df):,} rows, {n_bad} NaN/inf "
              f"({time.time() - t0:.0f}s)")

    labels = sorted(label_counts)
    fam = {lab: family_of(lab) for lab in labels}
    unmapped = [lab for lab, f in fam.items() if f is None]
    if unmapped:
        raise ValueError(f"labels I cannot map to a family, add them to family_of(): {unmapped}")

    rep = pd.DataFrame({"label": labels, "family": [fam[l] for l in labels],
                        "rows": [label_counts[l] for l in labels]}).sort_values(["family", "label"])
    rep.to_csv(os.path.join(P["reports"], "01_inventory_labels.csv"), index=False)
    pd.DataFrame(per_file).to_csv(os.path.join(P["reports"], "01_inventory_files.csv"), index=False)
    json.dump({"files": [os.path.basename(f) for f in files], "features": feats, "labels": labels,
               "family_of_label": fam}, open(os.path.join(args.out, "meta.json"), "w"), indent=2)

    print(f"\n{len(feats)} features, {len(labels)} labels (paper: 39 features, 34 labels), "
          f"{sum(label_counts.values()):,} rows (paper: {PAPER_REFERENCE['raw']:,}), {invalid_total} NaN/inf rows")
    print(rep.groupby("family")["rows"].agg(["count", "sum"]).rename(columns={"count": "labels"})
          .reindex(FAMILIES).to_string())


# ----------------------------------------------------------------------------------- stage 2
def stage_dedup(args):
    P = out_paths(args.out)
    meta = load_meta(args.out)
    feats, labels = meta["features"], meta["labels"]
    code = {l: i for i, l in enumerate(labels)}
    files = [os.path.join(args.data, f) for f in meta["files"]]

    print(f"[2/dedup] hashing {len(files)} files")
    H, L, counts = [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        X, lab, _ = split_valid(read_csv(f), feats)
        H.append(row_hash(X))
        L.append(np.array([code[l] for l in lab], dtype=np.uint8) if len(lab) < 1000 else
                 pd.Series(lab).map(code).to_numpy(dtype=np.uint8))
        counts.append(len(X))
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)} ({time.time() - t0:.0f}s)")
    H, L = np.concatenate(H), np.concatenate(L)
    n = len(H)

    print("  sorting hashes ...")
    order = np.lexsort((L, H))                    # by hash, then label; stable -> earliest occurrence first
    hs, ls = H[order], L[order]
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sizes = np.diff(np.r_[starts, n])
    conflict_group = np.minimum.reduceat(ls, starts) != np.maximum.reduceat(ls, starts)

    keep = np.zeros(n, dtype=bool)
    keep[order[starts[~conflict_group]]] = True
    # Accounting as in the paper: exact duplicates are first collapsed per (feature vector, label);
    # each remaining (vector, label) pair whose vector carries >1 label counts as ONE conflict row.
    pair_first = np.r_[True, (hs[1:] != hs[:-1]) | (ls[1:] != ls[:-1])]
    conflict_unique = np.zeros(n, dtype=bool)
    conflict_unique[order[np.repeat(conflict_group, sizes) & pair_first]] = True

    nl = len(labels)
    valid = np.bincount(L, minlength=nl)
    kept = np.bincount(L[keep], minlength=nl)
    conf = np.bincount(L[conflict_unique], minlength=nl)
    dup = valid - kept - conf
    per_label = pd.DataFrame({"label": labels, "family": [meta["family_of_label"][l] for l in labels],
                              "rows_valid": valid, "duplicates_removed": dup,
                              "label_conflict_rows_removed": conf, "clean_rows": kept})
    per_label.to_csv(os.path.join(P["reports"], "02_dedup_per_label.csv"), index=False)

    fam = per_label.groupby("family")[["rows_valid", "duplicates_removed", "label_conflict_rows_removed",
                                       "clean_rows"]].sum().reindex(FAMILIES)
    fam["duplicate_%"] = 100 * fam.duplicates_removed / fam.rows_valid
    fam["leak_bound_naive_80_20_%"] = 0.8 * fam["duplicate_%"]   # paper Sec. 3.2
    fam.loc["Total"] = fam.sum(numeric_only=True)
    fam.loc["Total", "duplicate_%"] = 100 * fam.loc["Total", "duplicates_removed"] / fam.loc["Total", "rows_valid"]
    fam.loc["Total", "leak_bound_naive_80_20_%"] = 0.8 * fam.loc["Total", "duplicate_%"]
    fam.round(2).to_csv(os.path.join(P["reports"], "02_dedup_per_family.csv"))

    # which labels collide? (min, max) label code per conflicting group
    g_lo = np.minimum.reduceat(ls, starts)[conflict_group]
    g_hi = np.maximum.reduceat(ls, starts)[conflict_group]
    pairs = pd.DataFrame({"label_a": [labels[i] for i in g_lo], "label_b": [labels[i] for i in g_hi]})
    pairs = pairs.value_counts().rename("conflicting_feature_vectors").reset_index()
    pairs.to_csv(os.path.join(P["reports"], "02_conflict_pairs.csv"), index=False)

    np.savez_compressed(os.path.join(args.out, "dedup_index.npz"), keep=np.packbits(keep),
                        n=n, rows_per_file=np.array(counts))
    pd.set_option("display.width", 200)
    print("\n" + fam.round(2).to_string())
    print(f"\nclean rows {kept.sum():,} (paper {PAPER_REFERENCE['clean']:,}); "
          f"conflict rows {conf.sum():,} (paper {PAPER_REFERENCE['conflicts']:,})")
    print("\ntop label conflicts:\n" + pairs.head(10).to_string(index=False))


# ----------------------------------------------------------------------------------- stage 3
def stage_write(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    P = out_paths(args.out)
    meta = load_meta(args.out)
    feats, fam_of = meta["features"], meta["family_of_label"]
    idx = np.load(os.path.join(args.out, "dedup_index.npz"))
    keep = np.unpackbits(idx["keep"])[: int(idx["n"])].astype(bool)
    files = [os.path.join(args.data, f) for f in meta["files"]]

    writers, counts, offset = {}, {}, 0
    t0 = time.time()
    print(f"[3/write] writing clean rows per family to {P['pools']}")
    for i, f in enumerate(files):
        X, lab, _ = split_valid(read_csv(f), feats)
        if len(X) != idx["rows_per_file"][i]:
            raise RuntimeError(f"{f} changed since the dedup stage")
        m = keep[offset: offset + len(X)]
        offset += len(X)
        X, lab = X[m], lab[m]
        h = row_hash(X)
        df = pd.DataFrame(X, columns=feats)
        df["label"] = lab
        df["family"] = pd.Series(lab).map(fam_of).to_numpy()
        df["split"] = np.where(h % np.uint64(5) == 0, "test", "train")
        df["hash"] = h
        df["order_key"] = order_key(h)
        for fam_name, sub in df.groupby("family"):
            table = pa.Table.from_pandas(sub, preserve_index=False)
            if fam_name not in writers:
                writers[fam_name] = pq.ParquetWriter(os.path.join(P["pools"], f"{fam_name}.parquet"), table.schema)
            writers[fam_name].write_table(table.cast(writers[fam_name].schema))
            for sp, n in sub["split"].value_counts().items():
                counts[(fam_name, sp)] = counts.get((fam_name, sp), 0) + int(n)
        print(f"  [{i + 1:2d}/{len(files)}] {os.path.basename(f)}: kept {m.sum():,}/{len(m):,} ({time.time() - t0:.0f}s)")
    for w in writers.values():
        w.close()
    rep = pd.Series(counts).unstack().reindex(FAMILIES).fillna(0).astype(int)
    rep["test_%"] = (100 * rep["test"] / (rep["train"] + rep["test"])).round(2)
    rep.to_csv(os.path.join(P["reports"], "03_pools_per_family.csv"))
    print("\n" + rep.to_string())


# ----------------------------------------------------------------------------------- stage 4
def read_pool(pools_dir: str, family: str, split: str, n_first: int, columns: list[str]) -> pd.DataFrame:
    """The first n_first rows of a family/split in content-defined (order_key) order."""
    import pyarrow.dataset as ds
    dset = ds.dataset(os.path.join(pools_dir, f"{family}.parquet"), format="parquet")
    keys = dset.to_table(columns=["order_key"], filter=ds.field("split") == split)["order_key"].to_numpy()
    if len(keys) == 0:
        raise ValueError(f"no {split} rows for {family}")
    n_first = min(n_first, len(keys))
    thr = np.partition(keys, n_first - 1)[n_first - 1]
    t = dset.to_table(columns=columns + ["label", "order_key"],
                      filter=(ds.field("split") == split) & (ds.field("order_key") <= thr))
    return t.to_pandas().sort_values("order_key").head(n_first).reset_index(drop=True)


def mrmr_rank(Xs: np.ndarray, y: np.ndarray, names: list[str], top: int, rho_max: float, seed: int):
    """Greedy MI ranking that skips a feature with |Spearman rho| >= rho_max to one already chosen."""
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(Xs, y, random_state=seed)
    rho = np.abs(spearmanr(Xs).statistic) if Xs.shape[1] > 1 else np.ones((1, 1))
    rho = np.atleast_2d(np.nan_to_num(rho, nan=0.0))
    chosen = []
    for j in np.argsort(mi)[::-1]:
        if all(rho[j, c] < rho_max for c in chosen):
            chosen.append(j)
        if len(chosen) == top:
            break
    return mi, [int(j) for j in chosen]


def to_angles(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.pi * np.clip((X - lo) / span, 0.0, 1.0)


def hs_greedy(A_tr, y_tr, A_va, y_va, cand: list[int], k: int):
    """QMeL-aware forward selection on the (untrained) RY angle encoding.

    The RY product encoding has the classically computable fidelity kernel
        k(x, x') = prod_i cos^2((x_i - x'_i) / 2)
    so the Hilbert-Schmidt separation that QMeL optimises,
        D_hs = tr(rho^2) + tr(sigma^2) - 2 tr(rho sigma),
    can be evaluated exactly for any feature subset. We add, one at a time, the feature that
    maximises D_hs on train and record D_hs on validation as well.
    """
    def per_feature(A, y):
        a, b = A[y == 1], A[y == -1]
        f = lambda U, V, j: np.cos((U[:, j, None] - V[None, :, j]) / 2) ** 2
        return {j: (f(a, a, j), f(b, b, j), f(a, b, j)) for j in cand}

    def dhs(mats, S):
        aa = np.prod([mats[j][0] for j in S], axis=0).mean()
        bb = np.prod([mats[j][1] for j in S], axis=0).mean()
        ab = np.prod([mats[j][2] for j in S], axis=0).mean()
        return aa + bb - 2 * ab, aa, bb, ab

    m_tr, m_va = per_feature(A_tr, y_tr), per_feature(A_va, y_va)
    S, steps = [], []
    for _ in range(min(k, len(cand))):
        best = max((j for j in cand if j not in S), key=lambda j: dhs(m_tr, S + [j])[0])
        S.append(best)
        d_tr, aa, bb, ab = dhs(m_tr, S)
        steps.append({"feature_idx": int(best), "D_hs_train": float(d_tr), "D_hs_val": float(dhs(m_va, S)[0]),
                      "tr_rho2": float(aa), "tr_sigma2": float(bb), "tr_rho_sigma": float(ab)})
    return S, steps


def stage_task(args):
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from scipy.stats import skew

    P = out_paths(args.out)
    meta = load_meta(args.out)
    feats = list(meta["features"])
    attack = args.attack
    assert attack in FAMILIES and attack != "Benign", f"--attack must be one of {FAMILIES[1:]}"
    print(f"[4/task] Benign vs {attack}")

    # ---- pools: train candidates, validation (next rows of the train pool), fixed test ------
    n_cand, n_val, n_test = args.n_candidates, args.n_val, args.n_test
    parts = {}
    for fam, y in (("Benign", -1), (attack, 1)):
        tr = read_pool(P["pools"], fam, "train", n_cand + n_val, feats)
        te = read_pool(P["pools"], fam, "test", n_test, feats)
        if len(tr) < n_cand + n_val:
            n_c = max(len(tr) - n_val, 0)
            print(f"  [warn] {fam}: only {len(tr)} train rows -> {n_c} candidates")
        else:
            n_c = n_cand
        parts[fam] = {"cand": tr.iloc[:n_c], "val": tr.iloc[n_c:n_c + n_val], "test": te, "y": y}
        print(f"  {fam:10s} candidates {n_c:6d} | val {len(parts[fam]['val']):5d} | test {len(te):5d}")

    def stack(part):
        X = np.vstack([parts[f][part][feats].to_numpy("float64") for f in ("Benign", attack)])
        y = np.concatenate([np.full(len(parts[f][part]), parts[f]["y"]) for f in ("Benign", attack)])
        lab = np.concatenate([parts[f][part]["label"].to_numpy() for f in ("Benign", attack)])
        return X, y, lab

    X_c, y_c, lab_c = stack("cand")
    X_v, y_v, lab_v = stack("val")
    X_t, y_t, lab_t = stack("test")

    audit = pd.DataFrame(index=feats)
    audit["dropped"] = ""

    def drop(cols, reason):
        for c in cols:
            if audit.at[c, "dropped"] == "":
                audit.at[c, "dropped"] = reason

    # ---- 1. window artefacts -------------------------------------------------------------
    if not args.keep_window_features:
        drop([c for c in WINDOW_ARTEFACTS if c in feats], "window-size artefact")
    drop([c for c in args.exclude if c in feats], "excluded by user")

    # ---- 2. negative inter-arrival times -> 0 --------------------------------------------
    iat = [i for i, c in enumerate(feats) if c.strip().lower() == "iat"]
    for X in (X_c, X_v, X_t):
        for i in iat:
            X[:, i] = np.maximum(X[:, i], 0.0)

    # ---- 3. constant on the training candidates -------------------------------------------
    alive = lambda: [c for c in feats if audit.at[c, "dropped"] == ""]
    col = {c: i for i, c in enumerate(feats)}
    drop([c for c in alive() if np.nanstd(X_c[:, col[c]]) == 0], "constant in train candidates")

    # ---- 4. redundancy: Spearman |rho| >= 0.999 (keep the first in column order) ----------
    from scipy.stats import spearmanr
    a = alive()
    rho = np.abs(spearmanr(X_c[:, [col[c] for c in a]]).statistic)
    for i in range(len(a)):
        if audit.at[a[i], "dropped"]:
            continue
        for j in range(i + 1, len(a)):
            if rho[i, j] >= 0.999 and audit.at[a[j], "dropped"] == "":
                drop([a[j]], f"redundant with {a[i]} (|rho|={rho[i, j]:.4f})")

    # ---- 5. log1p where it lowers |skewness| (decided on train candidates) ----------------
    audit["log1p"] = False
    for c in alive():
        x = X_c[:, col[c]]
        if x.min() >= 0 and abs(skew(np.log1p(x))) < abs(skew(x)):
            audit.at[c, "log1p"] = True
    log_idx = [col[c] for c in alive() if audit.at[c, "log1p"]]
    for X in (X_c, X_v, X_t):
        X[:, log_idx] = np.log1p(X[:, log_idx])

    # ---- 6. shortcut audit: best single-feature stump (fit train, score validation) --------
    audit["stump_val_macroF1"] = np.nan
    for c in alive():
        st = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_c[:, [col[c]]], y_c)
        audit.at[c, "stump_val_macroF1"] = f1_score(y_v, st.predict(X_v[:, [col[c]]]), average="macro")
    flagged = [c for c in alive() if audit.at[c, "stump_val_macroF1"] >= args.shortcut_f1]
    if args.drop_shortcuts:
        drop(flagged, f"single-feature shortcut (stump F1 >= {args.shortcut_f1})")

    kept = alive()
    ki = [col[c] for c in kept]
    print(f"  kept {len(kept)}/{len(feats)} features after cleaning")

    # ---- 7. mRMR ranking (standardised, train candidates, sub-sample for speed) -----------
    rng = np.random.default_rng(args.seed)
    sub = np.concatenate([rng.choice(np.flatnonzero(y_c == s), min(args.mi_rows, (y_c == s).sum()), replace=False)
                          for s in (-1, 1)])
    sc = StandardScaler().fit(X_c[:, ki])
    mi, rank = mrmr_rank(sc.transform(X_c[sub][:, ki]), y_c[sub], kept, args.mrmr_top, 0.95, args.seed)
    audit["MI"] = np.nan
    audit["mRMR_rank"] = np.nan
    for j, c in enumerate(kept):
        audit.at[c, "MI"] = mi[j]
    for r, j in enumerate(rank):
        audit.at[kept[j], "mRMR_rank"] = r + 1

    # ---- 8. QMeL-aware greedy selection on the RY angle encoding -------------------------
    lo = np.percentile(X_c[:, ki], 1, axis=0)
    hi = np.percentile(X_c[:, ki], 99, axis=0)
    def bal(y, n):
        return np.concatenate([rng.choice(np.flatnonzero(y == s), min(n, (y == s).sum()), replace=False) for s in (-1, 1)])
    s_tr, s_va = bal(y_c, args.hs_rows), bal(y_v, args.hs_rows)
    S, steps = hs_greedy(to_angles(X_c[s_tr][:, ki], lo, hi), y_c[s_tr],
                         to_angles(X_v[s_va][:, ki], lo, hi), y_v[s_va], rank, args.k)
    audit["QMeL_greedy_step"] = np.nan
    for s, j in enumerate(S):
        audit.at[kept[j], "QMeL_greedy_step"] = s + 1
    selected = [kept[j] for j in S]
    mrmr_top_k = [kept[j] for j in rank[: args.k]]

    # ---- save ----------------------------------------------------------------------------
    audit.index.name = "feature"
    audit.sort_values(["dropped", "mRMR_rank"], na_position="last").to_csv(
        os.path.join(P["reports"], f"04_features_{attack}.csv"))
    name = f"{attack}_vs_Benign"
    np.savez_compressed(os.path.join(P["tasks"], f"{name}.npz"),
                        X_train=X_c[:, ki], y_train=y_c, label_train=lab_c.astype(str),
                        X_val=X_v[:, ki], y_val=y_v, label_val=lab_v.astype(str),
                        X_test=X_t[:, ki], y_test=y_t, label_test=lab_t.astype(str),
                        feature_names=np.array(kept))
    info = {"task": name, "positive": attack, "negative": "Benign", "y": "+1 attack / -1 benign",
            "features_kept": kept, "log1p_applied": [c for c in kept if audit.at[c, "log1p"]],
            "negative_IAT_clipped": bool(iat), "window_artefacts_excluded": not args.keep_window_features,
            "shortcut_features_flagged": flagged, "shortcuts_dropped": bool(args.drop_shortcuts),
            "mRMR_ranking": [kept[j] for j in rank], f"mRMR_top_{args.k}": mrmr_top_k,
            f"QMeL_greedy_top_{args.k}": selected,
            "QMeL_greedy_steps": [{**s, "feature": kept[s["feature_idx"]]} for s in steps],
            "angle_range_1_99_percentile": {c: [float(l), float(h)] for c, l, h in zip(kept, lo, hi)},
            "sizes": {"train_candidates": int(len(y_c)), "val": int(len(y_v)), "test": int(len(y_t))},
            "note": "X is cleaned and log-transformed but NOT scaled: fit scaling on your training subset only."}
    json.dump(info, open(os.path.join(P["tasks"], f"{name}.json"), "w"), indent=2)

    pd.set_option("display.width", 200)
    print("\nfeature audit (top by mRMR):")
    print(audit[audit.dropped == ""].sort_values("mRMR_rank")[["log1p", "stump_val_macroF1", "MI", "mRMR_rank",
                                                                "QMeL_greedy_step"]].round(4).head(15).to_string())
    print("\ndropped:\n" + audit[audit.dropped != ""]["dropped"].to_string())
    if flagged:
        print(f"\n[!] features that ALONE reach validation macro-F1 >= {args.shortcut_f1}: {flagged}")
        print("    -> any model will look near-perfect on this task; QMeL-vs-no-QMeL differences will be invisible.")
    print("\nQMeL-greedy selection on the RY encoding (D_hs = tr rho^2 + tr sigma^2 - 2 tr rho sigma):")
    for s in info["QMeL_greedy_steps"]:
        print(f"  + {s['feature']:22s} D_hs train {s['D_hs_train']:.4f}  val {s['D_hs_val']:.4f}  "
              f"(tr rho^2 {s['tr_rho2']:.3f}, tr sigma^2 {s['tr_sigma2']:.3f}, tr rho sigma {s['tr_rho_sigma']:.3f})")
    print(f"\nmRMR top-{args.k}:       {mrmr_top_k}\nQMeL-greedy top-{args.k}: {selected}")
    print(f"saved {os.path.join(P['tasks'], name)}.npz / .json")


# ----------------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="stage", required=True)
    for name in ("inventory", "dedup", "write", "task", "all"):
        s = sp.add_parser(name)
        s.add_argument("--data", default="../data/CIC-IOT-2023", help="folder with the 63 merged CSVs")
        s.add_argument("--out", default="prepared")
        if name in ("task", "all"):
            s.add_argument("--attack", default="Mirai", choices=FAMILIES[1:])
            s.add_argument("--k", type=int, default=4, help="features to select = qubits")
            s.add_argument("--n-candidates", type=int, default=20000, help="train candidates per class")
            s.add_argument("--n-val", type=int, default=500, help="validation rows per class")
            s.add_argument("--n-test", type=int, default=1000, help="fixed test rows per class")
            s.add_argument("--keep-window-features", action="store_true", help="keep Number / Tot sum")
            s.add_argument("--exclude", nargs="*", default=[], help="extra features to drop")
            s.add_argument("--shortcut-f1", type=float, default=0.99)
            s.add_argument("--drop-shortcuts", action="store_true",
                           help="drop every feature whose single-feature stump reaches --shortcut-f1")
            s.add_argument("--mrmr-top", type=int, default=12, help="mRMR candidates for the QMeL-greedy step")
            s.add_argument("--mi-rows", type=int, default=10000, help="rows per class for mutual information")
            s.add_argument("--hs-rows", type=int, default=500, help="rows per class for the D_hs greedy step")
            s.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    stages = {"inventory": [stage_inventory], "dedup": [stage_dedup], "write": [stage_write], "task": [stage_task],
              "all": [stage_inventory, stage_dedup, stage_write, stage_task]}[args.stage]
    for f in stages:
        f(args)
        print()


if __name__ == "__main__":
    main()