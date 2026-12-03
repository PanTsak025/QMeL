"""
CIC-IoT-2023 loading for a binary Mirai-vs-X experiment.

Dataset: Neto et al., "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale
Attacks in IoT Environment", Sensors 23(13):5941, 2023.  https://www.unb.ca/cic/datasets/iotdataset-2023.html
Download the CSV folder (files like part-00000-363d1ba3-...csv). Each row is a window of packets
with 46 numeric features + a "label" column. Mirai labels in the 34-class version:
    Mirai-greeth_flood, Mirai-greip_flood, Mirai-udpplain
Benign label: BenignTraffic

Methodological rules enforced here (these are where most IDS papers leak):
  * scaler / PCA / feature selection are fit on TRAIN ONLY
  * exact duplicate rows are removed before splitting (CIC flood windows are highly repetitive)
  * classes are balanced by sub-sampling, and sizes are small on purpose (simulation cost
    and the bias-variance lesson of Kim & Bekiranov: #params << #train samples)
"""
from __future__ import annotations

import glob
import os

import numpy as onp
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABEL_COL = "label"

# Domain-informed shortlist for Mirai floods (GRE-ETH / GRE-IP / UDP-plain floods):
# rates, sizes, protocol mix and flag counts. Column names follow the official CSVs
# (note the dataset's own spelling "Magnitue"). Check them against your CSV header.
MIRAI_DOMAIN_FEATURES = [
    "flow_duration", "Header_Length", "Protocol Type", "Rate", "Tot size", "AVG", "Std",
    "Magnitue", "Variance", "syn_count", "ack_count", "rst_count", "UDP", "TCP", "ICMP", "Number",
]

# Features commonly flagged as capture artefacts / shortcut features in CICIoT2023.
# "IAT" in particular separates classes almost perfectly because of how captures were
# timestamped, not because of attack behaviour. Drop it unless you deliberately study it.
SUSPECT_FEATURES = ["IAT", "Number", "Weight"]


def load_cic_iot_2023(csv_dir: str, positive_prefix: str = "Mirai", negative_labels=("BenignTraffic",),
                      max_files: int | None = None, rows_per_class_per_file: int = 5000,
                      seed: int = 0) -> pd.DataFrame:
    """Stream the CSV parts and keep at most `rows_per_class_per_file` rows per class per file."""
    files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in {csv_dir}")
    if max_files:
        files = files[:max_files]
    rng = onp.random.default_rng(seed)
    parts = []
    for f in files:
        df = pd.read_csv(f)
        pos = df[df[LABEL_COL].astype(str).str.startswith(positive_prefix)]
        neg = df[df[LABEL_COL].isin(negative_labels)]
        for sub in (pos, neg):
            if len(sub) > rows_per_class_per_file:
                sub = sub.sample(rows_per_class_per_file, random_state=int(rng.integers(1e9)))
            parts.append(sub)
        print(f"  {os.path.basename(f)}: +{len(pos)} pos / {len(neg)} neg")
    df = pd.concat(parts, ignore_index=True)
    df["y"] = onp.where(df[LABEL_COL].astype(str).str.startswith(positive_prefix), 1, -1)
    return df


def synthetic_mirai_like(n: int = 4000, d: int = 16, seed: int = 0) -> pd.DataFrame:
    """Smoke-test data with a non-linear class boundary (NOT a substitute for the real dataset)."""
    rng = onp.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    r = onp.sqrt((X[:, :3] ** 2).sum(1))
    y = onp.where(onp.sin(2 * r) + 0.3 * X[:, 3] * X[:, 4] + 0.3 * rng.normal(size=n) > 0, 1, -1)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(d)])
    df[LABEL_COL] = onp.where(y == 1, "Mirai-synthetic", "BenignTraffic")
    df["y"] = y
    return df


def prepare_splits(df: pd.DataFrame, n_train_per_class: int = 500, n_val_per_class: int = 250,
                   n_test_per_class: int = 1000, features: list | None = None, drop: list | None = None,
                   select_k: int | None = 8, pca_k: int | None = None, seed: int = 0):
    """Return dict with X_train, y_train, X_val, y_val, X_test, y_test, feature_names."""
    df = df.drop_duplicates(subset=[c for c in df.columns if c not in ("y",)])
    feat_cols = features or [c for c in df.columns if c not in (LABEL_COL, "y")]
    feat_cols = [c for c in feat_cols if c in df.columns and c not in (drop or [])]
    df = df.replace([onp.inf, -onp.inf], onp.nan).dropna(subset=feat_cols)

    # balanced sample per class, then stratified split
    need = n_train_per_class + n_val_per_class + n_test_per_class
    parts = []
    for lab in (1, -1):
        sub = df[df.y == lab]
        if len(sub) < need:
            print(f"[warn] class {lab}: only {len(sub)} unique rows (< {need}); using all")
        parts.append(sub.sample(min(len(sub), need), random_state=seed))
    df = pd.concat(parts)
    X, y = df[feat_cols].to_numpy(float, copy=True), df["y"].to_numpy(int)
    # log1p on heavy-tailed non-negative counters (rates, sizes) helps a lot before angle encoding
    nonneg = (X >= 0).all(0)
    X[:, nonneg] = onp.log1p(X[:, nonneg])

    n_tr, n_va = 2 * n_train_per_class, 2 * n_val_per_class
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=n_tr, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, train_size=n_va, stratify=y_rest, random_state=seed)

    names = list(feat_cols)
    # drop constant columns (fit on train)
    keep = X_tr.std(0) > 1e-12
    X_tr, X_va, X_te, names = X_tr[:, keep], X_va[:, keep], X_te[:, keep], [n for n, k in zip(names, keep) if k]

    sc = StandardScaler().fit(X_tr)
    X_tr, X_va, X_te = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)

    if select_k and select_k < X_tr.shape[1]:
        mi = mutual_info_classif(X_tr, y_tr, random_state=seed)
        top = onp.argsort(mi)[::-1][:select_k]
        X_tr, X_va, X_te = X_tr[:, top], X_va[:, top], X_te[:, top]
        names = [names[i] for i in top]
        print("[features] MI-selected (train only):", names)
    if pca_k:
        pca = PCA(pca_k, random_state=seed).fit(X_tr)
        X_tr, X_va, X_te = pca.transform(X_tr), pca.transform(X_va), pca.transform(X_te)
        s = X_tr.std(0)
        X_tr, X_va, X_te = X_tr / s, X_va / s, X_te / s
        names = [f"PC{i+1}" for i in range(pca_k)]
    return dict(X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, X_test=X_te, y_test=y_te,
                feature_names=names)
