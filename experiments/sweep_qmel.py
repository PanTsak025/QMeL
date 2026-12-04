"""
Sweep QMeL vs no QMeL over attack families x feature rankings x QMeL costs x qubit counts x training sizes x seeds.

Every (family, features, cost, k, n_train, seed) is one job running all arms of run_qmel_task.run_seed.
Jobs run in parallel (--jobs) and every finished job is appended to <out>/rows.csv immediately, so an
interrupted sweep resumes where it stopped (just run the same command again).

Before sweeping k up to 8, build the tasks with 8 ranked features (the rankings are nested, k=4 = first 4):
    python preprocessing/prepare_cic_iot_2023.py task --attack Spoofing --k 8
    python preprocessing/prepare_cic_iot_2023.py task --attack Recon --k 8

Example: focused cost / fine-tuning study (use a NEW --out folder: older folders have no [D] arm)
    python experiments/sweep_qmel.py --families Spoofing --features mrmr --costs hs normalized \
        --k 6 8 --n-train 25 100 400 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 9 --out results/focus

Only re-analyse what is already in rows.csv (no training):
    python experiments/sweep_qmel.py --analyze-only --out results/focus

Outputs in --out:
    rows.csv                     one row per job x arm (all metrics)
    qmel.csv                     QMeL validation terms per job (start vs best, seconds)
    summary.csv                  mean / std per configuration and arm
    comparisons_per_config.csv   paired diffs, wins, Wilcoxon p over seeds, per configuration
    comparisons_pooled.csv       per comparison: seed-averaged diffs pooled over (k, n_train) configurations,
                                 Wilcoxon over configurations + Holm correction (the paper's "paired test")
    cost_comparisons.csv         same arm, normalized/lambda cost minus hs cost, per configuration (paired by seed)
    qmel_diagnostics.csv         per family x cost x k: change of the hs cost and of the class overlap tr(rho sigma)
    curves_<family>_<features>_<cost>.png   macro-F1 vs training size, one panel per qubit count
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one core per job; parallelism comes from --jobs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as onp  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_qmel_task as R  # noqa: E402

KEYS = ["family", "features", "cost", "k", "n_train"]
QMEL_ARMS = ["[2] VQC + QMeL", "[D] QMeL + fine-tune", "[3] QMeL alone (fidelity)"]


def job(task_dir, family, features, cost, k, n_train, seed, args):
    a = argparse.Namespace(**vars(args))
    a.qmel_cost = cost
    data = R.load_task(os.path.join(task_dir, f"{family}_vs_Benign"), features, k)
    rows, q = R.run_seed(data, a, seed, n_train, verbose=False)
    meta = {"family": family, "features": features, "cost": cost, "k": k, "n_train": n_train}
    return [meta | r for r in rows], meta | q | {"feature_names": " ".join(data["feats"])}


def append_csv(path, records):
    pd.DataFrame(records).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def read_rows(path):
    d = pd.read_csv(path)
    if "cost" not in d.columns:          # folders created before the cost option: all runs used hs
        d["cost"] = "hs"
    d["cost"] = d["cost"].fillna("hs")
    return d


def analyze(out):
    rows = read_rows(os.path.join(out, "rows.csv"))
    rows = rows.drop_duplicates(subset=KEYS + ["seed", "arm"], keep="last")
    summ = rows.groupby(KEYS + ["arm"], sort=False)[["macro_f1", "roc_auc", "recall_DR", "FPR"]] \
               .agg(["mean", "std", "count"]).round(4)
    summ.to_csv(os.path.join(out, "summary.csv"))

    per = R.paired_comparisons(rows, keys=KEYS)
    per.to_csv(os.path.join(out, "comparisons_per_config.csv"), index=False)

    # pooled: seed-averaged differences per configuration, Wilcoxon across configurations, Holm over comparisons
    pooled = []
    for (fam, feat, cost), sub in per.groupby(["family", "features", "cost"]):
        for m in R.METRICS:
            block = []
            for comp, s in sub.groupby("comparison", sort=False):
                d = s[f"{m}_diff"].dropna().to_numpy()
                if len(d) == 0:
                    continue
                block.append({"family": fam, "features": feat, "cost": cost, "metric": m, "comparison": comp,
                              "question": s["question"].iloc[0], "configs": len(d),
                              "median_diff": onp.median(d), "mean_diff": d.mean(),
                              "configs_better": f"{(d > 0).sum()}/{len(d)}", "p": R.wilcoxon_p(d)})
            for b, a in zip(block, R.holm([b["p"] for b in block])):
                b["p_holm"] = a
            pooled += block
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(out, "comparisons_pooled.csv"), index=False)

    # cost vs cost for the QMeL arms (same family/features/k/n/seed)
    cc = []
    costs = sorted(rows.cost.unique())
    if "hs" in costs and len(costs) > 1:
        for other in [c for c in costs if c != "hs"]:
            for (fam, feat, k, n), sub in rows.groupby(["family", "features", "k", "n_train"]):
                for arm in QMEL_ARMS:
                    row = {"family": fam, "features": feat, "k": k, "n_train": n, "arm": arm,
                           "comparison": f"{other} - hs"}
                    ok = False
                    for m in R.METRICS:
                        piv = sub[sub.arm == arm].pivot(index="seed", columns="cost", values=m)
                        if other not in piv or "hs" not in piv:
                            continue
                        d = (piv[other] - piv["hs"]).dropna().to_numpy()
                        if len(d) == 0:
                            continue
                        ok = True
                        row |= {f"{m}_diff": d.mean(), f"{m}_wins": f"{(d > 0).sum()}/{len(d)}",
                                f"{m}_p": R.wilcoxon_p(d)}
                    if ok:
                        cc.append(row)
    cc = pd.DataFrame(cc)
    if len(cc):
        cc.to_csv(os.path.join(out, "cost_comparisons.csv"), index=False)

    # QMeL diagnostics: did training reduce the class overlap, or only tighten the classes?
    diag = None
    qpath = os.path.join(out, "qmel.csv")
    if os.path.exists(qpath):
        q = read_rows(qpath).drop_duplicates(subset=KEYS + ["seed"], keep="last")
        if "start_hs_cost" not in q.columns:     # older runs: val_cost was the hs cost
            q["start_hs_cost"], q["best_hs_cost"] = q["start_val_cost"], q["best_val_cost"]
        q["hs_cost_gain"] = q.start_hs_cost - q.best_hs_cost
        q["overlap_change"] = q.best_tr_rho_sigma - q.start_tr_rho_sigma
        q["purity_change"] = (q.best_tr_rho2 + q.best_tr_sigma2 - q.start_tr_rho2 - q.start_tr_sigma2) / 2
        diag = q.groupby(["family", "features", "cost", "k"])[
            ["start_hs_cost", "best_hs_cost", "hs_cost_gain", "overlap_change", "purity_change", "seconds"]
        ].mean().round(4)
        diag.to_csv(os.path.join(out, "qmel_diagnostics.csv"))

    plot_curves(rows, out)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 50)
    print("\n=== pooled paired comparisons (configs = (k, n_train) settings; Holm within family x features x cost x metric) ===")
    print(pooled[["family", "features", "cost", "metric", "comparison", "configs", "median_diff", "configs_better",
                  "p", "p_holm"]].round(4).to_string(index=False))
    if len(cc):
        print("\n=== cost comparison for the QMeL arms (other cost - hs; paired by seed) ===")
        show = ["family", "features", "k", "n_train", "arm", "comparison"] + \
               [f"{m}_{s}" for m in R.METRICS for s in ("diff", "wins", "p") if f"{m}_{s}" in cc.columns]
        print(cc[show].round(4).to_string(index=False))
    if diag is not None:
        print("\n=== QMeL diagnostics (overlap_change > 0 = classes got CLOSER while the cost fell) ===")
        print(diag.to_string())
    print(f"\nper-configuration tables: {out}/comparisons_per_config.csv, {out}/summary.csv")


def plot_curves(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    show = ["[1] VQC, no QMeL", "[2] VQC + QMeL", "[D] QMeL + fine-tune", "[E] VQC, end-to-end",
            "[3] QMeL alone (fidelity)", "[R] fidelity clf, no QMeL", "[C] RF (same features)"]
    style = {a: s for a, s in zip(show, ["o--", "o-", "D-", "s:", "^-", "^--", "k-"])}
    for (fam, feat, cost), sub in rows.groupby(["family", "features", "cost"]):
        ks = sorted(sub.k.unique())
        fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 3.6), squeeze=False, sharey=True)
        for ax, k in zip(axes[0], ks):
            s = sub[sub.k == k].groupby(["arm", "n_train"]).macro_f1.agg(["mean", "sem"]).reset_index()
            for arm in show:
                a = s[s.arm == arm].sort_values("n_train")
                if len(a):
                    ax.errorbar(a.n_train, a["mean"], yerr=a["sem"], fmt=style[arm], ms=3, capsize=2,
                                label=arm, lw=1.2, alpha=.9)
            ax.set_xscale("log"); ax.set_title(f"{fam}, {feat}, {k} qubits, cost={cost}", fontsize=9)
            ax.set_xlabel("training rows per class"); ax.grid(alpha=.3)
        axes[0][0].set_ylabel("test macro-F1 (mean ± s.e.)")
        axes[0][-1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"curves_{fam}_{feat}_{cost}.png"), dpi=130)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-dir", default="prepared/tasks")
    p.add_argument("--families", nargs="+", default=["Spoofing"])
    p.add_argument("--features", nargs="+", default=["mrmr"], choices=["mrmr", "qmel"])
    p.add_argument("--costs", nargs="+", default=["hs"], choices=["hs", "normalized", "lambda"],
                   help="QMeL costs to compare (each is its own set of jobs)")
    p.add_argument("--k", type=int, nargs="+", default=[4], help="qubit counts = numbers of features")
    p.add_argument("--n-train", type=int, nargs="+", default=[10, 25, 50, 100, 200, 400, 800])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default="results/sweep")
    p.add_argument("--analyze-only", action="store_true")
    R.add_model_args(p)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.analyze_only:
        return analyze(args.out)

    rows_path, q_path = os.path.join(args.out, "rows.csv"), os.path.join(args.out, "qmel.csv")
    done = set()
    if os.path.exists(rows_path):
        d = read_rows(rows_path)
        done = set(map(tuple, d[KEYS + ["seed"]].drop_duplicates().astype(str).to_numpy()))
        if "arm" in d.columns and not (d.arm == "[D] QMeL + fine-tune").any():
            print(f"[warn] {rows_path} has no [D] arm (created by an older version): finished jobs there will be "
                  f"skipped and stay without [D]. Use a new --out folder for the [D] / cost study.")

    for fam in args.families:            # fail fast if a task lacks enough ranked features
        for feat in args.features:
            R.load_task(os.path.join(args.task_dir, f"{fam}_vs_Benign"), feat, max(args.k))

    todo = [(fam, feat, cost, k, n, s) for fam in args.families for feat in args.features for cost in args.costs
            for k in args.k for n in args.n_train for s in args.seeds
            if tuple(map(str, (fam, feat, cost, k, n, s))) not in done]
    print(f"{len(todo)} jobs to run ({len(done)} already in {args.out}) on {args.jobs} processes")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(job, args.task_dir, *j, args): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                rows, q = f.result()
            except Exception as e:  # keep the sweep alive, report the failure
                print(f"  [fail] {j}: {e!r}")
                continue
            append_csv(rows_path, rows)
            append_csv(q_path, [q])
            f1 = {r["arm"].split("]")[0] + "]": r["macro_f1"] for r in rows}
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] {j[0]} {j[1]} {j[2]} k={j[3]} n={j[4]} seed={j[5]}: "
                  f"[1] {f1['[1]']:.3f} [2] {f1['[2]']:.3f} [D] {f1['[D]']:.3f} [E] {f1['[E]']:.3f} "
                  f"[3] {f1['[3]']:.3f}  overlap {q['start_tr_rho_sigma']:.2f}->{q['best_tr_rho_sigma']:.2f}  "
                  f"({q['seconds']:.0f}s; elapsed {el / 60:.0f} min, ETA {el / i * (len(todo) - i) / 60:.0f} min)")
    analyze(args.out)


if __name__ == "__main__":
    main()