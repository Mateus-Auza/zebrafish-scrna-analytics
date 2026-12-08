from pathlib import Path
import time

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, cut_tree


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "zebrafish_clustered.h5ad"
OUTPUT_DIR = BASE_DIR / "benchmarks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIZES = [500, 1000, 2000, 4000]
REPEATS = 20
N_PCS = 20
WARMUP_RUNS = 1

METHODS = ["K-Means", "Hierarchical", "DBSCAN"]

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------
# 2. Stage-stratified sampling
# ------------------------------------------------------------

def stratified_positions(positions, stages, n, seed=SEED):
    """Sample approximately proportionally by developmental stage."""

    if n >= len(positions):
        return np.asarray(positions, dtype=int)

    rng = np.random.default_rng(seed)

    groups, counts = np.unique(stages, return_counts=True)

    quotas = n * counts / counts.sum()
    take = np.floor(quotas).astype(int)

    remainder = n - take.sum()

    order = np.argsort(-(quotas - take), kind="stable")
    take[order[:remainder]] += 1

    chosen = []

    for group, amount in zip(groups, take):
        if amount:
            chosen.extend(
                rng.choice(
                    positions[stages == group],
                    amount,
                    replace=False
                )
            )

    return np.asarray(sorted(chosen), dtype=int)


# ------------------------------------------------------------
# 3. Clustering algorithms
# ------------------------------------------------------------

def fit_clustering(method, X):
    """Fit a clustering algorithm and return cluster assignments."""

    if method == "K-Means":

        return KMeans(
            n_clusters=10,
            n_init=10,
            random_state=SEED
        ).fit_predict(X)

    elif method == "Hierarchical":

        Z = linkage(
            X,
            method="average",
            metric="euclidean",
            optimal_ordering=False
        )

        return cut_tree(Z, n_clusters=[10]).ravel()

    elif method == "DBSCAN":

        return DBSCAN(
            eps=2.0,
            min_samples=15,
            metric="euclidean",
            n_jobs=-1
        ).fit_predict(X)

    raise ValueError(f"Unknown method: {method}")


# ------------------------------------------------------------
# 4. Load dataset
# ------------------------------------------------------------

print("Loading dataset...")

adata = ad.read_h5ad(DATA_PATH, backed="r")

try:

    pca = np.asarray(
        adata.obsm["X_pca"][:, :N_PCS],
        dtype=np.float32
    )

    stages = adata.obs["TimeID"].astype(str).to_numpy()

finally:

    adata.file.close()

positions = np.arange(len(stages))

print(f"Cells: {len(stages):,}")
print(f"PCA dimensions: {pca.shape[1]}")


# ------------------------------------------------------------
# 5. Benchmark
# ------------------------------------------------------------

results = []

for n in SIZES:

    if n > len(positions):
        continue

    # Identical subset for all methods and repetitions
    sampled = stratified_positions(
        positions,
        stages,
        n,
        seed=SEED
    )

    X = np.ascontiguousarray(pca[sampled])

    print(f"\nBenchmarking {n:,} cells")

    # --------------------------------------------------------
    # 5.1. Warm-up executions (not recorded)
    # --------------------------------------------------------

    print("Warming up clustering algorithms...")

    for method in METHODS:

        for _ in range(WARMUP_RUNS):

            fit_clustering(method, X)

    # --------------------------------------------------------
    # 5.2. Timed executions
    # --------------------------------------------------------

    for repetition in range(1, REPEATS + 1):

        # Randomise algorithm order within each repetition
        method_order = rng.permutation(METHODS)

        for method in method_order:

            start = time.perf_counter()

            fit_clustering(method, X)

            elapsed = time.perf_counter() - start

            results.append({
                "Method": method,
                "Cells": n,
                "PCs": N_PCS,
                "Repeat": repetition,
                "Fit time (s)": elapsed
            })

            print(
                f"{method:15s} | "
                f"Repeat {repetition:02d}/{REPEATS} | "
                f"{elapsed:.4f} s"
            )


# ------------------------------------------------------------
# 6. Save raw results
# ------------------------------------------------------------

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_DIR / "clustering_timings.csv",
    index=False
)


# ------------------------------------------------------------
# 7. Summary statistics
# ------------------------------------------------------------

summary = (
    df.groupby(["Method", "Cells"])["Fit time (s)"]
    .agg(
        Mean="mean",
        SD="std",
        Median="median",
        Q1=lambda x: x.quantile(0.25),
        Q3=lambda x: x.quantile(0.75),
        Min="min",
        Max="max"
    )
    .reset_index()
)

# Interquartile range
summary["IQR"] = summary["Q3"] - summary["Q1"]

summary.to_csv(
    OUTPUT_DIR / "clustering_summary.csv",
    index=False
)

print("\nBenchmark summary:")
print(summary.round(4).to_string(index=False))


# ------------------------------------------------------------
# 8. Scalability figure
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

for method in METHODS:

    sub = (
        summary[summary["Method"] == method]
        .sort_values("Cells")
    )

    # Asymmetric error bars around the median
    lower_error = sub["Median"] - sub["Q1"]
    upper_error = sub["Q3"] - sub["Median"]

    ax.errorbar(
        sub["Cells"],
        sub["Median"],
        yerr=np.vstack([
            lower_error.to_numpy(),
            upper_error.to_numpy()
        ]),
        marker="o",
        linewidth=2,
        capsize=4,
        label=method
    )

ax.set_xlabel("Number of cells")
ax.set_ylabel("Median clustering fit time (seconds)")
ax.set_title("Clustering execution time vs subset size")

ax.set_xticks(SIZES)
ax.set_ylim(bottom=0)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "clustering_scalability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nBenchmark completed.")
print(f"Results saved to: {OUTPUT_DIR}")