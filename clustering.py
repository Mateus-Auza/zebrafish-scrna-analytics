

# ------------------------------------------------------------
# Packages and paths
# ------------------------------------------------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_PATH = OUTPUT_DIR / "zebrafish_embeddings.h5ad"
CLUSTERED_PATH = OUTPUT_DIR / "zebrafish_clustered.h5ad"

CLUSTER_SEED = 42
N_CLUSTER_PCS = 20
N_CLUSTER_SUBSET = 4000
KMEANS_K = 10
HIERARCHICAL_K = 10
HIERARCHICAL_LINKAGE = "average"
HIERARCHICAL_METRIC = "euclidean"
DBSCAN_MIN_SAMPLES = 15
DBSCAN_EPS_QUANTILE = 0.90

# ------------------------------------------------------------
# Load dimensionality-reduction results
# ------------------------------------------------------------
# PCA and t-SNE are precomputed by dimensionality_reduction.py.
if not EMBEDDINGS_PATH.is_file():
    raise FileNotFoundError(
        f"Missing {EMBEDDINGS_PATH}. Run dimensionality_reduction.py first."
    )

adata_pp = sc.read_h5ad(EMBEDDINGS_PATH)
for key in ("X_pca", "X_tsne"):
    if key not in adata_pp.obsm:
        raise ValueError(f"Missing embedding {key}; rerun dimensionality_reduction.py")
for key in ("TimeID", "ClusterName"):
    if key not in adata_pp.obs:
        raise ValueError(f"Missing required cell annotation: {key}")
if adata_pp.obsm["X_pca"].shape[1] < N_CLUSTER_PCS:
    raise ValueError(f"At least {N_CLUSTER_PCS} principal components are required")
if adata_pp.obsm["X_tsne"].shape != (adata_pp.n_obs, 2):
    raise ValueError("Expected a two-dimensional t-SNE embedding for every cell")

X_pca = np.asarray(adata_pp.obsm["X_pca"][:, :N_CLUSTER_PCS], dtype=np.float32)
X_tsne_all = np.asarray(adata_pp.obsm["X_tsne"], dtype=np.float32)
if not np.isfinite(X_pca).all() or not np.isfinite(X_tsne_all).all():
    raise ValueError("PCA/t-SNE coordinates contain non-finite values")
print("\n=== CLUSTERING INPUT ===")
print(f"Cells: {adata_pp.n_obs:,}; PCs: {N_CLUSTER_PCS}")

# ============================================================
# 4. Clustering
# ============================================================

# ------------------------------------------------------------
# 4.1 Representative stage-stratified subset
# ------------------------------------------------------------
def stratified_sample_indices(stage_values, n_sample, seed=42):
    """Sample without replacement, approximately proportionally by stage."""
    stages = pd.Series(stage_values).astype("string").fillna("Missing")
    n = len(stages)
    if not 1 <= n_sample <= n:
        raise ValueError("n_sample must be between 1 and the number of cells")
    if n_sample == n:
        return np.arange(n)
    groups = stages.groupby(stages, sort=True).indices
    if n_sample < len(groups):
        raise ValueError("Subset too small to include all stages")
    rng = np.random.default_rng(seed)
    sizes = {stage: len(idx) for stage, idx in groups.items()}
    raw = {stage: n_sample * size / n for stage, size in sizes.items()}
    alloc = {
        stage: min(sizes[stage], max(1, int(np.floor(raw[stage]))))
        for stage in groups
    }
    while sum(alloc.values()) > n_sample:
        eligible = [stage for stage in alloc if alloc[stage] > 1]
        stage = max(eligible, key=lambda s: (alloc[s] - raw[s], s))
        alloc[stage] -= 1
    while sum(alloc.values()) < n_sample:
        eligible = [stage for stage in alloc if alloc[stage] < sizes[stage]]
        stage = max(eligible, key=lambda s: (raw[s] - alloc[s], s))
        alloc[stage] += 1
    sampled = np.concatenate([
        rng.choice(idx, size=alloc[stage], replace=False)
        for stage, idx in groups.items()
    ])
    return np.sort(sampled)


subset_idx = stratified_sample_indices(
    adata_pp.obs["TimeID"], min(N_CLUSTER_SUBSET, adata_pp.n_obs), CLUSTER_SEED
)
X_subset = X_pca[subset_idx]
if len(subset_idx) <= max(KMEANS_K, HIERARCHICAL_K, DBSCAN_MIN_SAMPLES):
    raise ValueError("Insufficient cells for the requested clustering parameters")
adata_pp.obs["clustering_subset"] = False
adata_pp.obs.iloc[subset_idx, adata_pp.obs.columns.get_loc("clustering_subset")] = True
print(f"Clustering subset: {len(subset_idx):,} / {adata_pp.n_obs:,} cells")

# ------------------------------------------------------------
# 4.2 K-Means — Full dataset and common comparison subset
# ------------------------------------------------------------
# Full-data labels are the K-Means coloring on the Embeddings page.
kmeans_full = KMeans(n_clusters=KMEANS_K, n_init=10, random_state=CLUSTER_SEED)
kmeans_full_labels = kmeans_full.fit_predict(X_pca)
adata_pp.obs["kmeans_cluster"] = pd.Categorical(kmeans_full_labels.astype(str))

# Fit a distinct model on the comparison subset for fairer offline comparison.
kmeans_subset = KMeans(n_clusters=KMEANS_K, n_init=10, random_state=CLUSTER_SEED)
kmeans_subset_labels = kmeans_subset.fit_predict(X_subset)

# ------------------------------------------------------------
# 4.3 Hierarchical clustering — Common subset
# ------------------------------------------------------------
hierarchical = AgglomerativeClustering(
    n_clusters=HIERARCHICAL_K,
    linkage=HIERARCHICAL_LINKAGE,
    metric=HIERARCHICAL_METRIC,
)
hierarchical_labels = hierarchical.fit_predict(X_subset)

# ------------------------------------------------------------
# 4.4 DBSCAN — Common subset
# ------------------------------------------------------------
# The eps estimate is an exploratory heuristic, not an optimal value.
knn = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES)
knn.fit(X_subset)
neighbor_distances, _ = knn.kneighbors(X_subset)
k_distances = neighbor_distances[:, -1]
dbscan_eps = float(np.quantile(k_distances, DBSCAN_EPS_QUANTILE))
if not np.isfinite(dbscan_eps) or dbscan_eps <= 0:
    raise ValueError("Invalid DBSCAN eps; inspect PCA distances")
print(f"DBSCAN exploratory eps: {dbscan_eps:.4f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(np.sort(k_distances), linewidth=1.4)
ax.axhline(dbscan_eps, color="tab:red", linestyle="--",
           label=f"90th percentile eps = {dbscan_eps:.3f}")
ax.set(title="DBSCAN k-distance diagnostic", xlabel="Cells sorted by k-distance",
       ylabel=f"Distance to {DBSCAN_MIN_SAMPLES}th nearest neighbor")
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "dbscan_k_distance.png", dpi=180)
plt.close(fig)

dbscan = DBSCAN(eps=dbscan_eps, min_samples=DBSCAN_MIN_SAMPLES)
dbscan_labels = dbscan.fit_predict(X_subset)

# Store subset-only assignments. Missing != DBSCAN noise (-1).
for name, labels in (
    ("kmeans_subset_cluster", kmeans_subset_labels),
    ("hierarchical_cluster", hierarchical_labels),
    ("dbscan_cluster", dbscan_labels),
):
    full_labels = pd.Series(pd.NA, index=adata_pp.obs_names, dtype="string")
    full_labels.iloc[subset_idx] = labels.astype(str)
    adata_pp.obs[name] = pd.Categorical(full_labels)

# ------------------------------------------------------------
# 4.5 External ARI, cluster sizes, and noise proportion
# ------------------------------------------------------------
# Compare models fitted on the SAME cells, using the SAME set of
# reference-annotated observations for ARI. Treat DBSCAN noise as
# an additional predicted label; report noise proportion separately.
reference_labels = adata_pp.obs["ClusterName"].iloc[subset_idx]
valid_reference = reference_labels.notna().to_numpy()
reference_array = reference_labels.to_numpy()
cluster_results = {
    "K-Means": kmeans_subset_labels,
    "Hierarchical": hierarchical_labels,
    "DBSCAN": dbscan_labels,
}

summary_rows = []
size_rows = []
for method, labels in cluster_results.items():
    labels = np.asarray(labels)
    assigned = labels != -1 if method == "DBSCAN" else np.ones(len(labels), dtype=bool)
    valid = valid_reference
    ari = (
        float(adjusted_rand_score(reference_array[valid], labels[valid]))
        if valid.sum() >= 2 else np.nan
    )
    noise_proportion = float(np.mean(~assigned))
    counts = pd.Series(labels).value_counts().sort_index()
    for label, count in counts.items():
        size_rows.append({
            "method": method,
            "cluster": str(label),
            "n_cells": int(count),
            "proportion": float(count / len(labels)),
            "is_noise": bool(method == "DBSCAN" and label == -1),
        })
    summary_rows.append({
        "method": method,
        "n_clusters": int(len(np.unique(labels[assigned]))),
        "ARI": ari,
        "noise_proportion": noise_proportion,
        "n_evaluated": int(valid.sum()),
        "n_assigned": int(assigned.sum()),
    })

clustering_summary = pd.DataFrame(summary_rows)
cluster_sizes = pd.DataFrame(size_rows)
print("\n=== CLUSTERING COMPARISON (COMMON SUBSET) ===")
print(clustering_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
clustering_summary.to_csv(OUTPUT_DIR / "clustering_summary.csv", index=False)
cluster_sizes.to_csv(OUTPUT_DIR / "clustering_cluster_sizes.csv", index=False)

# ------------------------------------------------------------
# 4.6 Visualize comparison on the same precomputed t-SNE
# ------------------------------------------------------------
# The t-SNE coordinates are NOT used to fit clustering algorithms.
X_tsne = X_tsne_all[subset_idx]
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
for ax, (method, labels) in zip(axes, cluster_results.items()):
    labels = np.asarray(labels)
    if method == "DBSCAN":
        noise = labels == -1
        ax.scatter(X_tsne[noise, 0], X_tsne[noise, 1],
                   c="lightgray", s=3, alpha=0.4, rasterized=True)
        if (~noise).any():
            ax.scatter(X_tsne[~noise, 0], X_tsne[~noise, 1],
                       c=labels[~noise], cmap="tab20", vmin=0,
                       s=3, alpha=0.8, rasterized=True)
    else:
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels,
                   cmap="tab20", vmin=0, s=3, alpha=0.8, rasterized=True)
    n_clusters = len(np.unique(labels[labels >= 0]))
    ax.set_title(f"{method} ({n_clusters} clusters)")
    ax.set_xlabel("t-SNE 1")
axes[0].set_ylabel("t-SNE 2")
fig.suptitle("Clustering comparison on the same sampled cells")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "clustering_tsne_comparison.png", dpi=180)
plt.close(fig)

# ------------------------------------------------------------
# 4.7 Save labels and embeddings for the dashboard
# ------------------------------------------------------------
adata_pp.uns["clustering_parameters"] = {
    "seed": CLUSTER_SEED,
    "n_pcs": N_CLUSTER_PCS,
    "subset_size": len(subset_idx),
    "kmeans_k": KMEANS_K,
    "hierarchical_k": HIERARCHICAL_K,
    "hierarchical_linkage": HIERARCHICAL_LINKAGE,
    "hierarchical_metric": HIERARCHICAL_METRIC,
    "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
    "dbscan_eps": dbscan_eps,
    "dbscan_eps_quantile": DBSCAN_EPS_QUANTILE,
}
adata_pp.write_h5ad(CLUSTERED_PATH)
print("\nSaved clustering results to:", CLUSTERED_PATH)
print("Saved diagnostics to:", OUTPUT_DIR / "clustering_summary.csv")
print("Saved cluster sizes to:", OUTPUT_DIR / "clustering_cluster_sizes.csv")
print("Saved t-SNE comparison to:", OUTPUT_DIR / "clustering_tsne_comparison.png")
print("Saved DBSCAN k-distance plot to:", OUTPUT_DIR / "dbscan_k_distance.png")














