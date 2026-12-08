# ------------------------------------------------------------
# Packages
# ------------------------------------------------------------
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


# ------------------------------------------------------------
# Data importation
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "WagnerScience2018.h5ad"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_URL = (
    "https://github.com/Mateus-Auza/zebrafish-scrna-analytics/"
    "releases/download/data-v1.0/WagnerScience2018.h5ad"
)

# Create directories if they do not exist
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Download the dataset if it is missing
from pathlib import Path
from urllib.request import urlretrieve

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "WagnerScience2018.h5ad"

DATA_URL = (
    "https://github.com/Mateus-Auza/"
    "zebrafish-scrna-analytics/releases/download/"
    "data-v1.0/WagnerScience2018.h5ad"
)

DATA_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    print("Downloading dataset...")
    urlretrieve(DATA_URL, DATA_PATH)
    print("Download completed.")
else:
    print("Using existing local dataset.")

# Load the dataset
adata = sc.read_h5ad(DATA_PATH)
print(adata)

adata = sc.read_h5ad(DATA_PATH)
print(adata)

stage_order = ["4hpf", "6hpf", "8hpf", "10hpf", "14hpf", "18hpf", "24hpf"]

unexpected_stages = set(adata.obs["TimeID"].dropna().unique()) - set(stage_order)

if unexpected_stages:
    raise ValueError(
        f"Unexpected developmental stages: {unexpected_stages}"
    )

# ============================================================
# 0. Data inspection and basic quality control
# ============================================================

# ------------------------------------------------------------
# 0.1 Inspection of the data
# ------------------------------------------------------------
# Inspect only the information necessary to understand the expression matrix,
# cell metadata, and gene metadata. .raw and .layers are alternative expression
# representations; their absence does NOT eliminate QC needs for adata.X.
print("\n=== DATASET OVERVIEW ===")
print("Number of cells:", adata.n_obs)
print("Number of genes:", adata.n_vars)
print("X type:", type(adata.X))
print("Sparse matrix:", sparse.issparse(adata.X))
print("Raw available:", adata.raw is not None)
print("Layers:", list(adata.layers.keys()))
print("Metadata columns:", adata.obs.columns.tolist())
print("Unique gene identifiers:", adata.var_names.is_unique)

required_columns = ["TimeID", "TissueName", "ClusterName", "batch"]
missing_columns = [c for c in required_columns if c not in adata.obs.columns]
if missing_columns:
    raise ValueError(f"Missing required cell metadata columns: {missing_columns}")

# Is the dataset complete? Check missing metadata explicitly.
print("\n=== MISSING CELL METADATA ===")
print(adata.obs.isna().sum().sort_values(ascending=False).to_string())

# Inspect matrix sparsity: important for memory use and scalability.
X = adata.X
n_total = adata.n_obs * adata.n_vars  # Total possible entries (approximately 2 billion)
if sparse.issparse(X):
    n_nonzero = X.count_nonzero()  # Actual nonzero entries, not all possible entries
else:
    n_nonzero = np.count_nonzero(X)
print("\nFraction of zero expression entries:", 1 - n_nonzero / n_total)

# Check the relationship between developmental stage and batch.
# If batch and stage are confounded, observed stage differences cannot be
# cleanly separated from technical batch differences.
print("\n=== DEVELOPMENTAL STAGE x BATCH ===")
print(pd.crosstab(adata.obs["TimeID"], adata.obs["batch"]).reindex(stage_order))

# ============================================================
# 1. Exploratory Data Analysis (EDA)
# ============================================================

# ------------------------------------------------------------
# 1.1 Dataset composition
# ------------------------------------------------------------
# Cell numbers differ substantially across developmental stages. Raw counts
# reflect the sampled dataset, not necessarily the proportions in the embryo.
stage_counts = (
    adata.obs["TimeID"]
    .value_counts()
    .reindex(stage_order, fill_value=0)
)
stage_summary = pd.DataFrame({
    "n_cells": stage_counts,
    "percentage": 100 * stage_counts / adata.n_obs,
})
print("\n=== CELLS BY DEVELOPMENTAL STAGE ===")
print(stage_summary)

fig, ax = plt.subplots(figsize=(8, 4.5))
stage_counts.plot(kind="bar", ax=ax)
ax.set_title("Number of cells by developmental stage")
ax.set_xlabel("Developmental stage")
ax.set_ylabel("Number of cells")
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
plt.show()

# ------------------------------------------------------------
# 1.2 Tissue composition across development
# ------------------------------------------------------------
# Proportions within each stage make comparisons easier when sample sizes vary.
# Missing tissue annotations are explicitly labelled "Unannotated".
tissue_labels = adata.obs["TissueName"].astype(object).fillna("Unannotated")
tissue_counts = pd.crosstab(adata.obs["TimeID"], tissue_labels).reindex(
    stage_order, fill_value=0
)
tissue_proportions = tissue_counts.div(
    tissue_counts.sum(axis=1).replace(0, np.nan), axis=0
).fillna(0)

print("\n=== TISSUE COMPOSITION BY STAGE ===")
print(tissue_proportions)

# ------------------------------------------------------------
# 1.2.1 Heatmap of major tissue proportions
# ------------------------------------------------------------
# Display the 15 most frequent annotated tissues
# across developmental stages.

top_tissues = tissue_counts.sum(axis=0).nlargest(15).index
heatmap_data = tissue_proportions[top_tissues]

fig, ax = plt.subplots(figsize=(12, 5))

im = ax.imshow(heatmap_data.T, aspect="auto", cmap="viridis")

ax.set_xticks(np.arange(len(stage_order)))
ax.set_xticklabels(stage_order)

ax.set_yticks(np.arange(len(top_tissues)))
ax.set_yticklabels(top_tissues)

ax.set_xlabel("Developmental stage")
ax.set_ylabel("Annotated tissue")
ax.set_title("Major tissue proportions across developmental stages")

fig.colorbar(im, ax=ax, label="Proportion of sampled cells")
fig.tight_layout()
plt.show()

# ------------------------------------------------------------
# 1.3 Existing cluster annotations
# ------------------------------------------------------------
# These are previously assigned biological annotations, NOT the clusters that
# we will compute later with K-means, hierarchical clustering, and DBSCAN.
# Keep a basic overview; compare them with computed clusters later.
cluster_labels = adata.obs["ClusterName"].astype(object).fillna("Unannotated")
cluster_counts = cluster_labels.value_counts()
cluster_summary = pd.DataFrame({
    "n_cells": cluster_counts,
    "percentage": 100 * cluster_counts / adata.n_obs,
})

print("\n=== EXISTING CLUSTER ANNOTATIONS ===")
print("Number of annotated clusters:", adata.obs["ClusterName"].nunique())
print("Cells without cluster annotation:", adata.obs["ClusterName"].isna().sum())
print("Largest annotated clusters:")
print(cluster_summary.head(15))

# Cluster composition across stages is more useful as an interactive view
# or later biological interpretation than as a large printed table here.

# ============================================================
# 2. Preprocessing
# ============================================================
# Needed for the PCA and UMAP steps and for clustering.
# The preprocessing steps include normalization, log transformation,
# and selection of highly variable genes.

# Preserve original data, including original count-based QC metrics.
adata_pp = adata.copy()

# 2.1 Normalize total counts per cell.
sc.pp.normalize_total(adata_pp, target_sum=1e4)

# 2.2 Log transformation.
sc.pp.log1p(adata_pp)

# 2.3 Select highly variable genes (HVGs).
sc.pp.highly_variable_genes(
    adata_pp,
    n_top_genes=2000,
    flavor="seurat",
)
print("\nHighly variable genes:", int(adata_pp.var["highly_variable"].sum()))

# Optional diagnostic; uncomment if you want to inspect HVG selection.
# sc.pl.highly_variable_genes(adata_pp)

# ------------------------------------------------------------
# 2.4 Save preprocessed dataset
# ------------------------------------------------------------
# Save the normalized and log-transformed AnnData object,
# including cell metadata, QC metrics, and HVG indicators.
#
# Subsequent scripts should load this file rather than
# repeat the preprocessing pipeline.

PROCESSED_PATH = OUTPUT_DIR / "zebrafish_processed.h5ad"

adata_pp.write_h5ad(PROCESSED_PATH)

print("\n=== PREPROCESSING COMPLETED ===")
print("Processed dataset saved to:", PROCESSED_PATH)
print("Number of cells:", adata_pp.n_obs)
print("Number of genes:", adata_pp.n_vars)
print(
    "Number of highly variable genes:",
    int(adata_pp.var["highly_variable"].sum()),
)