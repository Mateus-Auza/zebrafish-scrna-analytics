# Interactive Single-Cell RNA-seq Analytics Dashboard

**Data Science | Unsupervised Machine Learning | High-Dimensional Data | Interactive Visualization**

`Python` `scikit-learn` `Scanpy` `SciPy` `Streamlit` `Plotly` `AnnData`

## 1. Project Overview

An interactive visual analytics application for exploring zebrafish embryonic development using high-dimensional single-cell RNA-sequencing (scRNA-seq) data.

The project integrates data preprocessing, dimensionality reduction, unsupervised machine learning, interactive visualization and computational performance benchmarking into a reproducible Python workflow.

Beyond descriptive visualization, the application enables users to conduct controlled clustering experiments and investigate how observation selection, feature dimensionality, algorithm choice and hyperparameters influence clustering results.

### Project at a Glance

| Metric | Value |
|---|---|
| Cells analyzed | 63,530 |
| Original features | 30,677 genes |
| Potential expression entries | 1.95 billion |
| Data sparsity | 93.3% |
| Dimensionality reduction | PCA and t-SNE |
| Clustering algorithms | 3 |
| Timed benchmark executions | 240 |
| Interactive analytical modules | 3 |

### Key Contributions

- Developed a reproducible analytical pipeline for large, sparse, high-dimensional biological data.
- Integrated PCA and t-SNE into coordinated interactive visualizations with linked cell selection.
- Developed an interactive clustering experimentation environment supporting algorithm comparison and hyperparameter sensitivity analysis.
- Implemented quantitative clustering evaluation using the Adjusted Rand Index (ARI), cluster counts, noise proportions and execution times.
- Designed a controlled computational benchmark to investigate clustering scalability.
- Improved computational responsiveness through precomputed embeddings, sparse data structures and adjustable sampling.


### Quick Start

Make sure Python and Git are installed before proceeding.

**1. Clone the repository and create a virtual environment**

```bash
git clone https://github.com/Mateus-Auza/zebrafish-scrna-analytics.git
cd zebrafish-scrna-analytics
python -m venv .venv
```

**2. Activate the virtual environment**

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

**3. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Execute the analytical pipeline**

```bash
python data_exploration.py
python dimensionality_reduction.py
python clustering.py
```

The dataset (259 MB) is automatically downloaded from GitHub
Releases during the first execution of `data_exploration.py`
and stored in the `data/` directory.

No manual dataset setup is required. Subsequent executions
reuse the local dataset.

**5. Launch the interactive dashboard**

```bash
python -m streamlit run dashboard.py
```

Open the application at [http://localhost:8501](http://localhost:8501).

For detailed installation instructions, manual dataset download
and optional computational benchmarking, see
[Installation and Usage](#8-installation-and-usage).



---

## 2. Interactive Dashboard

The application is developed using **Streamlit and Plotly** and organized into three complementary analytical modules.

Global filters allow users to restrict the active population by developmental stage, tissue and biological population.

### 2.1. Cell Composition

Explore how sampled cellular populations are distributed across developmental stages.

**Features:**

- Dynamic dataset summary statistics.
- Absolute cell counts across developmental stages.
- Relative tissue and biological population composition.
- Interactive filtering and hover information.
- Automatic updates following changes to the active population.

Composition statistics are computed using all observations matching the global filters, independently of visualization sampling.

**Example:** Select Mesoderm to restrict the analysis from 63,530 to 12,104 cells and investigate its composition throughout embryonic development.

![Complete dataset.](screenshots/composition_after.png){width=100%}

![Mesoderm selection.](screenshots/composition_before.png){width=100%}

### 2.2. Linked Embedding Exploration

Explore high-dimensional gene-expression structures through coordinated PCA and t-SNE representations.

**Features:**

- Side-by-side PCA and t-SNE scatter plots.
- Coloring by developmental stage, tissue or biological population.
- Adjustable visualization sample size of up to 20,000 cells.
- Lasso and rectangular selection.
- Bidirectional highlighting between embeddings.
- Dynamic characterization of selected observations.

Stable cell identifiers establish correspondence between representations, allowing users to select a group of cells in one embedding and investigate its structure in the other.

**Example:** Select a visually distinct group in t-SNE, identify the corresponding cells in PCA and examine their developmental-stage and tissue distributions.

![Linked PCA and t-SNE selection.](screenshots/linked_cells.png)

![Characterization of selected cells.](screenshots/linked_cells_summary.png)

### 2.3. Interactive Clustering Analysis

The clustering module enables users to design and execute their own unsupervised machine learning experiments.

Rather than relying exclusively on predefined clustering results, users control three components of the analytical experiment:

| Component | User controls |
|---|---|
| Observation selection | Active population and clustering subset size |
| Information retention | Target cumulative PCA explained variance |
| Model configuration | Clustering algorithm and hyperparameters |

Clustering is performed in PCA space, while results can be visualized using either PCA or t-SNE coordinates.

#### Supported Algorithms

| Algorithm | Approach | Adjustable parameters |
|---|---|---|
| K-Means | Centroid-based | Number of clusters |
| Hierarchical clustering | Agglomerative | Number of clusters and linkage |
| DBSCAN | Density-based | `eps` and `min_samples` |

Hierarchical clustering supports single, complete and average linkage.

Two complementary experimental modes are available.

#### Between-Method Comparison

Compare different clustering algorithms using identical observations and retained principal components.

For example:

| Algorithm | Configuration |
|---|---|
| K-Means | K = 10 |
| Hierarchical | K = 10, average linkage |
| DBSCAN | eps = 2, min_samples = 15 |

Side-by-side visualizations and quantitative evaluation tables allow users to compare partition structures, agreement with biological annotations and computational efficiency.

![Between-method comparison.](screenshots/between_comparison.png)


#### Within-Method Comparison

Investigate the sensitivity of a single algorithm to changes in its hyperparameters.

For example, compare K-Means with K = 5 and K = 15 while maintaining identical observations and PCA features.

The Adjusted Rand Index between configurations A and B provides an additional measure of partition agreement independently of the biological annotations.

![Within-method comparison.](screenshots/within_comparison.png)

#### Clustering Evaluation

| Metric | Purpose |
|---|---|
| Adjusted Rand Index (ARI) | Agreement with biological reference annotations |
| Between-configuration ARI | Agreement between two clustering configurations |
| Number of clusters | Identified groups, excluding noise |
| Noise proportion | Observations classified as noise |
| Execution time | Computational cost of clustering |

Existing biological annotations are treated as reference labels rather than definitive ground truth.

The objective is not to identify a universally optimal clustering algorithm, but to investigate the consequences of different analytical decisions under controlled experimental conditions.

---

## 3. Dataset

The project uses the `WagnerScience2018.h5ad` dataset associated with Wagner et al. (2018), containing single-cell gene-expression measurements collected during zebrafish embryonic development.

| Property | Description |
|---|---|
| Organism | Zebrafish (*Danio rerio*) |
| Observations | 63,530 cells |
| Features | 30,677 genes |
| Developmental stages | 4, 6, 8, 10, 14, 18 and 24 hpf |
| Data format | AnnData (`.h5ad`) |
| Matrix sparsity | Approximately 93.3% |

*hpf: hours post-fertilization.*

Available metadata include:

| Variable | Description |
|---|---|
| `TimeID` | Developmental stage |
| `TissueName` | Annotated tissue |
| `ClusterName` | Biological population annotation |
| `batch` | Experimental batch |

The high dimensionality and sparsity of the expression matrix motivate the use of feature selection, dimensionality reduction and memory-efficient data structures.

---

## 4. Analytical Pipeline

The project separates expensive offline computations from interactive analytical operations.

**Offline pipeline**

1. Exploratory data analysis and data preprocessing.
2. Highly variable gene selection.
3. PCA and t-SNE dimensionality reduction.
4. Reference clustering and statistical evaluation.
5. Computational performance benchmarking.
6. Storage of processed data and precomputed representations.

**Interactive application**

1. Filter the active population.
2. Explore biological composition and embeddings.
3. Select observations and information retention.
4. Configure and execute clustering experiments.
5. Compare visual, statistical and computational results.

### 4.1. Data Preprocessing

Preprocessing is implemented using Scanpy and AnnData.

| Operation | Configuration |
|---|---|
| Normalization | 10,000 counts per cell |
| Transformation | `log1p` |
| Feature selection | 2,000 highly variable genes |
| HVG selection method | Seurat |
| Random seed | 42 |

The full expression matrix is retained, while dimensionality reduction uses the selected highly variable genes.

### 4.2. Dimensionality Reduction

| Method | Transformation | Purpose |
|---|---|---|
| PCA | 2,000 genes → 50 PCs | Feature extraction and clustering |
| t-SNE | 50 PCs → 2 dimensions | Nonlinear visualization |

PCA captures major linear sources of variation, while t-SNE emphasizes local relationships between observations.

Clustering is performed exclusively in PCA space to avoid relying on distances and densities potentially distorted by two-dimensional t-SNE projections.

### 4.3. Offline Reference Analysis

The offline analysis provides a reproducible reference for subsequent interactive experiments.

- K-Means is fitted on the complete dataset.
- All three algorithms are compared on a common stage-stratified subset of 4,000 cells.
- The first 20 principal components are used as clustering features.
- Clustering assignments, evaluation metrics and diagnostic visualizations are stored for subsequent analysis.

The interactive application extends this workflow by allowing users to independently adjust the clustering subset size, cumulative explained variance and algorithm parameters.

Stage-stratified sampling approximately preserves the developmental-stage distribution of the active population while reducing computational costs.

---

## 5. Computational Performance and Scalability

A controlled runtime benchmark evaluates how clustering execution time changes with the number of observations.

### 5.1. Experimental Design

| Component | Configuration |
|---|---|
| Sample sizes | 500, 1,000, 2,000 and 4,000 cells |
| Sampling | Stage-stratified random sampling |
| Input features | First 20 principal components |
| Algorithms | K-Means, Hierarchical, DBSCAN |
| Timed repetitions | 20 per configuration |
| Warm-up | One untimed execution per configuration |
| Execution order | Randomized |

Algorithm hyperparameters and feature dimensionality are held fixed throughout the benchmark to isolate the effect of sample size.

### 5.2. Benchmark Results

![Clustering scalability benchmark](benchmarks/clustering_scalability.png)

Approximate median execution times at 4,000 observations:

| Algorithm | Median execution time |
|---|---:|
| DBSCAN | 0.02 s |
| K-Means | 0.18 s |
| Hierarchical clustering | 0.70 s |

**Key findings:**

- DBSCAN achieves the lowest median execution time across all investigated sample sizes.
- K-Means maintains relatively stable execution times within the investigated range.
- Hierarchical clustering exhibits the strongest runtime growth, particularly between 2,000 and 4,000 observations.
- All three algorithms remain suitable for interactive experimentation within the benchmarked range.

These findings motivate adjustable clustering subset sizes, particularly for hierarchical clustering.

The benchmark reports median execution times and interquartile variability. Measurements include clustering and assignment construction but exclude data loading, sampling, visualization and evaluation metrics.

Results are specific to the selected configurations, dataset and computational environment and should not be interpreted as universal algorithm rankings.

---

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | NumPy, pandas |
| Single-cell data analysis | Scanpy, AnnData |
| Machine learning | scikit-learn, SciPy |
| Statistical evaluation | Adjusted Rand Index |
| Interactive visualization | Plotly |
| Application development | Streamlit |
| Static visualization | Matplotlib |
| Performance benchmarking | `time.perf_counter()` |

---

## 7. Repository Structure

```text
zebrafish-scrna-analytics/
│
├── data/
│   └── WagnerScience2018.h5ad
│
├── outputs/
│   ├── zebrafish_processed.h5ad
│   ├── zebrafish_embeddings.h5ad
│   ├── zebrafish_clustered.h5ad
│   ├── clustering_summary.csv
│   ├── clustering_cluster_sizes.csv
│   ├── clustering_tsne_comparison.png
│   └── dbscan_k_distance.png
│
├── benchmarks/
│   ├── clustering_timings.csv
│   ├── clustering_summary.csv
│   └── clustering_scalability.png
│
├── data_exploration.py
├── dimensionality_reduction.py
├── clustering.py
├── benchmark_clustering.py
├── dashboard.py
├── requirements.txt
├── README.md
└── report.pdf
```

| Script | Responsibility |
|---|---|
| `data_exploration.py` | Exploratory analysis and preprocessing |
| `dimensionality_reduction.py` | PCA, explained variance and t-SNE |
| `clustering.py` | Offline clustering and evaluation |
| `benchmark_clustering.py` | Runtime and scalability benchmarking |
| `dashboard.py` | Interactive visual analytics application |

The `outputs/` and `benchmarks/` directories contain generated artifacts that can be reproduced by executing the computational pipeline.

---

## 8. Installation and Usage

### 8.1. Environment Setup

Create a virtual environment from the project root:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

> **Windows troubleshooting:** If PowerShell blocks the
> activation script due to its execution policy, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then retry:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 8.2. Dataset Setup


#### Original scientific source

- [Original publication — Wagner et al. (2018)](https://doi.org/10.1126/science.aar4362)
- [NCBI GEO — GSE112294](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE112294)

#### Dataset download

From the project root directory, execute:

```bash
python data_exploration.py
```

The script automatically:

1. Creates the `data/` directory if it does not exist.
2. Checks whether `WagnerScience2018.h5ad` is available locally.
3. Downloads the dataset from GitHub Releases if it is missing.
4. Saves the dataset in `data/WagnerScience2018.h5ad`.
5. Loads the dataset and continues the analytical pipeline.

No manual download or file manipulation is required.

An internet connection is required for the initial download.
Subsequent executions reuse the local dataset.

### 8.3. Reproduce the Analytical Pipeline

Execute the following commands sequentially:

```bash
python data_exploration.py
python dimensionality_reduction.py
python clustering.py
```

**Optional — Reproduce the computational benchmarks:**

```bash
python benchmark_clustering.py
```

The benchmarking step is not required to launch the dashboard
but reproduces the runtime scalability results presented in Section 5.

### 8.4. Launch the Dashboard

```bash
python -m streamlit run dashboard.py
```

The application is typically available at:

```text
http://localhost:8501
```

The dashboard loads precomputed representations and available benchmark results, while interactive clustering models are fitted on demand.

Random seeds and project-relative paths are used to improve reproducibility. Exact results and execution times may depend on package versions, hardware and computational settings.

---

## 9. Limitations and Future Improvements

| Current limitation | Potential improvement |
|---|---|
| Information loss in low-dimensional embeddings | Integrate UMAP and alternative representations |
| Rare populations may be underrepresented | Investigate rare-population-aware sampling |
| Dependence on biological reference annotations | Introduce internal clustering evaluation metrics |
| Sensitivity to sampling and hyperparameters | Conduct clustering stability analysis |

Observed cell proportions characterize the sampled dataset rather than necessarily representing true biological proportions. Similarly, visually distinct groups and high ARI values should not be interpreted as definitive evidence of biological validity.

Offline clustering evaluation excludes observations with missing reference annotations, whereas the interactive application currently includes them under the `Unknown` category. Consequently, offline and interactive ARI values may not be directly comparable.

---

## 10. References

- Wagner, D. E., et al. (2018). Single-cell mapping of gene expression landscapes and lineage in the zebrafish embryo. *Science*, 360(6392), 981–987.
- Wolf, F. A., Angerer, P., & Theis, F. J. (2018). SCANPY: Large-scale single-cell gene expression data analysis. *Genome Biology*, 19, 15.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations.
- Ester, M., et al. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2, 193–218.
- Munzner, T. (2014). *Visualization Analysis and Design*. CRC Press.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Additional methodological details, visualization design choices and experimental results are available in the accompanying [project report](report.pdf).

---

## Academic Context

**Author:** Mateus Auza Cruz  
**Program:** Master's in Statistics  
**Institution:** UCLouvain — Université catholique de Louvain  
**Course:** LDACS2210 — Information Visualization  
**Academic year:** 2026–2027

This project demonstrates the integration of statistical learning, high-dimensional data analysis, computational experimentation and interactive software development into a reproducible data science application.