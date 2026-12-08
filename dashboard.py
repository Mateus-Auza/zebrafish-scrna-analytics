
from pathlib import Path
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import anndata as ad
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import adjusted_rand_score

SEED = 42
PATH = Path(__file__).resolve().parent / 'outputs' / 'zebrafish_clustered.h5ad'
STAGES = ['4hpf', '6hpf', '8hpf', '10hpf', '14hpf', '18hpf', '24hpf']
MAX_HC = 5000
st.set_page_config(page_title='Zebrafish scRNA-seq Explorer', layout='wide')

@st.cache_resource(show_spinner='Loading zebrafish metadata and embeddings…')
def load(path, modified):
    a = ad.read_h5ad(path, backed='r')
    try:
        required = ['TimeID', 'TissueName', 'ClusterName', 'kmeans_cluster']
        missing = [c for c in required if c not in a.obs]
        if missing:
            raise ValueError(f'Missing obs columns: {missing}')
        if 'X_pca' not in a.obsm or 'X_tsne' not in a.obsm:
            raise ValueError('Missing X_pca or X_tsne in adata.obsm. Run dimensionality reduction first.')
        pca = np.asarray(a.obsm['X_pca'], dtype=np.float32)
        tsne = np.asarray(a.obsm['X_tsne'], dtype=np.float32)
        if pca.shape[1] < 2 or tsne.shape[1] < 2:
            raise ValueError('PCA and t-SNE must each have at least two dimensions.')
        if not np.isfinite(pca).all() or not np.isfinite(tsne[:, :2]).all():
            raise ValueError('Embedding coordinates contain non-finite values.')
        frame = a.obs[required].copy()
        for col in required:
            frame[col] = frame[col].astype('string').fillna('Unknown').astype(str)
        frame['cell_id'] = a.obs_names.astype(str)
        frame['PCA 1'], frame['PCA 2'] = pca[:, 0], pca[:, 1]
        frame['t-SNE 1'], frame['t-SNE 2'] = tsne[:, 0], tsne[:, 1]
        for col in ['total_counts', 'n_counts', 'detected_genes', 'n_genes_by_counts']:
            if col in a.obs:
                frame[col] = pd.to_numeric(a.obs[col], errors='coerce').to_numpy()
        variance_ratio = None
        if 'pca' in a.uns and 'variance_ratio' in a.uns['pca']:
            candidate = np.asarray(a.uns['pca']['variance_ratio'], dtype=float)
            if candidate.ndim == 1 and len(candidate) >= pca.shape[1] and np.all(np.isfinite(candidate)):
                variance_ratio = candidate[:pca.shape[1]]
        return frame.reset_index(drop=True), pca, variance_ratio
    finally:
        a.file.close()

def stratified_positions(positions, stages, n, seed=SEED):
    """Sample without replacement, allocating counts by stage proportions."""
    if n >= len(positions):
        return np.asarray(positions, dtype=int)
    rng = np.random.default_rng(seed)
    groups, counts = np.unique(stages, return_counts=True)
    quotas = n * counts / counts.sum()
    take = np.floor(quotas).astype(int)
    remainder = n - take.sum()
    order = np.argsort(-(quotas - take), kind='stable')
    take[order[:remainder]] += 1
    chosen = []
    for group, amount in zip(groups, take):
        if amount:
            chosen.extend(rng.choice(positions[stages == group], amount, replace=False))
    return np.asarray(sorted(chosen), dtype=int)

def fit_cluster_uncached(method, X, k, metric, linkage, eps, min_samples):
    """Fit a clustering model without caching (used for controlled benchmarks)."""

    if method == 'K-Means':
        return KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED
        ).fit_predict(X)

    if method == 'Hierarchical':
        if linkage not in ('single', 'complete', 'average'):
            raise ValueError('Unsupported linkage.')

        Z = scipy_linkage(
            X,
            method=linkage,
            metric=metric,
            optimal_ordering=False
        )

        from scipy.cluster.hierarchy import cut_tree
        return cut_tree(Z, n_clusters=[k]).ravel()

    if method == 'DBSCAN':
        return DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            n_jobs=-1
        ).fit_predict(X)

    raise ValueError(f'Unknown clustering method: {method}')

@st.cache_data(show_spinner='Fitting clustering model…', max_entries=20)
def fit_cluster(method, X, k, metric, linkage, eps, min_samples):
    """Cache labels AND the original uncached fit duration together."""
    start = time.perf_counter()
    labels = fit_cluster_uncached(method, X, k, metric, linkage, eps, min_samples)
    elapsed = time.perf_counter() - start
    return np.asarray(labels, dtype=int), elapsed


def linked_scatter(frame, embedding, color, title, selected_ids=None, height=460):
    """Plot colored cells, dim unselected cells, and highlight selected cell IDs.

    The original colored traces retain their custom_data cell IDs, enabling
    selection events to be mapped back to the same cells in both embeddings.
    """
    fig = scatter(frame, embedding, color, title, height=height)
    if selected_ids:
        ids = set(selected_ids)
        for trace in fig.data:
            trace.marker.opacity = 0.13
        chosen = frame.loc[frame['cell_id'].isin(ids)]
        if not chosen.empty:
            x, y = (('PCA 1', 'PCA 2') if embedding == 'PCA'
                    else ('t-SNE 1', 't-SNE 2'))
            fig.add_trace(go.Scattergl(
                x=chosen[x], y=chosen[y], mode='markers',
                name='Selected cells', showlegend=True,
                marker=dict(size=6, color='#EF7D32', opacity=1,
                            line=dict(width=0.4, color='#3B3B3B')),
                customdata=chosen[['cell_id']].to_numpy(),
                hovertemplate='Cell: %{customdata[0]}<extra>Selected</extra>',
            ))
    fig.update_layout(dragmode='lasso')
    return fig


def selected_ids_from_event(event, fig):
    """Extract stable cell IDs from Plotly selection events.

    Streamlit selection points may include customdata, but curve_number and
    point_index provide a fallback for installations that omit customdata.
    """
    ids = set()
    for point in event.selection.points:
        data = point.get('customdata')
        if data is not None and len(data):
            ids.add(str(data[0]))
            continue
        curve = point.get('curve_number')
        index = point.get('point_index')
        if curve is None or index is None:
            continue
        try:
            ids.add(str(fig.data[int(curve)].customdata[int(index)][0]))
        except (IndexError, TypeError, ValueError, KeyError):
            continue
    return ids



def cluster_diagnostics(subset, labels):
    """Evaluate clustering on all subset cells, including DBSCAN noise."""
    labels = np.asarray(labels, dtype=int)

    non_noise = labels != -1

    ari = adjusted_rand_score(
        subset["ClusterName"].to_numpy(),
        labels
    )

    return {
        "ari": ari,
        "n_clusters": len(np.unique(labels[non_noise])),
        "noise_percent": 100 * np.mean(~non_noise)
    }


def scatter(frame, embedding, color, title, height=460):
    x, y = (['PCA 1', 'PCA 2'] if embedding == 'PCA' else ['t-SNE 1', 't-SNE 2'])
    fig = px.scatter(frame, x=x, y=y, color=color, title=title,
                     render_mode='webgl', opacity=0.65,
                     category_orders={'TimeID': STAGES}, custom_data=['cell_id'])
    fig.update_traces(marker={'size': 4})
    fig.update_layout(height=height, legend={'itemsizing': 'constant'},
                      margin=dict(l=10, r=10, t=45, b=10))
    return fig

# ------------------------------------------------------------
# BIOLOGICAL COMPOSITION AND CLUSTER-ANNOTATION COMPARISON
# ------------------------------------------------------------
def population_dynamics(frame, top_n=10):
    """Stage-by-population table using all cells, not plotted-point samples."""
    counts = pd.crosstab(frame['TimeID'], frame['ClusterName'])
    counts = counts.reindex(STAGES, fill_value=0)
    top_labels = frame['ClusterName'].value_counts().head(top_n).index.tolist()
    compact = counts.reindex(columns=top_labels, fill_value=0).copy()
    if len(top_labels) < counts.shape[1]:
        compact['Other populations'] = counts.drop(columns=top_labels).sum(axis=1)
    compact = compact.div(compact.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    compact.index.name = 'Stage'
    return compact


def annotation_heatmap(frame, labels, mode, top_n):
    """Compare biological annotations with fitted labels on identical cells."""
    labels = np.asarray(labels, dtype=int)
    if len(frame) != len(labels):
        raise ValueError('Biological annotations and cluster assignments are misaligned.')
    assigned = pd.Series(
        ['Noise (-1)' if label == -1 else f'Cluster {label}' for label in labels],
        index=range(len(labels)), name='Computed cluster'
    )
    biological = frame['ClusterName'].reset_index(drop=True).astype(str)
    contingency = pd.crosstab(biological, assigned)
    # Keep the most represented biological populations and aggregate the rest.
    largest = biological.value_counts().head(top_n).index.tolist()
    compact = contingency.reindex(index=largest, fill_value=0).copy()
    remaining = contingency.drop(index=largest, errors='ignore')
    if not remaining.empty:
        compact.loc['Other annotations'] = remaining.sum(axis=0)
    cluster_order = sorted(
        compact.columns,
        key=lambda s: (-1 if s == 'Noise (-1)' else int(s.removeprefix('Cluster ')))
    )
    compact = compact.reindex(columns=cluster_order, fill_value=0)
    if mode == 'Row proportions (%)':
        values = compact.div(compact.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
        label = '% of biological population'
        fmt = '.1f'
    else:
        values = compact
        label = 'Cells'
        fmt = 'd'
    fig = go.Figure(data=go.Heatmap(
        z=values.to_numpy(), x=values.columns.tolist(), y=values.index.tolist(),
        colorscale='Blues', colorbar=dict(title=label),
        customdata=compact.to_numpy(),
        hovertemplate='Biological population: %{y}<br>Computed: %{x}<br>'
                      'Value: %{z:' + fmt + '}<br>Cell count: %{customdata}<extra></extra>'
    ))
    fig.update_layout(
        title='Biological annotation vs computed clusters',
        xaxis_title='Computed cluster', yaxis_title='Annotated population',
        height=max(420, 28 * len(values) + 150),
        margin=dict(l=20, r=20, t=60, b=50),
        yaxis=dict(autorange='reversed')
    )
    return fig


st.title('Zebrafish single-cell RNA-seq explorer')
st.caption('Biological composition · PCA and t-SNE · interactive clustering comparison')
if not PATH.is_file():
    st.error(f'Missing {PATH}. Run the upstream processing scripts first.')
    st.stop()
try:
    cells, pca, pca_variance_ratio = load(str(PATH), PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error(f'Could not load input: {exc}')
    st.stop()

with st.sidebar:
    st.header('Global filters')
    stages = st.multiselect('Developmental stages', [s for s in STAGES if s in set(cells.TimeID)])
    tissues = st.multiselect('Tissues', sorted(cells.TissueName.unique()))
    biological = st.multiselect('Biological clusters', sorted(cells.ClusterName.unique()))
    max_points = st.slider(
        'Maximum plotted points',
        min_value=50,
        max_value=min(20000, len(cells)),
        value=min(20000, len(cells)),
        step=50
    )
    #st.caption('Filters apply to Embeddings and Clustering. Cell composition always uses all cells.')
mask = np.ones(len(cells), dtype=bool)
for column, selected in [('TimeID', stages), ('TissueName', tissues), ('ClusterName', biological)]:
    if selected:
        mask &= cells[column].isin(selected).to_numpy()
active_pos = np.flatnonzero(mask)
active = cells.iloc[active_pos]
# ============================================================
# GLOBAL DATASET OVERVIEW
# ============================================================

st.subheader("Dataset overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Selected cells", f"{len(active):,}")
col2.metric("Developmental stages", active["TimeID"].nunique())
col3.metric("Tissues", active["TissueName"].nunique())
col4.metric("Biological populations", active["ClusterName"].nunique())

st.caption(
    f"Original dataset: {len(cells):,} cells × 30,677 genes. "
    f"Currently selected: {len(active):,} cells "
    f"({100 * len(active) / len(cells):.1f}% of cells)."
)

page1, page2, page3 = st.tabs(["Cell composition", "Embedding exploration", "Clustering analysis"])


with page1:
    st.subheader("Cell composition")

    # ------------------------------------------------------------
    # Apply global filters to cell composition
    # ------------------------------------------------------------
    composition_data = active

    st.caption(
        f"Showing composition for {len(composition_data):,} "
        f"of {len(cells):,} cells matching the global filters."
    )

    if composition_data.empty:
        st.warning("No cells match the selected filters.")

    else:
        # ------------------------------------------------------------
        # 1. Developmental-stage and tissue composition
        # ------------------------------------------------------------
        left, right = st.columns(2)

        counts = (
            composition_data.TimeID
            .value_counts()
            .reindex(STAGES, fill_value=0)
            .rename_axis("Stage")
            .reset_index(name="Cells")
        )

        left.plotly_chart(
            px.bar(
                counts,
                x="Stage",
                y="Cells",
                title="Cells by developmental stage"
            ),
            use_container_width=True
        )

        tab = pd.crosstab(
            composition_data.TimeID,
            composition_data.TissueName
        ).reindex(STAGES, fill_value=0)

        proportions = (
            tab.div(
                tab.sum(axis=1).replace(0, np.nan),
                axis=0
            ).fillna(0)
        )

        top = tab.sum().nlargest(12).index

        compact = proportions[top].copy()

        if len(top) < len(proportions.columns):
            compact["Other tissues"] = (
                proportions.drop(columns=top).sum(axis=1)
            )

        long = (
            compact.reset_index()
            .melt(
                id_vars="TimeID",
                var_name="Tissue",
                value_name="Proportion"
            )
        )

        right.plotly_chart(
            px.bar(
                long,
                x="TimeID",
                y="Proportion",
                color="Tissue",
                barmode="stack",
                title="Tissue composition within stage",
                category_orders={"TimeID": STAGES}
            ),
            use_container_width=True
        )

        # ------------------------------------------------------------
        # 3. Biological population composition across stages
        # ------------------------------------------------------------
        st.subheader(
            "Biological population composition across developmental stages"
        )

        st.caption(
            "Top populations are selected by abundance in the "
            "currently displayed data. Remaining annotations "
            "are grouped as Other populations."
        )

        # Fixed top 10 biological populations; show stage-normalized proportions.
        population_table = population_dynamics(composition_data, top_n=10)

        population_long = (
            population_table.reset_index()
            .melt(
                id_vars="Stage",
                var_name="Biological population",
                value_name="Value"
            )
        )

        population_fig = px.bar(
            population_long,
            x="Stage",
            y="Value",
            color="Biological population",
            barmode="stack",
            category_orders={"Stage": STAGES},
            title="Annotated biological populations within each stage",
            labels={"Value": "Share of selected cells (%)"},
            height=540
        )

        population_fig.update_layout(
            legend_title_text="Biological population",
            margin=dict(l=10, r=10, t=50, b=10)
        )

        st.plotly_chart(
            population_fig,
            use_container_width=True
        )


with page2:
    # Explain the offline preprocessing used to construct both embeddings.
    with st.expander("How were the embeddings generated?"):
        st.markdown("""
        **Preprocessing**
        - Normalize counts per cell and apply log1p.
        - Select 2,000 highly variable genes.

        **Dimensionality reduction**
        - **PCA:** 2,000 genes → 50 components.
        - **t-SNE:** 50 PCs → 2D nonlinear embedding.

        PCA displays the first two principal components.
        t-SNE provides an alternative visualization of local cell similarities.
        """)

    st.subheader('Linked PCA and t-SNE exploration')

    if active.empty:
        st.warning('No cells match the filters.')
    else:
        # Both embeddings share the same coloring and the same sampled cells.
        color = st.selectbox(
            'Color by',
            ['Developmental stage', 'Tissues', 'Biological clusters'],
            key='embedding_color'
        )
        color_col = {
            'Developmental stage': 'TimeID',
            'Tissues': 'TissueName',
            'Biological clusters': 'ClusterName'
        }[color]

        # Sample only for plotting; the global dataset and filters remain unchanged.
        if len(active) > max_points:
            shown = active.sample(n=max_points, random_state=SEED)
            st.caption(f"Showing {len(shown):,} of {len(active):,} filtered cells (random sample).")
        else:
            shown = active
            st.caption(f"Showing all {len(active):,} filtered cells.")


        st.caption(
            'Select cells using the lasso or box tool on either plot. '
            'Selected cells are highlighted in both embeddings, '
            'with their biological composition summarized below.'
        )

        if 'embedding_selection_version' not in st.session_state:
            st.session_state['embedding_selection_version'] = 0

        # Reset selections if filtering, sampling, or coloring changes.
        sample_signature = (
            tuple(shown['cell_id'].tolist()),
            color_col
        )

        if (
            st.session_state.get('embedding_sample_signature')
            != sample_signature
        ):
            st.session_state['embedding_sample_signature'] = sample_signature
            st.session_state.pop('linked_selected_ids', None)
            st.session_state['embedding_selection_version'] += 1

        if st.button('Clear embedding selection'):
            st.session_state.pop('linked_selected_ids', None)
            st.session_state['embedding_selection_version'] += 1
            st.rerun()

        selected = st.session_state.get('linked_selected_ids', set())

        # Render both plots with stable cell IDs for cross-highlighting.

        slots = st.columns(2)
        events = []

        for slot, name in zip(slots, ['PCA', 't-SNE']):

            fig = linked_scatter(
                shown,
                name,
                color_col,
                f'{name} · {color}',
                selected
            )

            with slot:
                event = st.plotly_chart(
                    fig,
                    use_container_width=True,
                    on_select='rerun',
                    selection_mode=('lasso', 'box'),
                    key=(
                        f'linked_{name}_'
                        f'{st.session_state["embedding_selection_version"]}'
                    )
                )

                events.append((event, fig))

        # Map selected Plotly points back to cell IDs and update both plots.

        newly_selected = set()

        for event, fig in events:
            if event is not None and hasattr(event, 'selection'):
                newly_selected.update(
                    selected_ids_from_event(event, fig)
                )

        if newly_selected and newly_selected != selected:
            st.session_state['linked_selected_ids'] = newly_selected
            st.rerun()

        # Summarize the selected plotted cells, not the full dataset.

        if selected:

            selected_cells = shown[
                shown['cell_id'].isin(selected)
            ]

            st.subheader('Selected-cell composition')

            st.caption(
                'Biological characteristics of the cells '
                'selected in PCA or t-SNE.'
            )

            st.metric('Selected cells', f'{len(selected_cells):,}')

            # ------------------------------------
            # Developmental-stage distribution
            # ------------------------------------

            stage_counts = (
                selected_cells['TimeID']
                .value_counts()
                .reindex(STAGES, fill_value=0)
                .rename_axis('Stage')
                .reset_index(name='Cells')
            )

            stage_counts['Percentage'] = (
                100 * stage_counts['Cells']
                / len(selected_cells)
            )

            # ------------------------------------
            # Tissue distribution
            # ------------------------------------

            tissue_counts = (
                selected_cells['TissueName']
                .value_counts()
                .rename_axis('Tissue')
                .reset_index(name='Cells')
            )

            # Keep 10 largest tissues, group the rest
            if len(tissue_counts) > 10:
                other_count = tissue_counts['Cells'].iloc[10:].sum()
                tissue_counts = tissue_counts.head(10).copy()

                tissue_counts = pd.concat(
                    [
                        tissue_counts,
                        pd.DataFrame({
                            'Tissue': ['Other tissues'],
                            'Cells': [other_count]
                        })
                    ],
                    ignore_index=True
                )

            tissue_counts['Percentage'] = (
                100 * tissue_counts['Cells']
                / len(selected_cells)
            )

            # ------------------------------------
            # Display composition charts
            # ------------------------------------

            left, right = st.columns(2)

            with left:
                fig_stage = px.bar(
                    stage_counts,
                    x='Stage',
                    y='Percentage',
                    title='Developmental-stage distribution',
                    category_orders={'Stage': STAGES},
                    labels={
                        'Percentage': 'Selected cells (%)'
                    },
                    hover_data={
                        'Cells': True,
                        'Percentage': ':.1f'
                    }
                )

                fig_stage.update_layout(
                    yaxis_range=[0, 100]
                )

                st.plotly_chart(
                    fig_stage,
                    use_container_width=True
                )

            with right:
                fig_tissue = px.bar(
                    tissue_counts,
                    x='Percentage',
                    y='Tissue',
                    orientation='h',
                    title='Tissue distribution',
                    labels={
                        'Percentage': 'Selected cells (%)'
                    },
                    hover_data={
                        'Cells': True,
                        'Percentage': ':.1f'
                    }
                )

                fig_tissue.update_layout(
                    yaxis_range=None,
                    xaxis_range=[0, 100],
                    yaxis={'categoryorder': 'total ascending'}
                )

                st.plotly_chart(
                    fig_tissue,
                    use_container_width=True
                )

            st.caption(
                'Percentages describe the selected plotted cells, '
                'not the complete dataset.'
            )

        else:
            st.info(
                'Use the lasso or box-selection tool on either '
                'embedding to explore the biological composition '
                'of selected cells.'
            )


with page3:    

    #============================================================
    # Local parameters
    #============================================================

    with st.expander("Why use a subset for clustering?"):
        st.markdown("""
        Clustering all 63,530 cells can be computationally
        expensive, especially with hierarchical clustering.

        A **stage-stratified random subset** enables faster
        comparisons while approximately preserving the
        distribution of developmental stages.

        Clustering uses PCA features rather than the original
        gene expression matrix.

        **Limitation:** Rare biological populations may be
        underrepresented in the subset.
        """)

    st.subheader('Interactive subset clustering comparison')
    st.caption(
    'The selected subset and PCA dimensions are shared across '
    'the clustering methods comparison and parameter comparison.'
    )
    if len(active) < 3:
        st.warning('Select at least three cells using the filters.')
    else:
        c1, c2, c3 = st.columns(3)
        n = c1.slider('Clustering subset size', 3, min(10000, len(active)), min(2000, len(active)))
        c1.caption(
        "Default: 2,000 cells for interactive exploration. "
        "Larger subsets improve representation but increase computation time."
        )
        
        # Cumulative explained variance for the available PCs
        if pca_variance_ratio is not None:

            cumulative_variance = (
                100 * np.cumsum(
                    np.asarray(pca_variance_ratio[:pca.shape[1]])
                )
            )

            min_variance = float(cumulative_variance[1])
            max_variance = float(cumulative_variance[-1])

            # Preserve the previous default of 20 PCs
            default_pcs = min(20, pca.shape[1])
            default_variance = float(cumulative_variance[default_pcs - 1])

            target_variance = c2.slider(
                "Target explained variance (%)",
                min_value=min_variance,
                max_value=max_variance,
                value=default_variance,
                step=0.1,
                format="%.1f%%"
            )

            # Minimum number of PCs reaching the target,
            # with at least 2 PCs retained
            n_pcs = max(
                2,
                int(np.searchsorted(
                    cumulative_variance,
                    target_variance,
                    side="left"
                )) + 1
            )

            explained_variance = cumulative_variance[n_pcs - 1]

            c2.caption(
                f"Clustering uses {n_pcs} PCs "
                f"({explained_variance:.1f}% explained variance)."
            )

        else:
            n_pcs = c2.slider(
                "Number of principal components (PCs)",
                min_value=2,
                max_value=pca.shape[1],
                value=min(20, pca.shape[1])
            )

            c2.caption(f"Clustering uses the first {n_pcs} PCs.")


        embedding = c3.radio(
            'Visualization embedding',
            ['PCA', 't-SNE'],
            horizontal=True,
            key='cluster_embedding'
        )

        #===========================================================
        # Comparison between methods
        #===========================================================


        methods = st.multiselect('Compare clustering methods', ['K-Means', 'Hierarchical', 'DBSCAN'],
                                 default=['K-Means', 'Hierarchical', 'DBSCAN'])
        params = {}
        for method in methods:
            with st.expander(f'{method} parameters', expanded=True):
                if method == 'K-Means':
                    k = st.slider(
                        'Number of clusters (K)',
                        2,
                        min(40, n),
                        min(10, n),
                        key='km_k'
                    )

                    params[method] = (k, 'euclidean', 'average', 0.5, 5)
                elif method == 'Hierarchical':
                    k = st.slider('Number of clusters (K)', 2, min(40, n), min(10, n), key='hc_k')
                    link = st.selectbox('Linkage', ['single', 'complete', 'average'], key='hc_link')
                    metric = 'euclidean'
                    params[method] = (k, metric, link, 0.5, 5)
                else:
                    eps = st.number_input('Neighborhood radius (eps)', min_value=0.001, value=2.0, step=0.25, key='db_eps')
                    min_samples = st.slider('Minimum points (min_samples)', 2, min(100, n), min(15, n), key='db_min')
                    metric = 'euclidean'
                    st.caption('eps is measured in PCA-space distances; adjust it to the data scale.')
                    params[method] = (2, metric, 'average', float(eps), min_samples)
        
        hc_selected = 'Hierarchical' in methods
        too_large_hc = hc_selected and n > MAX_HC
        if too_large_hc:
            st.error(f'Hierarchical clustering is limited to {MAX_HC:,} cells to protect dashboard memory.')
        # Exclude the display embedding from the fit signature: switching PCA/t-SNE only redraws plots.
        signature = (tuple(active_pos.tolist()), n, n_pcs, tuple((m, params[m]) for m in methods))
        if st.button('Run selected clustering methods', type='primary',
                     disabled=not methods or too_large_hc):
            st.session_state['cluster_request'] = signature
        if st.session_state.get('cluster_request') == signature and methods and not too_large_hc:
            pos = stratified_positions(active_pos, cells.TimeID.to_numpy()[active_pos], n)
            X = np.ascontiguousarray(pca[pos, :n_pcs])
            subset = cells.iloc[pos].copy()
            results = {}
            fit_times = {}
            for method in methods:
                try:
                    labels, elapsed = fit_cluster(method, X, *params[method])
                    results[method] = np.asarray(labels, dtype=int)
                    fit_times[method] = elapsed
                except Exception as exc:
                    st.error(f'{method} failed: {exc}')
            # A comparable ARI uses the same observations for all methods.
            # DBSCAN noise is counted as a separate label for full-subset ARI.

            # ----------------------------------------------------
            # Clustering methods comparison table
            # ----------------------------------------------------

                        
            comparison = {}

            for method, labels in results.items():
                d = cluster_diagnostics(subset, labels)

                comparison[method] = {
                    "Clustering fit time (s)": round(fit_times[method], 3),
                    "ARI vs biological annotations": round(d["ari"], 3),
                    "Number of clusters": d["n_clusters"],
                    "Noise proportion (%)": round(d["noise_percent"], 1)
                }


            st.subheader("Clustering methods comparison")

            st.dataframe(
                pd.DataFrame(comparison),
                use_container_width=True
            )

            
            st.caption(
                "ARI measures agreement with biological annotations "
                "(1 = perfect agreement; approximately 0 = chance-level agreement). "
                "All methods use the same subset and PCA dimensions. "
                "DBSCAN noise (-1) is treated as an additional cluster label."
            )


            columns = st.columns(len(methods))
            for slot, method in zip(columns, methods):
                if method not in results:
                    continue
                with slot:
                    labels = results[method]
                    st.markdown(f'#### {method}')
                    result = subset.copy()
                    result['Assigned cluster'] = ['Noise (-1)' if v == -1 else f'Cluster {v}' for v in labels]
                    shown = result.sample(n=min(max_points, len(result)), random_state=SEED) if len(result) > max_points else result
                    st.caption(f'Plot: {len(shown):,} of {len(result):,} clustered cells')
                    st.plotly_chart(scatter(shown, embedding, 'Assigned cluster', f'{method} · {embedding}', height=420),
                                    use_container_width=True)
        # ============================================================
        # Within Method COMPARISON
        # ============================================================
        st.divider()
        st.subheader('Parameter comparison — configurations A and B')
        st.caption('Compare two parameter settings on identical cells and PCA features.')
        comparison_method = st.selectbox(
            'Algorithm for parameter comparison',
            ['K-Means', 'Hierarchical', 'DBSCAN'], key='comparison_method'
        )
        comparison_params = {}
        side_a, side_b = st.columns(2)
        for label, slot in [('A', side_a), ('B', side_b)]:
            with slot:
                st.markdown(f'#### Configuration {label}')
                if comparison_method == 'K-Means':
                    k = st.slider(
                        'Number of clusters (K)',
                        2,
                        min(40, n),
                        min(5 if label == 'A' else 15, n),
                        key=f'compare_km_{label}'
                    )

                    comparison_params[label] = (
                        k, 'euclidean', 'average', 0.5, 5
                    )
                elif comparison_method == 'Hierarchical':
                    k = st.slider('K', 2, min(40, n), min(10, n),
                                  key=f'compare_hc_k_{label}')
                    link = st.selectbox('Linkage', ['single', 'complete', 'average'],
                                        index=0 if label == 'A' else 1,
                                        key=f'compare_hc_link_{label}')
                    metric = 'euclidean'
                    comparison_params[label] = (k, metric, link, 0.5, 5)
                else:
                    eps = st.number_input('Epsilon', min_value=0.001,
                                          value=2.0 if label == 'A' else 3.0,
                                          step=0.25, key=f'compare_db_eps_{label}')
                    minimum = st.slider('min_samples', 2, min(100, n), min(15, n),
                                        key=f'compare_db_min_{label}')
                    metric = 'euclidean'
                    comparison_params[label] = (2, metric, 'average', float(eps), minimum)

        comparison_too_large = comparison_method == 'Hierarchical' and n > MAX_HC
        if comparison_too_large:
            st.warning(f'Hierarchical clustering supports at most {MAX_HC:,} cells.')
        comparison_signature = (
            tuple(active_pos.tolist()), n, n_pcs, comparison_method,
            comparison_params['A'], comparison_params['B']
        )
        if st.button('Run parameter comparison', type='primary',
                     disabled=comparison_too_large, key='run_comparison'):
            st.session_state['comparison_request'] = comparison_signature
        if (st.session_state.get('comparison_request') == comparison_signature
                and not comparison_too_large):
            compare_pos = stratified_positions(active_pos,
                                               cells.TimeID.to_numpy()[active_pos], n)
            compare_subset = cells.iloc[compare_pos].copy()
            compare_X = np.ascontiguousarray(pca[compare_pos, :n_pcs])
            fitted = {}
            comparison_times = {}
            for label in ('A', 'B'):
                try:
                    labels, elapsed = fit_cluster(
                        comparison_method, compare_X, *comparison_params[label]
                    )
                    fitted[label] = np.asarray(labels, dtype=int)
                    comparison_times[label] = elapsed
                except Exception as exc:
                    st.error(f'Configuration {label} failed: {exc}')
            if len(fitted) == 2:
                summary = []
                for label in ('A', 'B'):
                    d = cluster_diagnostics(compare_subset, fitted[label])
                    summary.append({
                        'Configuration': label,
                        'ARI vs biological annotations': round(d['ari'], 3),
                        'n_clusters': d['n_clusters'],
                        'Noise (%)': round(d['noise_percent'], 1),
                        'Fit time (s)': round(comparison_times[label], 4),
                    })
                st.dataframe(pd.DataFrame(summary).set_index('Configuration'),
                             use_container_width=True)
                agreement = adjusted_rand_score(fitted['A'], fitted['B'])
                st.metric('ARI between configurations A and B', f'{agreement:.3f}')
                st.caption('Partition agreement uses all subset cells, including '
                           'DBSCAN noise as a separate label. ARI vs biological '
                           'annotations also includes DBSCAN noise as a separate label.')
                plot_slots = st.columns(2)
                for label, slot in zip(('A', 'B'), plot_slots):
                    with slot:
                        display = compare_subset.copy()
                        display['Assigned cluster'] = [
                            'Noise (-1)' if v == -1 else f'Cluster {v}'
                            for v in fitted[label]
                        ]
                        if len(display) > max_points:
                            display = display.sample(n=max_points, random_state=SEED)
                        st.plotly_chart(scatter(display, embedding, 'Assigned cluster',
                                                f'Configuration {label} · {embedding}',
                                                height=420), use_container_width=True)
         # ============================================================
        # EXECUTION TIME AND SCALABILITY
        # ============================================================

        st.divider()
        st.subheader("Execution time and scalability")

        st.caption(
            "Clustering execution times were measured offline on "
            "stage-stratified subsets of increasing size. "
            "Results are precomputed to keep the dashboard responsive."
        )

        # ------------------------------------------------------------
        # Benchmark methodology
        # ------------------------------------------------------------

        with st.expander("Benchmark methodology"):

            st.markdown("""
            **Experimental setup**

            - Subset sizes: 500, 1,000, 2,000 and 4,000 cells.
            - Sampling: stage-stratified random sampling.
            - Features: first 20 principal components.
            - Repetitions: 20 per method and subset size.
            - Warm-up: one untimed execution per configuration.

            **Fixed algorithm parameters**

            - K-Means: K = 10, Euclidean distance.
            - Hierarchical: average linkage, Euclidean distance.
            - DBSCAN: eps = 2, min_samples = 15.

            **Performance metrics**

            - Median execution time.
            - Interquartile range (IQR): variability across repetitions.

            Execution times exclude sampling, visualization
            and clustering diagnostics.

            Results depend on the hardware and system load.
            """)

        # ------------------------------------------------------------
        # Load precomputed benchmark results
        # ------------------------------------------------------------

        benchmark_path = (
            Path(__file__).resolve().parent
            / "benchmarks"
            / "clustering_summary.csv"
        )

        if benchmark_path.exists():

            benchmark = pd.read_csv(benchmark_path)

            required_columns = {
                "Cells", "Method", "Median", "Q1", "Q3"
            }

            if not required_columns.issubset(benchmark.columns):

                st.warning(
                    "Benchmark results use an outdated format. "
                    "Rerun benchmark_clustering.py to generate "
                    "median and quartile statistics."
                )

            else:

                benchmark = benchmark.sort_values(
                    ["Method", "Cells"]
                )

                # Asymmetric error bars
                benchmark["Error_upper"] = (
                    benchmark["Q3"] - benchmark["Median"]
                )

                benchmark["Error_lower"] = (
                    benchmark["Median"] - benchmark["Q1"]
                )

                # ------------------------------------------------
                # Execution time visualization
                # ------------------------------------------------

                fig = px.line(
                    benchmark,
                    x="Cells",
                    y="Median",
                    color="Method",
                    markers=True,
                    error_y="Error_upper",
                    error_y_minus="Error_lower",
                    title="Clustering execution time vs subset size",
                    labels={
                        "Cells": "Number of cells",
                        "Median": "Median fit time (seconds)",
                        "Method": "Clustering method"
                    },
                    hover_data={
                        "Q1": ":.4f",
                        "Q3": ":.4f",
                        "Error_upper": False,
                        "Error_lower": False
                    }
                )

                fig.update_traces(
                    line=dict(width=2.5),
                    marker=dict(size=7)
                )

                fig.update_layout(
                    height=450,
                    margin=dict(l=10, r=10, t=50, b=10),
                    legend_title_text="Method"
                )

                fig.update_xaxes(
                    tickmode="array",
                    tickvals=[500, 1000, 2000, 4000]
                )

                fig.update_yaxes(
                    rangemode="tozero"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Points represent median execution times "
                    "across 20 repetitions. Error bars represent "
                    "the interquartile range (25th–75th percentiles)."
                )

        else:

            st.info(
                "Scalability results are not available. "
                "Run benchmark_clustering.py to generate them."
            )