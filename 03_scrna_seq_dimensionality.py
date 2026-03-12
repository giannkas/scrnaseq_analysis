# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Objectives:
#
# - Understand the differences between PCA and UMAP.
# - Perform PCA and select a reasonable number of components for downstream UMAP embeddings.
# - Visualize the contribution of different genes to each principal component.

# %%
import scanpy as sc
import pandas as pd # for handling data frames (i.e. data tables)
import numpy as np # for handling numbers, arrays, and matrices
import matplotlib.pyplot as plt # plotting package
import seaborn as sns # plotting package

# %%
adata = sc.read_h5ad("01_pbmc_analysis_tutorial.h5ad")

# %% [markdown]
# ### Principal Component Analysis

# %%
sc.pp.pca(adata, svd_solver="arpack", n_comps=50)
sc.pl.pca(adata, color="sample")

# %% [markdown]
# We can enhance our **PCA plot** by coloring it based on different factors present in **adata.obs** or by the expression levels of specific genes. This allows us to visualize how various attributes contribute to the data's structure.
#
# **Coloring the PCA Plot**
# - **Factors to Use**: You can color the plot by the **n_counts** column and the **phase** of the cells.
# - **Gene Expression**: Additionally, you can highlight the expression of specific genes, such as:
#   - **HBA1**: This gene codes for an alpha subunit of hemoglobin, which is important for oxygen transport.
#   - **IGKC**: This gene is notably one of the most highly variable genes and can provide valuable insights into cellular variation.

# %%
# visualize the first PCs, color by cell cycle phase and n_counts (unnormalized)
sc.pl.pca_scatter(adata, color=["n_counts", "phase"])
sc.pl.pca_scatter(adata, color=["HBA1", "IGKC"])

# %% [markdown]
# Each **principal component** (PC) in the analysis scores the contribution of each gene to that component. This allows us to identify which genes are more strongly correlated with a given component compared to others.
#
# - By examining these scores, we can determine which genes play a significant role in shaping the principal components.
# - Importantly, you may notice certain **biases** in the data, particularly related to:
#   - **Cell Cycle Phase**: Variations associated with the different stages of the cell cycle can influence the gene expression profiles.
#   - **n_counts**: The total number of counts per cell can also affect the interpretation of the principal components.
#
# Recognizing these biases is essential for interpreting the PCA results accurately and understanding the biological implications of the observed gene correlations.
#

# %%
sc.pl.pca_loadings(adata, components = '1,2,3')

# %%
sc.pl.pca_overview(adata)


# %% [markdown]
# Since PCA is a geometric method of dimensionality reduction, it allows us to visualize the specific genes that contribute most significantly to each principal component. 
#
# - This visualization helps us understand which genes are driving the variation in the data and how they contribute to the formation of each principal component.
# - By analyzing these contributions, we can gain insights into how different components discriminate between various cell types in the dataset.
#
# Understanding the role of specific genes in the principal components can enhance our interpretation of the results and help us identify distinct cellular populations.
#

# %%
def pca_heatmap(adata, component, groupby, use_raw=False, layer=None):
    attr = 'varm'
    keys = 'PCs'
    scores = getattr(adata, attr)[keys][:, component]
    dd = pd.DataFrame(scores, index=adata.var_names)
    var_names_pos = dd.sort_values(0, ascending=False).index[:20]

    var_names_neg = dd.sort_values(0, ascending=True).index[:20]

    pd2 = pd.DataFrame(adata.obsm['X_pca'][:, component], index=adata.obs.index)

    bottom_cells = pd2.sort_values(0).index[:300].tolist()
    top_cells = pd2.sort_values(0, ascending=False).index[:300].tolist()

    sc.pl.heatmap(adata[top_cells+bottom_cells], list(var_names_pos) + list(var_names_neg), 
                        show_gene_labels=True, groupby=groupby,
                        swap_axes=True, cmap='viridis', 
                        use_raw=use_raw, layer=layer, figsize=(6,4))


# %%
pca_heatmap(adata, component=0, groupby="sample")

# %%
pca_heatmap(adata, component=1, groupby="sample")

# %% [markdown]
# The first principal component (PC1) appears to separate cells based on their sample, a distinction that may reflect a **batch effect** rather than a true biological difference.
#
# **Observations on PC1**
# - **Genes with Positive PC1 Values**: The genes that score positively on PC1 are predominantly expressed in **PBMMC-3**. This suggests that this sample may have distinct gene expression features contributing to its separation on this axis.
# - **Genes with Negative PC1 Values**: Conversely, the genes associated with negative PC1 values are primarily expressed in **PBMMC-1** and **PBMMC-2**, indicating that these samples share similar expression patterns that differ from those in PBMMC-3.
#
# **Implications**:
# This pattern raises concerns about potential batch effects in the dataset, emphasizing the need to consider these factors in the analysis to ensure that observed differences are biologically meaningful.
#

# %% [markdown]
# We want to select the least possible PCs to use for further dimensionality reduction. Ideally, we want to capture as much data variance as possible in as few PCs as possible. `pca_variance_ratio` can help in determining how many PCs to use for downstream analysis (e.g. UMAP):

# %%
sc.pl.pca_variance_ratio(adata, log=False) # see contribution of each PC to variance

# %% [markdown]
# This plot ranks principal components (PCs) based on the percentage of variance explained by each component. The majority of the true signal in the data is captured by the PCs up until the point where we observe an **elbow** (and subsequent plateau) in the plot.
#
# - **Impact of Too Many PCs**: Including too many principal components generally has little effect on the results.
# - **Impact of Too Few PCs**: Conversely, including too few PCs can significantly distort the outcomes of the analysis.
#
# Cumulative Variance Explained: A more intuitive approach to visualizing this is to use a cumulative sum to demonstrate the percentage of unexplained variance as a function of the number of PCs. 
#
# - Upon examining the first few PCs, we can note that the elbow appears between **30 to 50 PCs**. 
# - Selecting this range ensures we capture the majority of variability in our dataset, which can then be effectively represented in two-dimensional visualizations like **UMAP** or **t-SNE**.
#

# %%
plt.plot(100 - (np.cumsum(adata.uns["pca"]["variance_ratio"])*100)/sum(adata.uns["pca"]["variance_ratio"]))
plt.ylabel('% unexplained variance') ; plt.xlabel('N PCs')

# %%
plt.plot((np.cumsum(adata.uns["pca"]["variance_ratio"])*100)/sum(adata.uns["pca"]["variance_ratio"]))
plt.ylabel('% explained variance') ; plt.xlabel('N PCs')

# %%
sc.pp.neighbors(adata, n_pcs = 30, n_neighbors = 15) # specify the number of neighbors and number of PCs you wish to use

# %%
sc.tl.tsne(adata)
sc.tl.umap(adata)

# %%
sc.pl.tsne(adata, color=["sample"])

# %%
sc.pl.umap(adata, color=["sample"])

# %%
sc.pl.umap(adata, color=["n_counts", "HBA1"])

# %% [markdown]
# `n_neighbors` controls the balance between local and global structure.
#
# **Lower values (e.g., 5-10)**
#
# Effect:
# - focuses on very local relationships.
# - clusters appear tighter and more separated.
# - more fragmented structure.
#
# Typical visual result:
# - many small clusters.
# - possible over-segmentation.
#
# Use when:
# - looking for fine subpopulations.
# - detecting rare cell types.
#
# **Higher values (e.g., 30-100)**
#
# Effect:
# - captures broader/global structure.
# - clusters become smoother and more connected.
# - small clusters may merge.
#
# Typical visual result:
# - fewer clusters.
# - more continuous trajectories.
#
# Use when:
# - studying cell differentiation trajectories.
# - datasets with gradual transitions.
# - very large datasets.

# %% [markdown]
# <table style="undefined;table-layout: fixed; width: 814px"><colgroup>
# <col style="width: 110px">
# <col style="width: 405px">
# <col style="width: 299px">
# </colgroup>
# <thead>
#   <tr>
#     <th></th>
#     <th>Effect of using very few PCs (e.g., n_pcs=5)</th>
#     <th>Effect of using many PCs (e.g., n_pcs=50)</th>
#   </tr></thead>
# <tbody>
#   <tr>
#     <td rowspan="2"><br><b>What happens</b></td>
#     <td>Only the largest variance directions are used.</td>
#     <td>More variance components are included.</td>
#   </tr>
#   <tr>
#     <td>Many subtle biological signals are ignored.</td>
#     <td>Some PCs mainly represent noise.</td>
#   </tr>
#   <tr>
#     <td rowspan="3"><br><br><br><b>UMAP effect</b></td>
#     <td>Clusters become less separated.</td>
#     <td>Clusters may become noisier.</td>
#   </tr>
#   <tr>
#     <td>Structure becomes overly simplified.</td>
#     <td>Boundaries less clean.</td>
#   </tr>
#   <tr>
#     <td>Different cell types may merge.</td>
#     <td>Sometimes new small subclusters appear.</td>
#   </tr>
#   <tr>
#     <td><br><br><b>Reason</b></td>
#     <td>PC1-PC5 typically capture broad variation, often including:<br><br>- library size.<br>- cell cycle.<br>- strong cell-type differences.<br><br>But smaller PCs still contain useful biological variation.</td>
#     <td><br><br>Higher PCs capture fine variation, but also technical noise.</td>
#   </tr>
# </tbody></table>

# %%
import anndata
anndata.settings.allow_write_nullable_strings = True
adata.write_h5ad("02_pbmc_analysis_tutorial.h5ad")

# %%
