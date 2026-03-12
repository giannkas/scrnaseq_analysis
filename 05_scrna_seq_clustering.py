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

# %%
import scanpy as sc
import pandas as pd # for handling data frames (i.e. data tables)
import numpy as np # for handling numbers, arrays, and matrices
import matplotlib.pyplot as plt # plotting package
import seaborn as sns # plotting package

# %%
adata = sc.read_h5ad("02_pbmc_analysis_tutorial.h5ad")

# %%
adata

# %% [markdown]
# Clustering the data is a valuable step in single-cell analysis, as it helps identify groups of cells that share similar gene expression profiles. These clusters may correspond to distinct cell types or states within the dataset.
#
# In **Scanpy**, two widely used clustering methods are available:
#
# - **Louvain Clustering**: This method optimizes the modularity of the graph representation of the data, making it effective for detecting communities within a network.
#   
# - **Leiden Clustering**: An improvement upon the Louvain method, Leiden clustering offers better stability and can more accurately identify clusters while managing the trade-off between speed and accuracy.
#
# Utilizing either of these methods allows for insightful grouping of cells based on their expressed genes, facilitating further biological interpretation.

# %%
#sc.tl.louvain(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False)

# %%
sc.pl.umap(adata, color=["leiden"], legend_loc="on data")

# %%
n_clusters = adata.obs["leiden"].value_counts()
ax = n_clusters.plot(kind="bar")
plt.show()

# %%
n_clusters = adata.obs["phase"].value_counts()
ax = n_clusters.plot(kind="bar")
plt.show()

# %%
n_clusters = adata.obs["pct_counts_mt"].value_counts()
ax = n_clusters.plot(kind='hist')
plt.show()

# %%
n_clusters = adata.obs["n_genes"].value_counts()
ax = n_clusters.plot(kind='hist')
plt.show()

# %%
n_clusters = adata.obs["sample"].value_counts()
ax = n_clusters.plot(kind='bar')
plt.show()

# %%
n_clusters = adata.obs["n_counts"].value_counts()
ax = n_clusters.plot(kind='hist')
plt.show()

# %%
adata.obs["n_counts"]

# %% [markdown]
# When examining the clusters formed during the analysis, it’s important to determine if any clusters exhibit a noticeable bias towards particular attributes. Such biases may indicate the need for further optimization in earlier steps of your analysis.
#
# **Identifying Bias in Clusters**:
# - **Bias Indicators**: If specific clusters are predominantly associated with certain attributes (e.g., cell cycle phase or other experimental conditions), this could suggest that adjustments are necessary. 
# - **Optimization Opportunities**: Consider optimizing previous steps, such as:
#   - Adjusting the number of principal components used in neighborhood smoothing.
#   - Regressing out specific variables that may be confounding the clustering results.
#
# **Analyzing Attribute Frequencies**:
# To further investigate the distribution of attributes across your clusters, you can use commands similar to those in pandas. For example, to examine the frequency of different phases in your dataset, you can run the following command:
#
# ```python
# adata.obs["phase"].value_counts()
#

# %%
sc.pl.umap(adata, color=['n_counts', 'sample', 'n_genes', 'pct_counts_mt', 'phase'], wspace=0.3)

# %% [markdown]
# To explore how different resolution parameters affect clustering, follow these steps to create a new metadata attribute for your current clusters, perform Leiden clustering with varying resolution values, and visualize the results on the UMAP representation.
#   
#    Start by creating a new column in the metadata to store your current clusters:
#    ```python
#    adata.obs["leiden_res1"] = adata.obs["leiden"]
#

# %%
adata.obs["leiden_res1"] = adata.obs["leiden"]

# %%
sc.tl.leiden(adata, key_added="leiden_res0_1", resolution=0.1, flavor="igraph", n_iterations=2, directed=False)
sc.tl.leiden(adata, key_added="leiden_res0_5", resolution=0.5, flavor="igraph", n_iterations=2, directed=False)
sc.tl.leiden(adata, key_added="leiden_res2", resolution=2, flavor="igraph", n_iterations=2, directed=False)

# %%
sc.pl.umap(
    adata,
    color=["leiden_res0_1", "leiden_res0_5", "leiden_res1", "leiden_res2"],
    legend_loc="on data",
    ncols=2,
)

# %%
import anndata
anndata.settings.allow_write_nullable_strings = True
adata.write_h5ad("02_pbmc_analysis_tutorial.h5ad")

# %%
