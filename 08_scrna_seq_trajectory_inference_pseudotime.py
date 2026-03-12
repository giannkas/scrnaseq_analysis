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
#     display_name: rnaseq
#     language: python
#     name: python3
# ---

# %% [markdown] id="8f39c64d"
# # Trajectory Inference and Pseudotime

# %% colab={"base_uri": "https://localhost:8080/", "height": 383} id="7c3f24a8" outputId="18928e5d-c041-43f8-baaa-dfe4f4132353"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import scanpy as sc
import scvelo as scv

import scipy
import numpy as np
import warnings

warnings.simplefilter(action="ignore", category=Warning)

# %% [markdown] id="786a6702"
# First, we will load a dataset on pancreatic endocrinogenesis from a recent study.

# %% colab={"base_uri": "https://localhost:8080/"} id="dd2a295d" outputId="dd12e5f8-2764-48cc-9510-0195b71e1fb8"
import sys
print(sys.version)

# %% colab={"base_uri": "https://localhost:8080/", "height": 171, "referenced_widgets": ["33ee1f0530fe42f6a8d562296e5cafbb", "2f4064f84af54d07b3984bfe80a128ca", "4d0b6d519aa342c789355432e98ebf56", "8ca9174d82fa4d70a956ac9e1deba01d", "3da12241add44c219ab8f60286de8306", "0f6bcf400c6342edb6f43b71d7f76238", "0a772d3b68fd46878a0dfbe6bbccd1d3", "53543872957944cc92f120da1e9efeba", "50b7d9f2c22b49aead0a045890c06078", "3582f7030b1041d49f407919dd69b7ac", "43a7dca8c6b1491cb9bd1d0a69d28df3"]} id="03a807f8" outputId="f220d85b-d9eb-4a79-d5e2-aca08e05691a"
adata = scv.datasets.pancreas()
adata

# %% [markdown] id="a3121c0c" vscode={"languageId": "markdown"}
# This dataset comprises single cells collected during the very early stages of mouse development across multiple cell stages. Since we have precise knowledge of the temporal ordering of these cells, this dataset serves as an excellent example for demonstrating the concepts of **trajectory inference** and **pseudotemporal ordering** of single cells.

# %% colab={"base_uri": "https://localhost:8080/", "height": 366} id="d12c8ea5" outputId="71a3beed-b94d-4d3b-9cc9-be04fd104027"
adata.obs["clusters"].value_counts()

# %% [markdown] id="JHCB7f0-DPk9"
# Let's perform the standard steps of normalization, log-transformation, and PCA on the dataset.

# %% colab={"base_uri": "https://localhost:8080/", "height": 448} id="1fbbff62" outputId="331ae588-2f99-4580-df19-223a1432b4f5"
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=3000, subset=True)
adata = adata[:, adata.var["highly_variable"]].copy()
sc.tl.pca(adata)
sc.pl.pca(adata, color='clusters')

# %% [markdown] id="fyDooGPyotZL"
# Many trajectory inference methods, including **Partition-Based Graph Abstraction (PAGA)**, utilize a graph-based approach. To construct the necessary graph, we need to analyze the nearest neighbors of each cell.
#
# 1. **Compute the Neighborhood**: We will calculate the neighborhood using **50 nearest neighbors** for each cell.
#   
# 2. **Embed the Results**: After computing the neighborhood, we will visualize the results by embedding them on a **UMAP (Uniform Manifold Approximation and Projection)**.
#
# This process will help in understanding the cellular relationships and underlying trajectory dynamics.
#

# %% id="261d03ef"
sc.pp.neighbors(adata, n_pcs = 30, n_neighbors = 50)
sc.tl.umap(adata, min_dist=0.4, spread=3)

# %% colab={"base_uri": "https://localhost:8080/", "height": 448} id="34EKpbFAo1rv" outputId="0eb9c7b1-c39a-417d-f9f2-ad8dfe76c97d"
sc.pl.umap(adata, color = ['clusters'],
           legend_loc = 'on data', edges = True)

# %% [markdown] id="jAOwR0mdD9Ne"
# Use the ground truth cell types to run PAGA. First we create the graph and initialize the positions using the umap.

# %% colab={"base_uri": "https://localhost:8080/", "height": 465} id="UWg7yZ0lpGV_" outputId="38eceb56-b134-42e1-ec70-f85bb295aee1"
# use the umap to initialize the graph layout.
sc.tl.draw_graph(adata, init_pos='X_umap')
sc.pl.draw_graph(adata, color='clusters', legend_loc='on data', legend_fontsize = 'xx-small')

# %% colab={"base_uri": "https://localhost:8080/", "height": 421} id="6jjsjHAipK1Q" outputId="e6441085-a65c-4269-c328-4c14dca594ae"
sc.tl.paga(adata, groups='clusters')
sc.pl.paga(adata, color='clusters', edge_width_scale = 0.3)

# %% colab={"base_uri": "https://localhost:8080/"} id="FNEXbYCZpZd-" outputId="74e792d4-f184-4706-806e-98b824eff3d9"
sc.tl.draw_graph(adata, init_pos='paga')

# %% [markdown] id="CZN0eDbgERAa"
# We can enhance our analysis by **redrawing the graph** using an alternate starting position from the **PAGA layout**. This flexibility allows us to explore different perspectives on the cellular trajectories.

# %% colab={"base_uri": "https://localhost:8080/", "height": 448} id="fbiKjlgKpdty" outputId="d83ad81a-8308-41ba-ad2f-600e22c1ce60"
sc.pl.draw_graph(adata, color=['clusters'], legend_loc='on data')

# %% colab={"base_uri": "https://localhost:8080/"} id="PYJP10RPpvYc" outputId="0c3a2e08-fe4d-48f5-ec45-c29c75443165"
adata.obs.keys()

# %% [markdown] id="lnbH8zQkE0p5"
# **Gene changes**
#
# We can reconstruct gene changes along PAGA paths for a given set of genes
#
# By looking at the different know lineages and the layout of the graph we define manually some paths to the graph that corresponds to specific lineages.

# %% colab={"base_uri": "https://localhost:8080/"} id="6F6eGF6VpiMu" outputId="d0f2d843-2738-45c4-f030-294f643ec660"
# Define paths
paths = [('beta', ['Ductal', 'Ngn3 low EP', 'Ngn3 high EP', 'Pre-endocrine', 'Beta']),
        ('alpha', ['Ductal', 'Ngn3 low EP', 'Ngn3 high EP', 'Pre-endocrine', 'Alpha']),
        ('delta', ['Ductal', 'Ngn3 low EP', 'Ngn3 high EP', 'Pre-endocrine', 'Delta']),
        ('epsilon', ['Ductal', 'Ngn3 low EP', 'Ngn3 high EP', 'Pre-endocrine', 'Epsilon'])]

# We need to calculate Diffusion Pseudotime (DPT) first.
# For DPT, a root cell needs to be specified. We'll pick the first 'Ductal' cell as an example.
# One might want to choose a different root cell based on your biological knowledge.
if 'iroot' not in adata.uns or adata.uns['iroot'] is None:
    # Ensure numpy is imported; it is at the top of the notebook, so it should be fine.
    adata.uns['iroot'] = np.flatnonzero(adata.obs['clusters'] == 'Ductal')[0]

sc.tl.dpt(adata)

adata.obs['distance'] = adata.obs['dpt_pseudotime']

# %% id="QmwvyKVKpkVW"
sc.tl.rank_genes_groups(adata, "clusters", method="t-test", n_genes=10)

# %% colab={"base_uri": "https://localhost:8080/", "height": 363} id="oSNavwSerZ2W" outputId="1eaa230a-4dc2-48df-f334-86344abc8163"
pd.DataFrame(adata.uns["rank_genes_groups"]["names"])

# %% id="uiGuG6lorbhf"
gene_names = ["Spp1", "Dbi", "Cldn3", "Sparc", "Mgst1", "Cldn3", "Neurog3", "Btbd17", "Sox4",
              "Map1b", "Fev", "Hmgn3", "Bex2", "Sec61b", "Tuba1a", "Meis2", "Pcsk1n", "Sst", "Arg1",
              "Rbp4", "Hhex", "Ghrl", "Isl1", "Rbp4", "Bex2"]

# %% colab={"base_uri": "https://localhost:8080/", "height": 592} id="tMryVHpsreeB" outputId="c5a50f56-30fc-497d-89b7-1ed39893ac1c"
_, axs = plt.subplots(ncols=4, figsize=(16, 8), gridspec_kw={
                     'wspace': 0.05, 'left': 0.12})
plt.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.2)
for ipath, (descr, path) in enumerate(paths):
    sc.pl.paga_path(
        adata, path, gene_names,
        show_node_names=False,
        ax=axs[ipath],
        ytick_fontsize=12,
        left_margin=0.15,
        n_avg=50,
        annotations=['distance'],
        show_yticks=True if ipath == 0 else False,
        show_colorbar=False,
        color_map='Greys',
        groups_key='clusters',
        color_maps_annotations={'distance': 'viridis'},
        title='{} path'.format(descr),
        return_data=True,
        use_raw=False,
        show=False)
plt.show()

# %% [markdown] id="8UDNQXD6FGtA"
# **Diffusion pseudotime**
#
# In addition to trajectory inference, we can define **pseudotime** at the level of individual cells. This approach enhances our understanding of cellular differentiation and progression.
#
# ### Choosing a Root Cell for Diffusion Pseudotime
#
# To calculate diffusion pseudotime effectively, it is important to select a **"root" cell** from which the pseudotime will be measured. In this context, we will choose a **ductal cell** as our root cell.
#
# ### Importance of the Root Cell
#
# 1. **Establishing a Reference Point**: The root cell serves as a reference from which all other cells will be evaluated in terms of their progression through the trajectory.
#
# 2. **Tailoring Analysis**: Choosing ductal cells allows us to focus on a specific lineage or developmental path, providing insights relevant to the biological context we are studying.
#
# 3. **Enhancing Interpretability**: By grounding our pseudotime analysis in a particular cell type, we can better interpret the dynamics and relationships between different cell states.
#
# This approach to defining pseudotime provides a clearer framework for understanding how cells transition over time and underlines the importance of context in cellular analyses.

# %% id="CPX2tZk5rfte"
adata.uns['iroot'] = np.flatnonzero(adata.obs['clusters']  == 'Ductal')[0]

# %% id="cF4Jrb2lr_AR"
sc.tl.diffmap(adata)
sc.tl.dpt(adata)

  # %% colab={"base_uri": "https://localhost:8080/", "height": 448} id="xDWOZ-d8sClA" outputId="0cf23cf1-0839-447b-f594-df2eef3f5e32"
  adata.obsm["X_umap"] = scv.datasets.pancreas().obsm["X_umap"]
  sc.pl.umap(adata, color=['clusters', 'dpt_pseudotime'], cmap=plt.cm.Spectral, wspace=0.2)

# %% id="NPdlCtGBsD4q"
