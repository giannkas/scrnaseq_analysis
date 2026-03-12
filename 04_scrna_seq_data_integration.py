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

# %% [markdown]
# For straightforward integration tasks, it is beneficial to start with the **Harmony** algorithm. The **harmonypy** package is a Python port of the original Harmony tool developed in R.
#
# **How Harmony Works**:
# - **Data Embedding**: Harmony employs a variant of **singular value decomposition (SVD)** to embed the data into a lower-dimensional space.
# - **Finding Similar Cells**: Once the data is embedded, Harmony identifies **mutual nearest neighborhoods** of similar cells across different batches.
# - **Batch Effect Correction**: Using these neighborhoods, Harmony corrects for batch effects in a **locally adaptive (non-linear)** fashion. This approach allows for more accurate integration of data from diverse sources.

# %%
import harmonypy as hm

# %% [markdown]
# Harmonypy operates on the principal components you previous obtained using the command `sc.tl.pca`. These are stored in your adata object under the `.obsm` field as `X_pca`.

# %%
mat_PC = adata.obsm["X_pca"]

# %%
mat_PC

# %% [markdown]
# We run harmony on the data to correct for any batch effects. We have to specify with `vars_use` the metadata column name in `adata.obs` that we would like to correct for.

# %%
ho = hm.run_harmony(data_mat = mat_PC, meta_data=adata.obs, vars_use=["sample"])

# %%
pc_std = np.std(ho.Z_corr, axis=0).tolist()

# %%
len(pc_std)

# %%
ho.Z_corr

# %% [markdown]
# We can then visualize the extent to which each of the principal components was rescaled by harmonypy to correct for batch effects.

# %%
sns.scatterplot(x=range(0, len(pc_std)), y=sorted(pc_std, reverse=True))

# %%
adata.obsm["X_pcahm"] = ho.Z_corr

# %%
adata.obsm["X_pcahm"]

# %% [markdown]
# Now that we have utilized Harmony to correct for batch effects in our principal components, we need to rerun the steps for **nearest neighbors** and **UMAP** to obtain a new UMAP representation. 
#
# **Calculate Neighbors**: When running `sc.pp.neighbors`, ensure to specify that you want to use the Harmony-adjusted principal components (PCs) instead of the original ones. Use the argument `use_rep='X_pcahm'` to indicate this.
#    
#    ```python
#    sc.pp.neighbors(adata, use\_rep='X\_pcahm')
#

# %%
sc.pp.neighbors(adata, n_pcs=30, use_rep="X_pcahm")
sc.tl.umap(adata)

# %%
sc.pl.umap(adata, color=["sample"])

# %% [markdown]
# The new UMAP embedding shows a more intermixed distribution among the three samples, indicating a better integration of the data. However, there are still distinct regions within the UMAP that are predominantly occupied by cells from the **PBMMC-2** sample.
#
# **Observations on PBMMC-2**:
# - **Cell Occupation**: Certain areas of the UMAP appear to be significantly more populated by cells from the PBMMC-2 sample than by cells from the other samples.
# - **Potential Cell Type Differentiation**: Given the observed differences in quality control metrics and the expression levels of genes such as **HBA1**, it is possible that PBMMC-2 contains a greater population of a specific cell type, such as **erythrocytes**, when compared to PBMMC-1 and PBMMC-3.
#
# These findings suggest that further investigation into the cellular composition of PBMMC-2 may be warranted to understand its distinct biological characteristics.
#

# %%
import anndata
anndata.settings.allow_write_nullable_strings = True
adata.write_h5ad("02_pbmc_analysis_tutorial.h5ad")

# %%
