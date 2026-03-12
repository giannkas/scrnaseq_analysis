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
# - Perform size normalization and log transformation of single-cell data.
# - Intuitively understand what “normalization” does to your data.
# - Identifying highly variable gene features.
# - Perform data scaling.
# - Assign categorical cell cycle phases to single cells.

# %%
import scanpy as sc
import pandas as pd # for handling data frames (i.e. data tables)
import numpy as np # for handling numbers, arrays, and matrices
import matplotlib.pyplot as plt # plotting package
import seaborn as sns # plotting package

# %%
adata = sc.read_h5ad("PBMC_analysis_tutorial.h5ad")

# %% [markdown]
# ### Shift logarithm normalization
#
# The **shifted logarithm** is an efficient normalization technique that has several advantages:
#
# **Advantages of Shifted Logarithm**
# - **Speed**: It operates quickly, making it suitable for large datasets.
# - **Effective Uncovering of Latent Structures**: This method tends to outperform other normalization techniques, particularly when followed by **principal component analysis (PCA)**. It helps reveal the underlying patterns in the data effectively.
# - **Variance Stabilization**: The shifted logarithm is beneficial for stabilizing variance, which is crucial for subsequent dimensionality reduction.
# - **Enhanced Differential Expression Identification**: It aids in the accurate identification of differentially expressed genes, providing reliable results for further analysis.
#
# $$
# f(y) = \log \left( \frac{y}{s} + y_0 \right)
# $$
#
# where `y` being the raw counts, `s` being a so-called size factor and `y_0` describing a pseudo-count. The size factors are determined for each cell to account for variations in sampling effects and different cell sizes. The size factor for a cell `c` can be calculated by:
#
# $$
# s_c = \frac{\sum_g y_{gc}}{L}
# $$
#
# with `g` indexing different genes and `L` describing a target sum. There are different approaches to determine the size factors from the data. We will leverage the scanpy default in this section with `L` being the median raw count depth in the dataset. Many analysis templates use fixed values for `L`, for example `L = 10^6`, resulting in "counts per million" metric (CPM). 

# %%
median_raw_counts = np.median(adata.obs['n_counts'])
size_factors = np.array(adata.obs['n_counts'] / median_raw_counts)
log_shifted_matrix = np.log(adata.X / size_factors[:,None] + 1) # we use a pseudo-count of 1

# %% [markdown]
# **Visualize results and compare to scanpy normalization**

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
p1 = sns.histplot(adata.obs["n_counts"], bins=100, kde=False, ax=axes[0])
axes[0].set_title("Total counts")
p2 = sns.histplot(log_shifted_matrix.sum(1), bins=100, kde=False, ax=axes[1])
axes[1].set_title("Shifted logarithm")
plt.show()

# %%
# This can be easily done with scanpy normalize_total and log1p functions
scales_counts = sc.pp.normalize_total(adata, target_sum=None, inplace=False)
# log1p transform - log the data and adds a pseudo-count of 1
scales_counts = sc.pp.log1p(scales_counts["X"], copy=True)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
p1 = sns.histplot(adata.obs["n_counts"], bins=100, kde=False, ax=axes[0])
axes[0].set_title("Total counts")
p2 = sns.histplot(scales_counts.sum(1), bins=100, kde=False, ax=axes[1])
axes[1].set_title("Shifted logarithm")
plt.show()

# %% [markdown]
# To ensure that what we did is also the scanpy normalization process, we need to verify that it aligns with the normalization implemented in **Scanpy**. 
#
# - You should expect to see a **correlation coefficient** greater than **0.999999**. This indicates a strong agreement between your normalization method and that of Scanpy.
# - It’s important to note that the reason we may not achieve a correlation of **1.0** is due to the **precision limitations** of floating-point numbers used by Scanpy. This slight discrepancy is normal and does not imply a significant difference in the normalization outcomes.
#

# %%
from scipy.stats import pearsonr

pearsonr(np.array(scales_counts).flatten(),
         np.array(log_shifted_matrix).flatten())

# %%
# To directly change the data 'in place', use the following:
sc.pp.normalize_total(adata, target_sum=None)
sc.pp.log1p(adata)

# %% [markdown]
# ### Cell cycle characterization and regression - dimensionality reduction

# %% [markdown]
# An optional yet beneficial step in your analysis is to perform **cell cycle characterization**. This involves reducing the dimensionality of your data to better understand the impact of the cell cycle on your results.
#
# **Importance of Cell Cycle Characterization**
# - **Convoluting Factor**: The cell cycle signature can often interfere with the signatures of different cell types. 
# - **Enhanced Clarity**: By characterizing the cell cycle, you can isolate its effects, which allows for clearer interpretation of cell type signatures in your dataset.

# %%
S_genes_mouse = np.array(['MCM5', 'PCNA', 'TYMS', 'FEN1', 'MCM2', 'MCM4', 'RRM1', 'UNG',
       'GINS2', 'MCM6', 'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'CENPU',
       'HELLS', 'RFC2', 'RPA2', 'NASP', 'RAD51AP1', 'GMNN', 'WDR76',
       'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2', 'RAD51', 'RRM2',
       'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM', 'CASP8AP2',
       'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'BRIP1', 'E2F8'])
G2M_genes_mouse = np.array(['HMGB2', 'CDK1', 'NUSAP1', 'UBE2C', 'BIRC5', 'TPX2', 'TOP2A',
       'NDC80', 'CKS2', 'NUF2', 'CKS1B', 'MKI67', 'TMPO', 'CENPF',
       'TACC3', 'PIMREG', 'SMC4', 'CCNB2', 'CKAP2L', 'CKAP2', 'AURKB',
       'BUB1', 'KIF11', 'ANP32E', 'TUBB4B', 'GTSE1', 'KIF20B', 'HJURP',
       'CDCA3', 'JPT1', 'CDC20', 'TTK', 'CDC25C', 'KIF2C', 'RANGAP1',
       'NCAPD2', 'DLGAP5', 'CDCA2', 'CDCA8', 'ECT2', 'KIF23', 'HMMR',
       'AURKA', 'PSRC1', 'ANLN', 'LBR', 'CKAP5', 'CENPE', 'CTCF', 'NEK2',
       'G2E3', 'GAS2L3', 'CBX5', 'CENPA'])

sc.tl.score_genes_cell_cycle(adata, s_genes=S_genes_mouse, g2m_genes=G2M_genes_mouse)

# %%
n2c = {"G1":"red", "S":"green", "G2M":"blue"} # use to assign each cell a color based on phase in the scatter plot
plt.scatter(adata.obs['S_score'], adata.obs['G2M_score'], c=[n2c[k] for k in adata.obs['phase']])
plt.xlabel('S score') ; plt.ylabel('G2M score')
plt.show()

# %%
adata.obs['S_score']

# %%
adata.obs['phase'].value_counts()

# %%
adata.obs['phase'].value_counts()/adata.n_obs

# %% [markdown]
# ### Highly variable gene selection
#
# Next, we will calculate a subset of features that show high **cell-to-cell variation** in the dataset. This means some genes are highly expressed in certain cells while expressed at lower levels in others. Genes that exhibit similar expression levels across all cells are less useful for differentiating between different cell types.
#
# **Identifying Highly Variable Genes**
# The procedure used in **Scanpy** models the mean-variance relationship that is inherent in single-cell data. This is implemented in the function **sc.pp.highly_variable_genes**. By default, this function returns **2,000 highly variable genes** per dataset, which will be crucial for downstream analyses like **PCA** (Principal Component Analysis).
#
# **Importance of Data Correction**
# While correcting for technical covariates is vital for revealing the underlying biological signals, addressing biological covariates helps highlight specific biological signals of interest. 
#
# Common biological data corrections include:
# - Removing the effects of the **cell cycle** on the transcriptome.
# - Correcting for the **number of raw counts** per cell.
# - Adjusting for the **percentage of mitochondrial reads** present.
#
# In Scanpy, this data correction can be performed using simple linear regression against a cell cycle score, allowing for a clearer analysis of the biological signals.
#

# %%
# suggestion: start with 2000 or 3000 highly variable genes
sc.pp.highly_variable_genes(adata, n_top_genes=3000)

# %%
adata = adata[:, adata.var["highly_variable"]].copy() # actually do the filtering

# %% [markdown]
# Use scanpy's `regress_out` function to remove the effect of the cell cycle `phase` metadata from the downstream analyses steps.

# %%
sc.pp.regress_out(adata, 'phase')

# %% [markdown]
# ### Scaling
#
# Next, we will perform **scaling**, which is a linear transformation and a standard pre-processing step before applying dimensional reduction techniques like **PCA** (Principal Component Analysis). The **sc.pp.scale** function does the following:
#
# **Scaling Process**
#
# - **Mean Adjustment**: It shifts the expression of each gene so that the mean expression across cells is **0**.
# - **Variance Scaling**: It scales the expression of each gene so that the variance across cells is **1**.
#
# This scaling step ensures that all genes carry equal weight in downstream analyses, preventing highly expressed genes from dominating the results.
#
# **Output of the Scaling Function**
#
# After scaling, the results are stored in the updated count matrix located at **adata.X**. Additionally, the original means and standard deviations for each gene are saved as metadata variables in **adata.var["mean"]** and **adata.var["std"]**. This information can be useful for understanding the characteristics of the scaled data.

# %%
sc.pp.scale(adata)

# %%
adata.X.mean(axis=0)

# %%
adata.X.std(axis=0)

# %%
import anndata
anndata.settings.allow_write_nullable_strings = True
adata.write_h5ad("011_pbmc_analysis_tutorial.h5ad")

# %%
