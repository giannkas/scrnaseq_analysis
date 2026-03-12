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
# - Load single cell data into Python.
# - Explain the basic structure of a AnnData object and extract count data and metadata.
# - Calculate and visualize quality measures based on:
#   - mitochondrial genes
#   - ribosomal genes
#   - hemoglobin genes
#   - relative gene expression
# - Interpret the above quality measures per cell.
# - Perform cell filtering based on user-selected quality thresholds.

# %% [markdown]
# ### Data exploration analysis

# %%
import scanpy as sc

# %%
import pandas as pd # for handling data frames (i.e. data tables)
import numpy as np # for handling numbers, arrays, and matrices
import matplotlib.pyplot as plt # plotting package

# %%
sample_info = pd.read_csv('course_data/sample_info_course.csv')

# %%
sample_info

# %%
datadirs = {}
for sample_name in sample_info["SampleName"]:
    if "PBMMC" in sample_name:
        datadirs[sample_name] = "course_data/count_matrices/" + sample_name + "/outs/filtered_feature_bc_matrix"

# %%
datadirs

# %%
adatas = []
for sample in datadirs.keys():
    print("Loading: ", sample)
    curr_adata = sc.read_10x_mtx(datadirs[sample]) # load file into an AnnData object
    curr_adata.obs["sample"] = sample
    curr_adata.X = curr_adata.X.toarray()
    adatas.append(curr_adata)
    
adata = sc.concat(adatas) # combine all samples into a single AnnData object
adata.obs_names_make_unique() # make sure each cell barcode has a unique identifier

# %%
adata

# %%
adata.n_obs # number of cells

# %%
adata.n_vars # number of genes

# %%
adata.X

# %%
adata.obs

# %%
adata.var

# %%
# determine the number of cells that were collected for each of the six samples
adata.obs["sample"].value_counts()

# %% [markdown]
# ### Quality Control
# Before analyzing the scRNA-seq gene expression data, we should ensure that all cellular barcode data corresponds to viable cells. Cell QC is commonly performed based on three QC covariates: 
# - **Library size:** the number of counts per barcode (count depth).
# - **Detected genes:** the number of genes per barcode.
# - **Mitochondrial counts:** the fraction of counts from mitochondrial genes per barcode.

# %% [markdown]
# **Library size:** Consider the total number of counts (UMIs) detected per cell. Cells with few counts are likely to have been broken or failed to capture a cell, and should thus be removed. Cells with many counts above the average for a sample are likely to be doublets, or two cells encapsulated in the gel bead during the protocol.

# %%
n_counts_array = adata.X.sum(axis=1) # axis=1 to sum over genes, axis=0 to sum over cells
adata.obs['n_counts'] = n_counts_array

# %%
plt.hist(adata.obs['n_counts'], bins=100)
plt.xlabel("Number of UMIs")
plt.ylabel("Number of cells")
plt.axvline(2000, c="r") # choose a lower cutoff for total UMIs
plt.axvline(12500, c="r") # choose a upper cutoff for total UMIs
plt.xlim(0, 20000)
plt.show()

# %% [markdown]
# <br/>
# Visualize a histogram of the distribution of total genes expressed per cell in the dataset.
# <br/><br/>

# %%
np.sum(adata.X > 0, 1)

# %%
np.sum(adata.X, 1)

# %%
adata.X.sum(axis=1)

# %%
expressed_genes = np.sum(adata.X > 0, 1)
adata.obs['n_genes'] = expressed_genes

plt.hist(adata.obs['n_genes'], bins=100)
plt.axvline(500, c="r") # choose a lower cutoff for number of detected genes
plt.axvline(4000, c="r") # choose a upper cutoff for number of detected genes
plt.xlabel("Number of Genes")
plt.ylabel("Number of Cells")
plt.show()

# %% [markdown]
# **Filtering Cells Based on Gene Expression**
#
# When analyzing our data, it's important to filter out cells that show high levels of specific classes of genes, including mitochondrial, ribosomal, and hemoglobin genes. Each of these gene classes has unique implications for cell health and analysis:
#
# - **Mitochondrial Genes**:
# are crucial for energy production within cells. When a cell membrane is damaged, it tends to lose free RNA more rapidly than mitochondrial RNA, which is protected within the mitochondrion. Therefore, a high proportion of mitochondrial gene expression can indicate that cells are damaged (Lun et al., 2016).
#
# - **Ribosomal Genes**:
# are responsible for coding ribosomal proteins, but they are distinct from ribosomal RNA (rRNA). While the presence of ribosomal mRNA does not usually indicate specific problems, examining their relative abundance can provide valuable biological insights (e.g., Caron et al., 2020).
#
# - **Hemoglobin Genes**:
# produce transcripts that are abundant in red blood cells (erythrocytes). Depending on your research focus, it's possible to encounter so-called "contamination" from erythrocytes in your samples. Thus, filtering for these genes may be beneficial to ensure the accuracy of your analysis.
#
# To understand the relative expression levels of mitochondrial, ribosomal, and hemoglobin genes in our dataset, we can calculate their expression as relative counts for each cell. This can be accomplished by selecting genes based on specific naming patterns. For example, the pattern `^MT-` (regex) matches all gene names that begin with "MT," which corresponds to mitochondrial genes.

# %%
# mitochondrial genes
adata.var["mt"] = adata.var_names.str.startswith("MT-")

# ribosomal genes
adata.var["ribo"] = adata.var_names.str.startswith(("RPS", "RPL"))

# hemoglobin genes.
adata.var["hb"] = adata.var_names.str.contains(("^HB[^(P)]"))

# %%
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=[20])

# %%
adata

# %%
adata.obs

# %%
adata.var["mt"].value_counts()

# %%
adata.var["ribo"].value_counts()

# %%
adata.var["hb"].value_counts()

# %%
# Violin plots for all samples together
sc.pl.violin(adata, ["pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"])

# %%
# Violin plots for each sample separately
sc.pl.violin(adata, ["pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"], groupby="sample")

# %% [markdown]
# PBMMC-2 looks quite different from the two others, it has a group of cells with very low ribosomal counts (middle) and one with very high globin counts (right). These two percentages are probably negatively correlated? Let’s have a look, by plotting the two percentages against each other:

# %%
sc.pl.scatter(adata, x="pct_counts_hb", y="pct_counts_ribo", color='sample')

# %% [markdown]
# There is a negativate correlation since red blood cells (erythrocytes) have a high abundance of hemoglobin transcripts and low abundance of ribosomal transcripts. These are most likely erythroid cells, i.e. the precursor cells for erythrocytes in the bone marrow. Let's now check the relative expression of genes in the dataset, e.g. the ones that are most highly expressed. This could be useful to remove highly expressed genes that might point to a technical cause. 

# %%
sc.pl.highest_expr_genes(adata, n_top=20)

# %% [markdown]
# **Doublet detection**
# <br/>
# Doublets mean two cells that were encapsulated with the same gel bead, obtaining the same cell barcode. We can use DoubletDetection for that purpose.

# %%
import doubletdetection

# %%
clf = doubletdetection.BoostClassifier()

# %%
# raw_counts is a cells by genes count matrix
labels = clf.fit(adata.X).predict()

# higher means more likely to be doublet
scores = clf.doublet_score()

# %%
labels

# %%
adata.obs["is_doublet"] = labels

# %%
adata.obs["is_doublet"].value_counts()

# %% [markdown]
# When performing doublet detection in our analysis, we use a variable called **labels** to store the results. Each entry in this variable corresponds to a specific cell. 
#
# Understanding the Labels
# - If `labels[i] == 0`, this indicates that the cell at position **i** is **not a doublet**.
# - Conversely, if `labels[i] == 1`, it indicates that the cell at position **i** **is a doublet**.
#
# This labeling system helps us quickly identify which cells are single cells and which are doublets, allowing for more accurate data interpretation.

# %%
adata = adata[adata.obs["is_doublet"]==0].copy()

# %%
adata

# %% [markdown]
# **Cell filtering**
#
# After you have defined your quality control (QC) filtering criteria, the next step is to implement the filtering process! You have two main options for performing this filtering:
#
# **Filtering Options**
# 1. **Manual QC Thresholds**: Use the specific QC thresholds you selected earlier to filter your data.
# 2. **Automated QC Thresholds**: Employ automated thresholds based on quality control metrics provided by Scanpy.
#
# The choice between these two methods depends on your preferences and the specific needs of your analysis. Currently, the quality control steps lack significant automation, although efforts are underway within the single-cell community to develop more unbiased QC approaches.
#
# **Recommendation**
# The recommendation is manually selecting your filtering thresholds based on the visualizations generated earlier. These plots can serve as valuable guides in making informed decisions about your filtering criteria.

# %%
sc.pp.filter_cells(adata, min_counts=2000) # apply threshold from above to actually do the filtering
sc.pp.filter_cells(adata, max_counts=12500) # apply threshold from above to actually do the filtering

# %%
sc.pp.filter_cells(adata, min_genes=500) # apply threshold from above to actually do the filtering
sc.pp.filter_cells(adata, max_genes=4000) # apply threshold from above to actually do the filtering

# %%
adata = adata[adata.obs['pct_counts_mt'] <= 8, :].copy() # apply threshold from above to actually do the filtering
# the authors of the original study used 8% as their threshold here.

# %%
adata

# %% [markdown]
# In addition to filtering cells, it's also important to consider filtering out genes that are not detected in your dataset. To accomplish this, you can use the function **sc.pp.filter_genes**. **Use the `filter_genes` Function**: This function allows you to specify a threshold for gene detection. In this case, we want to filter out genes expressed in **fewer than 1%** of your total cells (`n_cells`).
#

# %%
n_cells = adata.n_obs
sc.pp.filter_genes(adata, min_cells=int(n_cells*0.01)) # specify min cells equal to 1% of your total cell count

# %%
adata

# %%
adata.obs

# %%
print(adata.obs.dtypes)
print(type(adata.obs.index))

# %%
type(adata.obs.index)

# %%
import anndata
anndata.settings.allow_write_nullable_strings = True

# %%
type(adata.obs.index)

# %%
adata.write_h5ad("01_pbmc_analysis_tutorial.h5ad")

# %%
