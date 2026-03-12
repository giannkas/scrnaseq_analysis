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
# # Gene regulatory analysis with pySCENIC

# %% [markdown]
# Once **single-cell genomics data** has been processed, you can explore crucial relationships between observed features within the context of the genome. In our cells, the activation of genes is orchestrated in the nucleus by the RNA transcriptional machinery, which activates local elements (promoters) or distal elements (enhancers) to regulate the amount of RNA produced by each gene.
#
# A **Gene Regulatory Network (GRN)** is conceptually represented as a graph that illustrates how certain genes, known as **Transcription Factors (TFs)**, directly control the transcription rates of their target genes through **cis-regulation**. Meanwhile, these activated target genes can also regulate other downstream target genes, known as **trans-regulation**. 
#
# Computational methods for inferring GRNs analyze the co-variation between gene expression and chromatin accessibility features. By doing this, they identify modules of genes that can be concurrently associated with a few specific TFs. A collection of genes regulated by the activity of the same TF is termed a **regulon**.
#
# In addition to examining co-variation, several methods enhance GRN inference using prior knowledge, such as the genomic binding locations of TFs or previously documented TF-target gene relationships. This background information helps define gene-gene connections that strengthen the inference of GRNs based on supportive evidence.
#
# The goal of this exercise is to demonstrate how to infer information about gene regulatory networks using only transcriptomic data. By pairing the expression of TFs with co-expressed genes, we can predict which genes are likely activated by a particular TF in a specific cell population.

# %%
# import dependencies
import os
import numpy as np
import pandas as pd
import scanpy as sc
import loompy as lp
import pyscenic

import seaborn as sns
import matplotlib.pyplot as plt
import glob

# %%
# load dataset
adata = sc.read_10x_h5("course_data/pbmc_10k_v3_filtered_feature_bc_matrix.h5")
adata.var_names_make_unique() 

# %%
nCountsPerGene = np.sum(adata.X, axis=0)
nCellsPerGene = np.sum(adata.X>0, axis=0)
# principal component analysis
sc.tl.pca(adata, svd_solver='arpack')
sc.pl.pca_variance_ratio(adata, log=True)
# Show info
print("Number of counts (in the dataset units) per gene:", nCountsPerGene.min(), " - " ,nCountsPerGene.max())
print("Number of cells in which each gene is detected:", nCellsPerGene.min(), " - " ,nCellsPerGene.max())

# %%
nCells=adata.X.shape[0]

# pySCENIC thresholds
minCountsPerGene=3*.01*nCells # 3 counts in 1% of cells
print("minCountsPerGene: ", minCountsPerGene)

minSamples=.01*nCells # 1% of cells
print("minSamples: ", minSamples)

# %%
# simply compute the number of genes per cell (computers 'n_genes' column)
sc.pp.filter_cells(adata, min_genes=0)
# mito and genes/counts cuts
mito_genes = adata.var_names.str.startswith('MT-')
# for each cell compute fraction of counts in mito genes vs. all genes
adata.obs['percent_mito'] = np.sum(
    adata[:, mito_genes].X, axis=1).A1 / np.sum(adata.X, axis=1).A1
# add the total counts per cell as observations-annotation to adata
adata.obs['n_counts'] = adata.X.sum(axis=1).A1

# %%
# initial cuts
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# %%
adata = adata[adata.obs['n_genes'] < 4000, :]
adata = adata[adata.obs['percent_mito'] < 0.15, :]

# %%
# save a copy of the raw data
adata.raw = adata

# Total-count normalize (library-size correct) to 10,000 reads/cell
sc.pp.normalize_per_cell(adata, counts_per_cell_after=1e4)

# log transform the data.
sc.pp.log1p(adata)

# identify highly variable genes.
sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
sc.pl.highly_variable_genes(adata)

# keep only highly variable genes:
adata = adata[:, adata.var['highly_variable']]

# regress out total counts per cell and the percentage of mitochondrial genes expressed
sc.pp.regress_out(adata, ['n_counts', 'percent_mito'] ) #, n_jobs=args.threads)

# scale each gene to unit variance, clip values exceeding SD 10.
sc.pp.scale(adata, max_value=10)

# %%
# principal component analysis
sc.tl.pca(adata, svd_solver='arpack')
sc.pl.pca_variance_ratio(adata, log=True)

# %%
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.umap(adata)

# %%
sc.tl.leiden(adata,resolution=0.4,flavor="igraph", n_iterations=2, directed=False)
sc.pl.umap(adata, color=['leiden'] )

# %%
sc.tl.rank_genes_groups(adata, 'leiden', method='t-test')
sc.pl.rank_genes_groups(adata, n_genes=25, sharey=False)

# %% [markdown]
# ## Step 1: Gene regulatory network inference, and generation of co-expression modules

# %% [markdown]
# For GRN inference, we will use the **GRNBoost2** algorithm, implemented through the CLI version of **SCENIC**. This process can be executed on a **High-Performance Computing (HPC)** system.
#
# We'll work with the **counts matrix** extracted from the loom file created earlier. It is important to note that this matrix should not be log-transformed or undergo further processing prior to this step.
#
# **Output**: The result will be a list of adjacencies between each **Transcription Factor (TF)** and its target genes, saved in a file specified by `ADJACENCIES_FNAME`.

# %%
## this file has to be downloaded if not found
# !wget -nc https://raw.githubusercontent.com/aertslab/SCENICprotocol/master/example/allTFs_hg38.txt

# %%
f_tfs = "allTFs_hg38.txt"
f_loom_path_scenic = "pbmc10k_filtered_scenic.loom"

# %%
# create basic row and column attributes for the loom file:
row_attrs = {
    "Gene": np.array(adata.var_names) ,
}
col_attrs = {
    "CellID": np.array(adata.obs_names) ,
    "nGene": np.array( np.sum(adata.X.transpose()>0 , axis=0)).flatten() ,
    "nUMI": np.array( np.sum(adata.X.transpose() , axis=0)).flatten() ,
}
lp.create( f_loom_path_scenic, adata.X.transpose(), row_attrs, col_attrs)

# %%
# !pyscenic grn {f_loom_path_scenic} {f_tfs} -o adj.csv --num_workers 20

# %%
adjacencies = pd.read_csv("adj.csv", index_col=False)

# %% [markdown]
# To assess the results of the PySCENIC GRN step, visualize the distribution of importance scores associated with Transcription Factor (TF) and gene associations. This visualization will allow for a general inspection of the quantiles and thresholds obtained.
#
# 1. **Distribution Characteristics**: The importance scores typically follow a **unimodal distribution**, where:
#    - **Negative values** indicate less important TF-gene associations.
#    - **Positive values** indicate more important TF-gene associations.
#
# 2. **Identify Relevant Interactions**: Focus on the right tail of this distribution to identify the most significant interactions between TFs and potential target genes. These interactions are supported by gene expression values and the analyses conducted in PySCENIC.
#
# 3. **Visualize the Distribution**: You can create a histogram or density plot to effectively showcase this distribution, making it easier to interpret the significance of various scores.
#

# %%
adjacencies.head(10)

# %%
plt.hist(np.log10(adjacencies["importance"]), bins=50)
plt.xlim([-10, 10])

# %% [markdown]
# Target genes possess specific **DNA motifs** at their promoters, which can be utilized to link TFs to these target genes. 
#
# Next, we will refine this annotation by using an **annotation of TF associations** to **Transcription Start Sites (TSSs)**. This approach will enhance our understanding of how TFs regulate their target genes by providing more precise locations of TF binding.

# %% [markdown]
# ## Step 2-3: Regulon prediction aka cisTarget from CLI
# For this step the CLI version of SCENIC is used. This step can be deployed on an High Performance Computing system.
#
# Output: List of adjacencies between a TF and its targets stored in MOTIFS_FNAME.
#
# Download TSS annotations precalculated by Aerts’s lab:

# %%
# !wget -nc https://resources.aertslab.org/cistarget/databases/homo_sapiens/hg38/refseq_r80/mc9nr/gene_based/hg38__refseq-r80__10kb_up_and_down_tss.mc9nr.genes_vs_motifs.rankings.feather

# %%
# ranking databases
db_glob = "*feather"
db_names = " ".join(glob.glob(db_glob))

# %%
db_names

# %%
# !wget -nc https://resources.aertslab.org/cistarget/motif2tf/motifs-v9-nr.hgnc-m0.001-o0.0.tbl

# %%
# motif databases
motif_path = "motifs-v9-nr.hgnc-m0.001-o0.0.tbl"

# %%
# !pyscenic ctx adj.csv \
#     'hg38__refseq-r80__10kb_up_and_down_tss.mc9nr.genes_vs_motifs.rankings.feather' \
#     --annotations_fname "motifs-v9-nr.hgnc-m0.001-o0.0.tbl" \
#     --expression_mtx_fname "pbmc10k_filtered_scenic.loom" \
#     --output reg.csv \
#     --mask_dropouts \
#     --num_workers 3 > pyscenic_ctx_stdout.txt

# %% [markdown]
# To effectively explore the reported candidates, it’s advisable to follow this rule of thumb:
#
# - **Ranking by Relative Contribution**: Review the output based on the ranking of each candidate’s relative contribution. This will help highlight the most significant candidates.
#   
# - **Top-Quantile Thresholds**: Utilize visually defined top-quantile thresholds to enhance the signal-to-noise ratio. Focusing on these thresholds allows you to prioritize candidates that demonstrate substantial biological relevance.
#
# By applying these strategies, one can better identify and interpret the most promising candidates in the analysis.

# %%
import numpy as np

n_genes_detected_per_cell = np.sum(adata.X > 0, axis=1)
percentiles = pd.Series(n_genes_detected_per_cell.flatten()).quantile(
    [0.01, 0.05, 0.10, 0.50, 1]
)
print(percentiles)

# %% [markdown]
# The histogram below illustrates the distribution of genes detected per cell. This visualization aids in defining the **–auc_threshold** parameter for the next steps.
#
# - The **default parameter** for **–auc_threshold** is set to **0.05**. In the context of this plot, this threshold would yield the selection of **144 genes**, which will serve as a reference for each cell during AUCell calculations.
#   
# - It’s important to note that modifying this parameter will impact the estimation of the **AUC values** computed by AUCell. Therefore, careful consideration of the chosen threshold is essential for accurate results.

# %%
fig, ax = plt.subplots(1, 1, figsize=(8, 5), dpi=100)
sns.distplot(n_genes_detected_per_cell, norm_hist=False, kde=False, bins="fd")
for i, x in enumerate(percentiles):
    fig.gca().axvline(x=x, ymin=0, ymax=1, color="red")
    ax.text(
        x=x,
        y=ax.get_ylim()[1],
        s=f"{int(x)} ({percentiles.index.values[i]*100}%)",
        color="red",
        rotation=30,
        size="x-small",
        rotation_mode="anchor",
    )
ax.set_xlabel("# of genes")
ax.set_ylabel("# of cells")
fig.tight_layout()

# %% [markdown]
# In this step, we will utilize TFs to compute **Area Under the Curve (AUC)** scores. These scores summarize how effectively the observed gene expression in each cell can be associated with the regulation of target genes governed by the specified TFs.
#
# Using the matrix of cell x TF relationships and the calculated AUC scores, we can generate a **new embedding** that focuses solely on these TFs.

# %% [markdown]
# ## Step 4: Cellular enrichment (aka AUCell) from CLI
#
# It is crucial to ensure that most cells exhibit a substantial fraction of expressed or detected genes when calculating the AUC scores. The following histogram provides insight into the distribution of these genes and aids in selecting an appropriate threshold.
#
# In this plot, several thresholds are highlighted, with the number of selected genes indicated in **red text** and the corresponding percentile shown in parentheses.
#
# Using the default setting for the **–auc_threshold** of **0.05**, we observe that **1192 genes** are selected for ranking according to the distribution shown in the plot below.

# %%
# !pyscenic aucell "pbmc10k_filtered_scenic.loom" \
#     "reg.csv" \
#     --output "auc.csv" \
#     --num_workers 3 > "pyscenic_aucell_stdout.txt"

# %%
auc_df = pd.read_csv("auc.csv", index_col=0)

# %%
auc_df.head()

# %%
ad_auc_mtx = sc.AnnData(auc_df)
sc.pp.neighbors(ad_auc_mtx, n_neighbors=10, metric="correlation")
sc.tl.umap(ad_auc_mtx)

# %%
adata.obsm["X_umap_aucell"] = ad_auc_mtx.obsm["X_umap"]

# %%
sc.pl.embedding(adata, basis="X_umap_aucell", color="leiden", title="pySCENIC AUC UMAP")

# %%
sc.tl.leiden(ad_auc_mtx, resolution=0.2)
sc.pl.embedding(ad_auc_mtx, basis="X_umap", color='leiden')

# %%
sc.tl.rank_genes_groups(ad_auc_mtx, 'leiden', method='t-test')

# %%
marker_genes = pd.DataFrame(ad_auc_mtx.uns["rank_genes_groups"]["names"])
marker_genes.columns = ["Cluster" + str(x) for x in range(0, len(ad_auc_mtx.obs["leiden"].unique()))]
marker_genes.head()

# %%
sc.pl.embedding(ad_auc_mtx, basis="X_umap", color=['SPI1(+)',
                                                  'SPIB(+)', 'MEOX1(+)', 'TCF7L2(+)'], ncols=2)

# %%
regulon_df = pd.read_csv("reg.csv", index_col=0)

# %%
regulon_df.head()

# %%
regulon_df.shape

# %%
regulon_df.loc["SPIB"]

# %%
regulon_df.loc["SPIB"].iloc[0]["Enrichment.6"][:1000]

# %%
sc.pl.embedding(adata, basis="X_umap_aucell", use_raw=False,
                color=['FCGR2B', 'STX7', 'P2RY14', 'TMEM156'], ncols=2)

# %%
