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
import anndata as ann

# %%
adata = sc.read_h5ad("02_pbmc_analysis_tutorial.h5ad")

# %%
adata

# %% [markdown]
# Before you begin the marker gene analysis and cell type annotation, follow these steps:
#
# 1. **Restore the Raw Data**: Ensure you revert back to the original version of your data.
# 2. **Add Annotations**: Include any necessary annotations to the dataset for clarity and context.
# 3. **Normalize Counts**: Standardize the count data to ensure accurate analysis.
#

# %%
adata_raw = sc.read_h5ad("01_pbmc_analysis_tutorial.h5ad") # raw data before selecting highly variable genes
shared_bcs = list(set(adata.obs.index) & set(adata_raw.obs.index))
adata_raw = adata_raw[shared_bcs].copy()
adata = adata[shared_bcs].copy()
adata_raw_norm = adata_raw.copy()
sc.pp.normalize_total(adata_raw_norm, target_sum=None)
sc.pp.log1p(adata_raw_norm)

# %%
adata_raw_norm.obs["leiden"] = adata.obs["leiden_res1"]
adata_raw_norm.obsm["X_pca"] = adata.obsm["X_pca"]
adata_raw_norm.obsm["X_pcahm"] = adata.obsm["X_pcahm"]
adata_raw_norm.obsm["X_umap"] = adata.obsm["X_umap"]
adata_raw_norm.obsp["connectivities"] = adata.obsp["connectivities"]
adata_raw_norm.obsp["distances"] = adata.obsp["distances"]
adata_raw_norm.uns["neighbors"] = adata.uns["neighbors"]

# %% [markdown]
# To find marker genes using the Leiden clustering method in Scanpy, follow these steps:
#
# 1. **Identify Marker Genes**: Use `sc.tl.rank_genes_groups()` to find marker genes for each cluster.
# 2. **View Results**: Utilize `sc.pl.rank_genes_groups()` to visualize the identified marker genes.
#

# %%
sc.tl.rank_genes_groups(
    adata_raw_norm, use_raw=False, groupby="leiden", method="wilcoxon", key_added="dea_leiden"
)

# %%
adata_raw_norm.uns["dea_leiden"].keys()

# %%
marker_genes = pd.DataFrame(adata_raw_norm.uns["dea_leiden"]["names"])
marker_genes.columns = ["Cluster" + str(x) for x in range(0, len(adata_raw_norm.obs["leiden"].unique()))]
marker_genes.head()

# %%
marker_genes_pvals = pd.DataFrame(adata_raw_norm.uns["dea_leiden"]["logfoldchanges"])
marker_genes_pvals.columns = ["Cluster" + str(x) for x in range(0, len(adata_raw_norm.obs["leiden"].unique()))]
marker_genes_pvals.head()

# %%
sc.set_figure_params(dpi=50, facecolor='white')
sc.pl.rank_genes_groups_dotplot(
    adata_raw_norm, groupby="leiden", standard_scale="var", n_genes=5, key="dea_leiden"
)

# %% [markdown]
# As one can see above, a lot of the differentially expressed genes are highly expressed in multiple clusters. We can filter the differentially expressed genes to select for more cluster-specific differentially expressed genes:

# %%
adata_raw_norm.uns.keys()

# %%
sc.tl.filter_rank_genes_groups(
    adata_raw_norm,
    min_in_group_fraction=0.2,
    max_out_group_fraction=0.2,
    key="dea_leiden",
    key_added="dea_leiden_filtered",
    use_raw=False
)

# %%
sc.pl.rank_genes_groups_dotplot(
    adata_raw_norm, groupby="leiden", standard_scale="var", n_genes=5, key="dea_leiden_filtered"
)

# %% [markdown]
# To visualize marker genes on UMAP or t-SNE representations and identify specific gene markers for each cluster, follow these steps:
#
# 1. **Select Clusters**: Identify 3-4 marker genes that are specific to distinct clusters.
# 2. **Visualize Marker Genes**:
#    - Use `sc.pl.umap()` or `sc.pl.tsne()` from Scanpy to create visualizations displaying the expression levels of the selected marker genes.
# 3. **Analyze Cluster Specificity**:
#    - Check if any clusters do not have unique marker genes.
#    - Investigate groups that contain markers specific to only a portion of the cluster.
# 4. **Evaluate Uniformity**: Ensure that the marker genes are uniformly expressed throughout the UMAP space for each cluster. If a gene is not consistently represented, it may indicate that the cluster contains multiple sub-clusters.

# %%
sc.pl.umap(
    adata,
    color=["CD74", "SNCA", "CA2", "HBA2", "CST3", "CD37", "IL32", "leiden_res0_5"],
    vmax="p99",
    legend_loc="on data",
    frameon=False,
    cmap="coolwarm",
)

# %%
sc.pl.tsne(
    adata,
    color=["CD74", "SNCA", "CA2", "HBA2", "CST3", "CD37", "IL32", "leiden_res0_5"],
    vmax="p99",
    legend_loc="on data",
    frameon=False,
    cmap="coolwarm",
)

# %% [markdown]
# After finalizing the parameters for dimensionality reduction and clustering, one can begin annotating the clusters with cell types. This step can be quite challenging! Here’s how to approach it:
#
# 1. **Research Strong Marker Genes**: If you are unfamiliar with the marker genes of a specific cluster, start by searching for a well-known marker gene online. Understanding its biological function will provide valuable insights.
# 2. **Utilize Annotation Tools**:
#    - **EnrichR**: This web tool allows you to explore gene set enrichment and can help identify related pathways and functions.
#      - Visit: [EnrichR](https://maayanlab.cloud/Enrichr/)
#    - **GSEAPy**: This Python package offers functionalities for gene set enrichment analysis and can also aid in your annotations.
#      - Check out their documentation for examples: [GSEAPy Documentation](https://gseapy.readthedocs.io/en/latest/gseapy_example.html#2.-Enrichr-Example)

# %% [markdown]
# ### Automated cell type annotation
#
# The methods described here are focused on **automated data annotation**, in contrast to manual annotation techniques. Unlike the previously discussed methods that rely on manual input, these automated approaches utilize predefined markers or are trained on extensive single-cell RNA sequencing (scRNA-seq) datasets. 
#
# It's important to keep in mind that the quality of automated annotations can vary significantly. Understanding these differences in methodology can help you select the most appropriate approach for your analysis.
#
# The quality of automated data annotation depends on several key factors:
#
# 1. **Classifier Choice**: Different types of classifiers can yield similar performance levels. Interestingly, neural networks do not always outperform simpler models, such as linear classifiers.
#    
# 2. **Training Data Quality**: The reliability of annotations is closely tied to the quality of the training data. If the training data is poorly annotated or contains noise, it can significantly affect the classifier's performance.
#
# 3. **Data Similarity**: The similarity between your dataset and the training data of the classifier is crucial. Cross-dataset models often provide more accurate annotations. For example, **CellTypist**, which is trained on diverse lung datasets, is likely to perform well when applied to new lung data.
#
# While classifiers may have limitations, they offer advantages such as rapid annotation, the ability to leverage findings from previous studies, and promoting standardized terminology. It is essential to include robust uncertainty measures to evaluate the reliability of the annotations.
#
# Many classification methods depend on a limited number of genes, typically one to ten marker genes per cell type. In contrast, some classifiers utilize a broader range of genes, often including thousands. These classifiers are usually trained on previously annotated datasets or atlases. Notable examples include **CellTypist** (Conde et al., 2022) and **Clustifyr** (Fu et al., 2020).
#
# Next, let's explore **CellTypist** for our data. According to the CellTypist tutorial, we should prepare our data by normalizing counts to **10,000 counts per cell**, followed by applying a log1p transformation. Therefore, we need to re-normalize our data using a more classical approach of “Counts per ten-thousand” instead of the logarithmic shift.

# %%
import re
import celltypist
from celltypist import models

# %%
adata_celltypist = adata_raw.copy()  # make a copy of our adata
sc.pp.normalize_per_cell(
    adata_celltypist, counts_per_cell_after=10000.0
)  # normalize to 10,000 counts per cell
sc.pp.log1p(adata_celltypist)  # log-transform
# make .X dense instead of sparse, for compatibility with celltypist:
adata_celltypist.X = adata_celltypist.X

# %% [markdown]
# The **CellTypist** method provides a selection of models that you can directly download using Python with the command `models.download_models(force_update=True)`. It is essential to choose a model that aligns with your biological context. However, if a suitable pre-trained model is not available for your specific context, manual annotations may be your only option.
#
# For the dataset we are currently working with, there are two models that might be particularly relevant. Let's download both models and evaluate each one for classification.

# %%
models.download_models(
    force_update=True, model=["Immune_All_Low.pkl", "Immune_All_High.pkl"]
)

# %%
model_low = models.Model.load(model="Immune_All_Low.pkl")
model_high = models.Model.load(model="Immune_All_High.pkl")

# %% [markdown]
# For each of these, we can see which cell types it includes to see if bone marrow cell types are included:

# %%
# We can print all the cell types covererd by the model
model_low.cell_types

# %%
# We can print all the cell types covererd by the model
model_high.cell_types

# %% [markdown]
# The **model_high** appears to contain fewer cell types, making it suitable for obtaining broader cell type categories. Let’s use this model to predict cell types by using the `celltypist.annotate` function. Set the parameter `majority_voting=True` to ensure that predictions reflect the most common classification among the annotations. Save the results in a variable called **predictions_high**.
#
# Here’s how you can implement this:
#
# ```python
# predictions_high = celltypist.annotate(your_data, model='model_high', majority_voting=True)

# %%
predictions_high = celltypist.annotate(adata_celltypist, model=model_high, majority_voting=True)

# %%
predictions_high_adata = predictions_high.to_adata()
predictions_high_adata.obs[['majority_voting', 'conf_score']]

# %%
adata_raw_norm.obs["celltypist_annotations_high"] = predictions_high_adata.obs["majority_voting"]
adata_raw_norm.obs["celltypist_conf_score_high"] = predictions_high_adata.obs["conf_score"]

# %% [markdown]
# Now do the same (`celltypist.annotate`) for the finer-grained annotations. Save the result to a variable called `predictions_low`.

# %%
predictions_low = celltypist.annotate(adata_celltypist, model=model_low, majority_voting=True)

# %%
predictions_low_adata = predictions_low.to_adata()
predictions_low_adata.obs[['majority_voting', 'conf_score']]

# %%
adata_raw_norm.obs["celltypist_annotations_low"] = predictions_low_adata.obs["majority_voting"]
adata_raw_norm.obs["celltypist_conf_score_low"] = predictions_low_adata.obs["conf_score"]

# %% [markdown]
# CellTypist annotations can then be visualized on the UMAP embedding:

# %%
sc.settings.set_figure_params(dpi=80, facecolor='white')
sc.pl.umap(
    adata_raw_norm,
    color=["celltypist_annotations_low", "celltypist_annotations_high"],
    frameon=False,
    sort_order=False,
    wspace=1.2,
)

# %% [markdown]
# Also, each cell gets a prediction score:

# %%
sc.pl.umap(
    adata_raw_norm,
    color=["celltypist_conf_score_low", "celltypist_conf_score_high"],
    frameon=False,
    sort_order=False,
    wspace=1,
)

# %% [markdown]
# One way of getting a feeling for the quality of these annotations is by looking if the observed cell type similarities correspond to our expectations:

# %%
sc.pl.dendrogram(adata_raw_norm, groupby="celltypist_annotations_low")

# %%
sc.pl.dendrogram(adata_raw_norm, groupby="celltypist_annotations_high")

# %% [markdown]
# To identify marker genes for each annotated cell type from **celltypist_annotations_high**, follow these steps:
#
# 1. **Use sc.tl.rank_genes_groups**: Apply the `sc.tl.rank_genes_groups` function to determine the marker genes for each annotated cell type. Make sure to group the results by the annotated cell type. 
#    
# 2. **Convert Results to a Pandas DataFrame**: After obtaining the results, convert them into a pandas DataFrame for easier manipulation and analysis.
#
# Here is an example of how you can implement this:
#
# ```python
# # Rank genes by annotated cell type
# sc.tl.rank_genes_groups(your_data, groupby='celltypist_annotations_high', method='wilcoxon', key_added="dea_celltype")
#
# # Convert results into a pandas DataFrame
# marker_genes = pd.DataFrame(adata_raw_norm.uns["dea_celltype"]["names"])
#

# %%
sc.tl.rank_genes_groups(adata_raw_norm, use_raw=False, 
      groupby="celltypist_annotations_high", method="wilcoxon", key_added="dea_celltype")

marker_genes = pd.DataFrame(adata_raw_norm.uns["dea_celltype"]["names"])
marker_genes.columns = sorted(list(adata_raw_norm.obs["celltypist_annotations_high"].unique()))
marker_genes.head()

# %% [markdown]
# ### Another way to annotate: with label transfer from a reference dataset
#
# In addition to automated label transfer methods that utilize machine learning, **cell type labels** acquired (either automatically or manually) from a reference dataset can be transferred to a new, unannotated dataset using the `sc.tl.ingest` function.
#
# The `ingest` function assumes you have an annotated reference dataset that captures the biological variability of interest. The rationale is to fit a model on the reference data and use it to project onto the new data. Currently, this model combines PCA with a neighbor lookup search tree, using UMAP's implementation. Similar PCA-based integrations have been previously employed.
#
# Key features of the ingest method include:
#
# - **Simplicity and Speed**: The workflow is straightforward and quick.
# - **Data Matrix Invariance**: The original data matrix remains unchanged, unlike many integration methods.
# - **Label Mapping**: The function resolves label mapping issues while maintaining an embedding that can retain desired properties like specific clusters or trajectories.
#
# This asymmetric dataset integration transfers annotations from an annotated reference dataset (`adata_ref`) into an unannotated dataset (`adata`), distinguishing it from symmetric methods like CCA (e.g., used in Seurat).
#
# To evaluate the role of the `ingest` function, we will use **CellTypist** to annotate cells from one sample: **PBMMC_1**. We will then transfer the labels to another sample: **PBMMC_3**.

# %%
# Reference dataset
sample1_adata = adata_raw_norm[adata_raw_norm.obs["sample"]=="PBMMC_1"].copy()

# Unlabeled dataset to transfer cell type labels to
sample3_adata = adata_raw_norm[adata_raw_norm.obs["sample"]=="PBMMC_3"].copy()

# %% [markdown]
# In order for `ingest` to transfer the labels, we need to first remove the labels obtained with celltypist from our `sample3_adata` object. In the meantime, we can store them in a variable `old_annotations_sample3`.

# %%
old_annotations_sample3 = np.array(sample3_adata.obs["celltypist_annotations_high"])
del sample3_adata.obs["celltypist_annotations_high"]

# %% [markdown]
# We need to quickly repeat the analysis steps we have previously performed before, but this time on the two samples (PBMMC_1; i.e. `sample1_adata` and PBMMC_3; i.e. `sample3_adata`) independently:

# %%
sc.pp.highly_variable_genes(sample1_adata, subset=True, n_top_genes=3000)
sc.pp.pca(sample1_adata)
sc.pp.neighbors(sample1_adata)
sc.tl.umap(sample1_adata)

sc.pp.highly_variable_genes(sample3_adata, subset=True, n_top_genes=3000)
sc.pp.pca(sample3_adata)
sc.pp.neighbors(sample3_adata)
sc.tl.umap(sample3_adata)

# %%
sc.pl.umap(sample1_adata, color="celltypist_annotations_high")

# %%
sc.pl.umap(sample3_adata)

# %% [markdown]
# To use `sc.tl.ingest`, the datasets need to be defined on the same variables.

# %%
var_names = sample1_adata.var_names.intersection(sample3_adata.var_names)
sample1_adata = sample1_adata[:, var_names]
sample3_adata = sample3_adata[:, var_names]

# %% [markdown]
# We can finally map labels and embeddings from `sample1_adata` (our reference) to `sample3_adata` (our unannotated new dataset) based on a chosen representation.

# %% [markdown]
# Run the `sc.tl.ingest` command, with `sample3_adata` as your unlabeled dataset and `sample1_adata` as your reference dataset. Transfer the label `celltypist_annotations_high` using the `pca` as the embedding method.

# %%
sc.tl.ingest(adata=sample3_adata, 
             adata_ref=sample1_adata, 
             obs="celltypist_annotations_high",
             embedding_method='pca')

# %% [markdown]
# Finally, we want to rename the labels obtained for `sample3_adata` from `celltypist` and `ingest`, and compare them to each other on the UMAP space:

# %%
sample3_adata.obs["celltypist_labels"] = old_annotations_sample3
sample3_adata.obs["ingest_labels"] = sample3_adata.obs["celltypist_annotations_high"]

# %%
sc.pl.umap(sample3_adata, color=['celltypist_labels', 'ingest_labels'], wspace=0.50)

# %% [markdown]
# By comparing the **ingest_labels** annotation with the **celltypist_labels**, we can conclude that the data has been reasonably well mapped. This indicates that the `ingest` function has successfully transferred the annotations from the reference dataset, aligning them appropriately with the new, unannotated dataset.

# %%
