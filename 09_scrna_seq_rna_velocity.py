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

# %% [markdown] id="e9d34fd5"
# # RNA velocity with scvelo

# %% [markdown] id="f405f307"
# **RNA velocity** is a method used to estimate the rate of change in gene expression within single-cell RNA sequencing (scRNA-seq) datasets. For **pseudotime trajectory inference**, it is essential to define a "root" cell that marks the starting point of the trajectory.
#
# In contrast, RNA velocity provides insight into the direction along which cells are evolving in gene expression space. It accomplishes this by analyzing the ratio of unspliced (intron-containing pre-mRNA) to spliced (exon-only mature mRNA) unique molecular identifiers (UMIs) within the dataset. This information helps in understanding dynamic changes in gene expression over time.

# %% id="1ba540e9"
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import scanpy as sc
import scvelo as scv

# %% [markdown] id="d3638966"
# First, we will load a dataset on pancreatic endocrinogenesis from a recent study.

# %% colab={"base_uri": "https://localhost:8080/", "height": 171, "referenced_widgets": ["2f5e12358d6b4035a1e44b1b8c2f0126", "9b34cddb88ed4a78ac52ccd26bc6715d", "c2d688f28fd04815b23fd50ccf5d3d0e", "3ab5c2e762ae47a4aa5eed209bcf2720", "6a34be0f3ade436f82d087bdf8c2700c", "5af5cf80303b470db5eb25da8e99900d", "23592245f9bd4cb582c6d3460a9db6c9", "2593e308680245e9a44f22d29d990db2", "c69577f3709f492e9ee39dad5796b19b", "38c87cd18a7b46d090bfc40c87ddd85f", "5a7fe0a113464430b75c48103a8dc858"]} id="ae78e251" outputId="ddc4f573-b9da-4aa9-9817-ed50f33e5ee9"
adata = scv.datasets.pancreas()
adata

# %% [markdown] id="bae60ea4"
# As indicated in the metadata, this dataset includes a **low-dimensional UMAP embedding** along with corresponding **cluster annotations**. This means that the cells have already been represented in a reduced dimensional space, facilitating easier visualization and analysis of their clustering.

# %% colab={"base_uri": "https://localhost:8080/", "height": 448} id="ee84064b" outputId="eeacf27e-a08a-457e-fa50-13572d07883a"
sc.pl.umap(adata, color='clusters')

# %% [markdown] id="1782fd9f"
# Since we will run RNA velocity on these data, we need to have both a spliced and unspliced count matrix.

# %% id="f60eb317"
spliced_counts_per_cell = adata.layers["spliced"].sum(1)
unspliced_counts_per_cell = adata.layers["unspliced"].sum(1)
mean_unspliced_fraction_of_total = (unspliced_counts_per_cell.mean() / (spliced_counts_per_cell.mean() + unspliced_counts_per_cell.mean())) * 100

# %% [markdown] id="782e3242"
# We can utilize **scvelo.pl.proportions** to calculate and visualize the proportions of spliced and unspliced counts in our dataset.
#
# - Depending on the protocol used, we typically observe that **10%-25%** of the detected molecules are unspliced, containing intronic sequences.
# - For **single-nuclei data**, the proportion of intronic reads is significantly higher, ranging from **60%-70%**.
#
# It is advisable to examine these variations at the cluster level to ensure consistency in splicing efficiency across different cell populations.

# %% colab={"base_uri": "https://localhost:8080/", "height": 253} id="fc4aedb3" outputId="544cb471-0ca7-4f69-f2be-08d4e508b2e7"
scv.pl.proportions(adata, groupby="clusters")

# %% [markdown] id="041ce763"
# In this analysis, we observe the expected variations in unspliced proportions. There are slightly lower unspliced proportions in **cycling ductal cells**. In contrast, we find higher proportions during **cell fate commitment** in **Ngn3-high** and **Pre-endocrine cells**, where many genes begin to be transcribed.

# %% [markdown] id="ada7133a"
# **Data preprocessing**
#
# Next, as part of our standard **scRNA-seq analysis pipeline**, we need to preprocess the data. This involves executing the following steps:exercises:
#
# - **Gene Filtering**: Apply a minimum count threshold per cell to filter out genes with insufficient counts.
# - **Normalization**: Adjust the counts to account for differences in sequencing depth.
# - **Log Transformation**: Transform the normalized counts to stabilize the variance.
#
# In **scvelo**, these preprocessing steps are combined into a single function called `scv.pp.filter_and_normalize`. We will execute this command below with the following parameters:
#
# - **min_shared_counts**: This specifies the minimum number of counts (both spliced and unspliced) required for all genes; any genes that do not meet this threshold will be filtered out.
#   
# - **n_top_genes**: Similar to `sc.pp.highly_variable_genes` in Scanpy, this parameter identifies the top variable genes and filters out the others.

# %% colab={"base_uri": "https://localhost:8080/"} id="9f1dcabf" outputId="b824bb72-50c7-4c12-c2de-245c69df8dad"
scv.pp.filter_and_normalize(adata, min_shared_counts=20)

# %% [markdown] id="f6809a69"
# These are the steps performed by `filter_and_normalize`

# %% colab={"base_uri": "https://localhost:8080/"} id="515beed1" outputId="5e57e541-7ffa-4159-f887-6a8c612729fc"
adata.X = adata.layers["spliced"] + adata.layers["unspliced"]
sc.pp.filter_genes(adata, min_counts=20)
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)

# %% [markdown] id="8026bedf"
# Compute a PCA and neighborhood graph.

# %% colab={"base_uri": "https://localhost:8080/"} id="7ffd0dc9" outputId="98a0a8cb-56f9-4baf-db6c-de7d8548add3"
sc.pp.pca(adata)
sc.pp.neighbors(adata, n_pcs=30, n_neighbors=30)

# %% [markdown] id="3dd8be49"
# Next, we need to compute the **first and second order moments** (means and uncentered variances) among the nearest neighbors in PCA space. This can be accomplished using the `scv.pp.moments` function.
#
# Calculating these moments is essential for understanding the relationships between cells in the PCA space and will aid in later analyses.

# %% colab={"base_uri": "https://localhost:8080/"} id="d6e2e034" outputId="7182a118-7e6d-4eda-c7ed-449eff0b5975"
scv.pp.moments(adata, n_pcs=None, n_neighbors=None)

# %% [markdown] id="a0b72a10"
# **Velocities** in gene expression space are vectors that represent both the direction and speed at which individual cells are moving. These velocities are derived by modeling the transcriptional dynamics of splicing kinetics, which can be performed either stochastically (the default method) or deterministically (by setting `mode='deterministic'`).
#
# For each gene, a **steady-state ratio** of pre-mature (unspliced) to mature (spliced) mRNA counts is fitted, reflecting a constant transcriptional state. The velocities are then calculated as the residuals from this ratio.
#
# - **Positive velocity** indicates that a gene is being up-regulated. This occurs when cells exhibit a higher abundance of unspliced mRNA for that gene than what would be expected in a steady state.
#   
# - **Negative velocity**, on the other hand, suggests that a gene is down-regulated.

# %% colab={"base_uri": "https://localhost:8080/"} id="1fd3220d" outputId="ee067ac2-1fd4-4625-c9fd-6300499d93ec"
scv.tl.velocity(adata)

# %% [markdown] id="sBovGzQRTL_-"
# Finally, the velocities can be projected onto any specified embedding (defined by the `basis`) and visualized in one of the following ways:
#
# - **Cellular Level**: Use `scv.pl.velocity_embedding` to visualize velocities at the individual cell level.
# - **Gridlines**: Use `scv.pl.velocity_embedding_grid` to represent velocities as gridlines across the embedding.
# - **Streamlines**: Use `scv.pl.velocity_embedding_stream` to illustrate velocities as streamlines.
#
# It is essential to note that this data already includes a pre-computed **UMAP embedding** and annotated clusters. When applying these methods to your own data, you can generate the UMAP embedding and clusters using `scv.tl.umap` and `scv.tl.leiden`, which serve as direct wrappers around the Scanpy functions.
#
# The most detailed resolution of the velocity vector field is achieved at the **single-cell level**, where each arrow represents the direction and speed of movement for an individual cell.

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000, "referenced_widgets": ["1537383ee8f04569967e9b4a4d12b911", "89cbb744d3c5453783c20c5b8aa798a0", "0ae82e214b0e4a56b4b2de6629ac29af", "e617dcee4663457caf2aa07ac3b7afad", "eaf5e56c585c4e41a067e1ac2e5664e7", "49acc5d431044ad982f34f5a10f79da7", "a6a5bac1103c435b971cab658f17e0c5", "bfff4423ef29496ab18e3166c2322b49", "d1412cbf190b4554ac23b3f6b9db907d", "b261220f95ce49d09c8bb25e426f3a74", "14830df950f04563a443d2235a5ca131"]} id="c8b2add2" outputId="780a75ed-2fe4-4c90-b4dc-660ee9ada485"
scv.tl.velocity_graph(adata)
scv.pl.velocity_embedding(adata, arrow_length=3, arrow_size=2, color='clusters')
scv.pl.velocity_embedding_stream(adata, basis='umap', color='clusters')

# %% [markdown] id="AA6_rCYITr3R"
# These plots provide valuable insights into cell state transitions. For instance, they highlight the early endocrine commitment of **Ngn3-cells** (depicted in yellow) and illustrate a distinct separation between near-terminal **α-cells** (in blue) and transient **β-cells** (in green).
#
# Additionally, the velocity vector field, when visualized as streamlines, offers detailed insights into the developmental processes. It effectively outlines the cycling population of **ductal cells** and **endocrine progenitors**. Moreover, it sheds light on critical cell states associated with lineage commitment, cell-cycle exit, and endocrine cell differentiation.

# %% [markdown] id="47HU0owRU9cv"
# ## Phase portraits and gene-wise velocity results
#
# RNA velocity is calculated for each gene using **scvelo**, and it is important not to confine the biological interpretations to the projected velocities alone. Instead, it is advisable to examine individual gene dynamics through **phase portraits**. This examination will enhance your understanding of how the inferred directions are supported by specific genes.
#
# Gene activity is primarily regulated by transcriptional mechanisms. When a gene undergoes transcriptional induction, there is an increase in the abundance of precursor unspliced mRNAs (newly transcribed). Conversely, when a gene is repressed or inactive, the levels of unspliced mRNAs decrease.
#
# Spliced mRNAs are generated from unspliced mRNAs and reflect similar trends, albeit with a time lag. In this context, time acts as a hidden or latent variable. Hence, the dynamics of gene expression must be inferred from the directly measured values: spliced and unspliced mRNAs, which are represented in the phase portrait.

# %% colab={"base_uri": "https://localhost:8080/", "height": 363} id="_ne2C_EtSy6O" outputId="28254efb-11d0-4c4a-aee4-7a14bef7fa86"
scv.pl.velocity(adata, ['Cpe',  'Gnao1', 'Ins2', 'Adk'], ncols=2)

# %% [markdown] id="o3U6XkLYVlm_"
# Cpe explains the directionality in the up-regulated Ngn3 (yellow) to Pre-endocrine (orange) to β-cells (green), while Adk explains the directionality in the down-regulated Ductal (dark green) to Ngn3 (yellow) to the remaining endocrine cells.

# %% [markdown] id="cOb6QzR1VpTs"
# We can also use `scv.pl.scatter` to visualize the phase portrait for a single gene, colored both by the cell clusters and the magnitude of the velocity:

# %% colab={"base_uri": "https://localhost:8080/", "height": 507} id="ZAC8wtUqVaVn" outputId="176b042f-7bef-4a2e-bcc5-7ae7f5625616"
scv.pl.scatter(adata, 'Cpe', color=['clusters', 'velocity'],
               add_outline='Ngn3 high EP, Pre-endocrine, Beta')

# %% [markdown] id="j1ucKJG6V5th"
# The black line corresponds to the estimated ‘steady-state’ ratio, i.e. the ratio of unspliced to spliced mRNA abundance which is in a constant transcriptional state. RNA velocity for a particular gene is determined as the residual, i.e. how much an observation deviates from that steady-state line.

# %% [markdown] id="DbNIWtccWXFy"
# To systematically identify genes that may help explain the resulting vector field and inferred lineages, we can assess which genes exhibit **cluster-specific differential velocity expression**. This involves identifying genes that show significantly higher or lower velocities compared to the remaining cell population.
#
# The **scv.tl.rank_velocity_genes** function performs a differential velocity t-test and generates a ranking of genes for each cluster. You can set thresholds (such as **min_corr**) to restrict the analysis to a specific selection of gene candidates.
#
# By identifying these genes, you can gain insights into the dynamics and regulatory mechanisms underlying the identified lineages.

# %% colab={"base_uri": "https://localhost:8080/", "height": 400} id="oAYY7xPwVuGd" outputId="f293f690-d7fc-4a61-c788-b00ea7de4064"
scv.tl.rank_velocity_genes(adata, groupby='clusters', min_corr=.3)

df = pd.DataFrame(adata.uns['rank_velocity_genes']['names'])
df.head()

# %% colab={"base_uri": "https://localhost:8080/", "height": 582} id="uhU9dS9aWa4h" outputId="45030d0c-f650-4e74-b2bd-63bdb1d5bc46"
kwargs = dict(frameon=False, size=10, linewidth=1.5,
              add_outline='Ngn3 high EP, Pre-endocrine, Beta')

scv.pl.scatter(adata, df['Ngn3 high EP'][:5], ylabel='Ngn3 high EP', **kwargs)
scv.pl.scatter(adata, df['Pre-endocrine'][:5], ylabel='Pre-endocrine', **kwargs)

# %% [markdown] id="CcCUVbQDYERA"
# ## Dynamical modeling of RNA velocity
#
# RNA velocity provides valuable insights into **the direction of gene expression changes**. By utilizing this approach, we can infer a trajectory of gene dynamics, which is essential for understanding cellular processes.
#
# ### How RNA Velocity Works
#
# One effective method to achieve this trajectory inference is by estimating the **full transcriptional dynamics**. This includes:
#
# - **Transcription Rate**: The speed at which RNA is produced from DNA.
# - **Splicing Rate**: The rate at which RNA molecules are processed and introns are removed.
# - **Degradation Rate**: The rate at which RNA molecules are broken down.
#
# Instead of relying on the **steady-state assumption** (which assumes that gene expression levels are constant), RNA velocity allows us to analyze changing dynamics. This becomes particularly beneficial when dealing with datasets that lack a cluster of cells representing a "steady-state."
#
# ### Dynamical Modeling with scvelo
#
# Dynamical modeling of RNA velocity using **scvelo** offers two main features:
#
# - **Estimation of Latent Time**: This helps in determining the timeline of cellular processes.
# - **Identification of Possible Driver Genes**: These genes may influence changes in gene expression.
#
# We run dynamical models to uncover the comprehensive transcriptional dynamics of **splicing kinetics**.
#
# ### The Modeling Process
#
# The solution operates within a **likelihood-based expectation-maximization framework**. This process involves:
#
# 1. Iteratively estimating the parameters that dictate the **reaction rates**.
# 2. Estimating **latent cell-specific variables**, such as:
#    - Transcriptional state
#    - Cell-internal latent time
#
# The ultimate goal is to understand the **unspliced/spliced phase trajectory** for each gene, offering insights into how gene expression evolves over time.
#
# ### Running the `scv.tl.recover_dynamics` Function
#
# The function `scv.tl.recover_dynamics` is utilized to recover the dynamics of gene velocity. This function can take approximately **5 minutes** to run.

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000, "referenced_widgets": ["8c1343be409349628b0be54ef90f7b4e", "42f15e4d743b41b8ad735d768cc44fcf", "ea93f92b98a34c5a90cf87b3d7eb11a5", "30e30596eb894ae3b9aeb34f451e0a6d", "8740639b326f49829105d830a99dcc34", "262a6ba4d69d4e31aa0dc85baf71ad67", "798b8fe47f69419fbb9fb9ed63b0ffeb", "c46a771b722744e7b3b6f30c04dcbb8f", "4a867f8830cd466dae1d85c3566ea4f2", "eb43901d939245ed9f1d23e2a9904743", "92813af4fd874ca29e63f29f329ea27a"]} id="xQBbJ8EFZBiH" outputId="6d668ce7-1b2d-464f-a343-72af18b9b54d"
scv.tl.recover_dynamics(adata)

# %% [markdown] id="q5EysU1WehPi"
# Before we proceed, it is essential to **estimate the RNA velocity** and compute the **velocity graph**. This involves specifying the "dynamical" mode, which allows us to capture the temporal dynamics of gene expression more accurately.

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000, "referenced_widgets": ["a0026254e8ca4b73a0103b7523155694", "2414dc027e7142cc97b669ce0bbceb7a", "f71b6552b3b0482ba53d9e8964d5bef9", "544d6af03e3049f2bc5ecf4526eefd06", "c7f9fb6f85f848c69a35e73edd8645d9", "5e8bd2dad15b43fe8b3720e8ed40b67a", "f5a776af41eb45229c7f8349b2fa97a8", "c0fa630fc3db453eb67796bb603e3598", "152df43fb4c44f0aa1ee52e9219ae115", "af1e71b2b91542ccb5647da0ce8a4c1e", "1d54e61038d041939d644f0c1942baae"]} id="1F6O854DZcWr" outputId="a164b20d-b335-48d9-a1ab-c5ffdb7c905a"
scv.tl.velocity(adata, mode='dynamical')
scv.tl.velocity_graph(adata)

# %% colab={"base_uri": "https://localhost:8080/", "height": 567} id="yV9L7MufejRw" outputId="f8f280f8-1206-4ce3-a1d8-c2f3552e31a4"
scv.pl.velocity_embedding_stream(adata, basis='umap')

# %% [markdown] id="MezOcm2yj3lS"
# Using the **dynamical model**, we can estimate the rates of RNA **transcription**, **splicing**, and **degradation** without relying on any experimental data. This capability offers significant advantages in understanding cellular processes.

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000} id="i1er9sngfyM-" outputId="65d39ab0-c1f7-4a4a-8d79-d34ad4a680ba"
df = adata.var
df = df[(df['fit_likelihood'] > .1) & df['velocity_genes'] == True]

kwargs = dict(xscale='log', fontsize=16)
with scv.GridSpec(ncols=3) as pl:
    pl.hist(df['fit_alpha'], xlabel='transcription rate', **kwargs)
    pl.hist(df['fit_beta'] * df['fit_scaling'], xlabel='splicing rate', xticks=[.1, .4, 1], **kwargs)
    pl.hist(df['fit_gamma'], xlabel='degradation rate', xticks=[.1, .4, 1], **kwargs)

scv.get_df(adata, 'fit*', dropna=True).head()

# %% [markdown] id="fQ1ZH8vvkpy5"
# The **dynamical model** plays a critical role in recovering the **latent time** associated with underlying cellular processes. This latent time acts as the **cell's internal clock**, approximating the real-time experienced by cells as they differentiate based solely on their **transcriptional dynamics**.
#
# **Advantages of Latent Time Over Traditional Approaches**
#
# 1. **Improved Accuracy**: Unlike traditional pseudotime trajectory inference methods, which often rely on arbitrary assumptions, the latent time derived from the dynamical model is grounded in the actual dynamics of gene expression. This results in more accurate representations of cell differentiation paths.
#
# 2. **Capturing Temporal Dynamics**: The model offers a detailed understanding of the progression of cellular states over time, allowing to track how cells transition through different stages of differentiation.
#
# 3. **Enhanced Biological Insights**: By accurately estimating latent time, one can better understand the timing and order of cellular events, leading to insights into developmental processes and disease progression.
#
# Overall, the latent time assessment provided by the dynamical model enriches our understanding of cellular differentiation, offering more precise insights compared to conventional methods.

# %% colab={"base_uri": "https://localhost:8080/", "height": 766} id="k5hUmmOlj59y" outputId="3e56a0b4-3074-43e5-d8f6-5f9bf35f9001"
scv.tl.latent_time(adata)
scv.pl.scatter(adata, color='latent_time', color_map=plt.cm.Spectral, size=80)

# %% [markdown] id="Is4NjSFqlIQK"
# Driver genes display pronounced dynamic behavior and are systematically detected via their characterization by high likelihoods in the dynamic model. We can plot a heatmap of the top 300 genes expressed along the pseudotime.

# %% colab={"base_uri": "https://localhost:8080/", "height": 461} id="nIBp-rtQkrUR" outputId="4070d4e9-82fa-4237-f380-b0a47b5cf790"
top_genes = adata.var['fit_likelihood'].sort_values(ascending=False).index[:300]
scv.pl.heatmap(adata, var_names=top_genes, sortby='latent_time', col_color='clusters', n_convolve=100)

# %% [markdown] id="QjTOCTMFlOR2"
# For any top candidates that you might want to validate biologically, it is always essential to examine the phase portraits, to ensure that the gene is not too noisy.

# %% colab={"base_uri": "https://localhost:8080/", "height": 549} id="PX-PADlPlJqC" outputId="9e2e8590-6738-4153-9a13-c654b5dc921c"
top_genes = adata.var['fit_likelihood'].sort_values(ascending=False).index
scv.pl.scatter(adata, basis=top_genes[:15], ncols=5, frameon=False)

# %% colab={"base_uri": "https://localhost:8080/", "height": 796} id="rxM2gbZUlPm1" outputId="485adf70-23a4-42c7-ae4d-13b51f9d3fc4"
var_names = ['Actn4', 'Ppp3ca', 'Cpe', 'Nnat']
scv.pl.scatter(adata, var_names, frameon=False)
scv.pl.scatter(adata, x='latent_time', y=var_names, frameon=False)

# %% [markdown] id="YeHad1DiliOn"
# We can then use `scv.tl.rank_dynamical_genes` to rank the top dynamical genes by cluster. These are the genes that most strongly contribute to the cell-wise velocity for cells belonging to each cluster.

# %% colab={"base_uri": "https://localhost:8080/", "height": 382} id="FU5xfAvVlTl_" outputId="27f237e2-9eff-462c-cd97-df3af95d87db"
scv.tl.rank_dynamical_genes(adata, groupby='clusters')
df = scv.get_df(adata, 'rank_dynamical_genes/names')
df.head(5)

# %% colab={"base_uri": "https://localhost:8080/", "height": 1000} id="thG-rK5glq1b" outputId="28b60f6b-8a8f-4c9a-96fa-d4f0e42cc95d"
for cluster in ['Ductal', 'Ngn3 high EP', 'Pre-endocrine', 'Beta']:
    scv.pl.scatter(adata, df[cluster][:5], ylabel=cluster, frameon=False)

# %% [markdown] id="swMIv0sSl3RD"
# ### Velocities in cycling progenitors
#
#

# %% colab={"base_uri": "https://localhost:8080/", "height": 530} id="C8v7U123lwQo" outputId="39c40237-22ce-4db0-be37-2da5dd7bbc55"
scv.tl.score_genes_cell_cycle(adata)
scv.pl.scatter(adata, color_gradients=['S_score', 'G2M_score'], smooth=True, perc=[5, 95])

# %% [markdown] id="AiQAGGvUmQzb"
# ## Detecting the Cell Cycle Using RNA Velocity
#
# RNA velocity is a powerful tool for detecting **the cell cycle**, offering insights into the dynamic processes cells undergo. This detection is biologically validated through the use of **cell cycle scores**.
#
# ### Understanding Cell Cycle Scores
#
# - **Definition**: Cell cycle scores are standardized metrics that reflect the mean expression levels of specific **phase marker genes** associated with various stages of the cell cycle (e.g., G1, S, G2, and M phases).
#   
# - **Validation**: By correlating RNA velocity data with these scores, we can confirm that the observations of cell cycle progression are consistent with established biological knowledge.
#
# ### Importance of This Relationship
#
# 1. **Biological Relevance**: Detecting the cell cycle through RNA velocity enhances our understanding of how cells move through their life stages, ensuring that the model aligns with real biological behavior.
#
# 2. **Insights Into Cell Dynamics**: This relationship offers valuable information about how different phases of the cell cycle are represented in transcriptional activity, facilitating research in areas such as cancer biology and regenerative medicine.

# %% colab={"base_uri": "https://localhost:8080/", "height": 565} id="z-jBQWLnl-1k" outputId="3d764017-924f-47d2-903e-6802d11ccb98"
scv.tl.score_genes_cell_cycle(adata)
scv.pl.scatter(adata, color_gradients=['S_score', 'G2M_score'], smooth=True, perc=[5, 95])

# %% [markdown] id="ykt-lMSfmhCs"
# For the cycling Ductal cells, we may screen through S and G2M phase markers. The previous module also computed a spearmans correlation score, which we can use to rank/sort the phase marker genes to then display their phase portraits.

# %% colab={"base_uri": "https://localhost:8080/", "height": 414} id="08nFufOlma5T" outputId="b58dd9c5-b18f-4d2e-f1d1-866e7044eed6"
s_genes, g2m_genes = scv.utils.get_phase_marker_genes(adata)
s_genes = scv.get_df(adata[:, s_genes], 'spearmans_score', sort_values=True).index
g2m_genes = scv.get_df(adata[:, g2m_genes], 'spearmans_score', sort_values=True).index

kwargs = dict(frameon=False, ylabel='cell cycle genes')
scv.pl.scatter(adata, list(s_genes[:2]) + list(g2m_genes[:3]), **kwargs)

# %% [markdown] id="JXesWY6Zm6iv"
# Particularly Hells and Top2a are well-suited to explain the vector field in the cycling progenitors. Top2a gets assigned a high velocity shortly before it actually peaks in the G2M phase. There, the negative velocity then perfectly matches the immediately following down-regulation.
#
# Let's plot scvelo plotting functions to visualize the phase portraits and gene-wise velocity for the `Hells` and `Top2a` genes.

# %% colab={"base_uri": "https://localhost:8080/", "height": 242} id="wGy22aZKmren" outputId="cc88f444-0b61-4d01-803e-357ee102f6b4"
scv.pl.velocity(adata, ['Hells',  'Top2a'], ncols=2)

# %% [markdown] id="1Our18L0ojU5"
# The **cell cycle** presents a unique case for the estimation of RNA velocity. Traditional pseudotime methods often struggle to accurately estimate cyclical processes like the cell cycle, making RNA velocity particularly valuable in this context.
#
# ### Advantages of RNA Velocity in Cell Cycle Analysis
#
# 1. **Accuracy in Cyclical Processes**: As said above, pseudotime methods typically fail to account for the cyclical nature of the cell cycle, while RNA velocity provides a more precise estimation of transcriptional dynamics as cells transition through distinct phases.
#
# 2. **Correlation with Cell Cycle Speed**: RNA velocity serves as an effective proxy for **cell cycle speed**, which can be experimentally validated. This correspondence underscores RNA velocity's relevance in quantifying how quickly cells progress through the cycle.
#
# 3. **Ideal Timescale for Studies**: The cell cycle unfolds over a timescale of less than **24 hours**. This short duration aligns perfectly with the study of cell dynamics using **RNA lifecycle kinetics**. The relatively rapid nature of these processes makes RNA velocity an ideal tool for capturing the complexities of cellular behavior in real-time.

# %% id="Tu8BmTcinVCS"
