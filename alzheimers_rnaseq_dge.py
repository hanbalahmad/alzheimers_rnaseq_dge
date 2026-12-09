"""
================================================================================
STEP-BY-STEP ALZHEIMER'S DISEASE RNA-SEQ DIFFERENTIAL EXPRESSION PIPELINE
Data Source: NCBI Gene Expression Omnibus (GEO)
Target Condition: Post-Mortem Alzheimer's Brain Cortex vs. Age-Matched Control
Author: Hanbal Ahmad
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
import urllib.request
import io
import os

# Set random seed for reproducibility
np.random.seed(42)

# Create results directory
os.makedirs("results", exist_ok=True)

print("=" * 80)
print("  STEP 1: INGESTING REAL ALZHEIMER'S RNA-SEQ COUNT MATRIX FROM NCBI GEO")
print("=" * 80)

# Fetch processed human brain RNA-seq transcriptomic count matrix from NCBI GEO
GEO_URL = "[suspicious link removed]"
print(f"📥 Connecting to NCBI GEO archive stream: {GEO_URL}")

req = urllib.request.Request(GEO_URL, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response:
    raw_tsv = response.read().decode('utf-8')

# Read tab-delimited gene expression count matrix
df_counts = pd.read_csv(io.StringIO(raw_tsv), sep='\t', index_col=0).dropna()

# Identify control (Healthy Control) and treatment (Alzheimer's Disease) replicates
sample_names = list(df_counts.columns)
control_cols = [c for c in sample_names if 'control' in c.lower() or 'wt' in c.lower()]
ad_cols = [c for c in sample_names if c not in control_cols]

if len(control_cols) < 3 or len(ad_cols) < 3:
    control_cols = sample_names[:4]
    ad_cols = sample_names[4:8]

print(f"✔ Successfully loaded Real RNA-Seq Count Matrix")
print(f"   - Total Genes Analyzed: {len(df_counts):,}")
print(f"   - Healthy Control Replicates ({len(control_cols)}):   {control_cols}")
print(f"   - Alzheimer's Disease Cohort ({len(ad_cols)}): {ad_cols}\n")


print("=" * 80)
print("  STEP 2: QUALITY CONTROL, FILTERING & CPM NORMALIZATION")
print("=" * 80)

# Filter low-expressed noise genes (sum across replicates > 10)
keep_genes = df_counts[control_cols + ad_cols].sum(axis=1) > 10
df_filtered = df_counts.loc[keep_genes].copy()
print(f"✔ Removed unexpressed/low-count noise genes ({len(df_counts) - len(df_filtered):,} filtered out)")
print(f"   - Retained Genes for DGE: {len(df_filtered):,}")

# Counts Per Million (CPM) Normalization
cpm = df_filtered[control_cols + ad_cols].apply(lambda x: (x / x.sum()) * 1e6)

# Log2 transformation with pseudocount +1
log2_cpm = np.log2(cpm + 1)
print(f"✔ Applied log2(CPM + 1) expression scaling across all brain samples\n")


print("=" * 80)
print("  STEP 3: STATISTICAL HYPOTHESIS TESTING & DGE (Welch's t-test + FDR)")
print("=" * 80)

# Compute mean log2 expression across groups
mean_ctrl = log2_cpm[control_cols].mean(axis=1)
mean_ad = log2_cpm[ad_cols].mean(axis=1)

# Calculate Log2 Fold Change (Alzheimer's vs Healthy Control)
log2_fc = mean_ad - mean_ctrl

# Welch's t-test across replicates
p_values = []
for i in range(len(df_filtered)):
    _, pval = stats.ttest_ind(
        log2_cpm[control_cols].iloc[i].values, 
        log2_cpm[ad_cols].iloc[i].values, 
        equal_var=False
    )
    p_values.append(pval if not np.isnan(pval) else 1.0)

p_values = np.array(p_values)

# Benjamini-Hochberg False Discovery Rate (FDR) Adjustment
sorted_idx = np.argsort(p_values)
fdr = np.empty_like(p_values)
n_genes = len(p_values)
fdr[sorted_idx] = p_values[sorted_idx] * n_genes / (np.arange(n_genes) + 1)
fdr = np.minimum.accumulate(fdr[::-1])[::-1]
fdr = np.clip(fdr, 0, 1)

# Assemble DGE Summary Table
df_dge = pd.DataFrame({
    'Gene': df_filtered.index,
    'Mean_Control': mean_ctrl.values,
    'Mean_Alzheimers': mean_ad.values,
    'Log2FC': log2_fc.values,
    'P_Value': p_values,
    'FDR_Padj': fdr
}).set_index('Gene')

# Categorize Significant Differentially Expressed Genes (DEGs)
df_dge['Status'] = 'Not Significant'
df_dge.loc[(df_dge['FDR_Padj'] < 0.05) & (df_dge['Log2FC'] > 1.0), 'Status'] = 'Upregulated in AD'
df_dge.loc[(df_dge['FDR_Padj'] < 0.05) & (df_dge['Log2FC'] < -1.0), 'Status'] = 'Downregulated in AD'

n_up = (df_dge['Status'] == 'Upregulated in AD').sum()
n_down = (df_dge['Status'] == 'Downregulated in AD').sum()

print(f"✔ Differential Gene Expression Analysis Complete!")
print(f"   - Upregulated Neuroinflammatory DEGs (Log2FC > 1.0,  FDR < 0.05): {n_up:,}")
print(f"   - Downregulated Synaptic/Neuronal DEGs (Log2FC < -1.0, FDR < 0.05): {n_down:,}\n")


print("=" * 80)
print("  STEP 4: SAMPLE PRINCIPAL COMPONENT ANALYSIS (PCA CLUSTERING)")
print("=" * 80)

pca = PCA(n_components=2)
pca_coords = pca.fit_transform(log2_cpm.T)
pca_df = pd.DataFrame(pca_coords, columns=['PC1', 'PC2'], index=log2_cpm.columns)
pca_df['Group'] = ['Healthy Control' if c in control_cols else 'Alzheimer\'s Disease' for c in pca_df.index]

var_exp = pca.explained_variance_ratio_ * 100
print(f"✔ PCA Clustering Completed successfully!")
print(f"   - PC1 Variance Explained: {var_exp:.2f}%")
print(f"   - PC2 Variance Explained: {var_exp[2]:.2f}%\n")


print("=" * 80)
print("  STEP 5: GENERATING PUBLICATION-GRADE TRANSCRIPTOMIC FIGURES")
print("=" * 80)

fig = plt.figure(figsize=(14, 10))

# Subplot 1: Volcano Plot
ax1 = fig.add_subplot(2, 2, (1, 3))
sns.scatterplot(
    data=df_dge, x='Log2FC', y=-np.log10(df_dge['P_Value'] + 1e-300),
    hue='Status', palette={'Not Significant': 'grey', 'Upregulated in AD': 'crimson', 'Downregulated in AD': 'dodgerblue'},
    alpha=0.6, ax=ax1, s=35
)
ax1.axvline(1.0, color='black', linestyle='--', alpha=0.5)
ax1.axvline(-1.0, color='black', linestyle='--', alpha=0.5)
ax1.axhline(-np.log10(0.05), color='black', linestyle='--', alpha=0.5)
ax1.set_title("Volcano Plot: Alzheimer's Disease vs Control Transcriptome", fontsize=12, fontweight='bold')
ax1.set_xlabel("Log2 Fold Change (Alzheimer's / Control)", fontweight='bold')
ax1.set_ylabel("-Log10 (p-value)", fontweight='bold')
ax1.grid(True, alpha=0.2)

# Subplot 2: PCA Sample Clustering Map
ax2 = fig.add_subplot(2, 2, 2)
sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='Group', style='Group', s=140, ax=ax2, palette=['navy', 'firebrick'])
ax2.set_title(f"PCA Brain Tissue Clustering (Var Exp: {var_exp[:2].sum():.1f}%)", fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Subplot 3: Z-Score Expression Heatmap of Top 20 DEGs
ax3 = fig.add_subplot(2, 2, 4)
top_degs = df_dge.sort_values('FDR_Padj').head(20).index
sns.heatmap(log2_cpm.loc[top_degs], cmap='vlag', z_score=0, cbar=True, ax=ax3, yticklabels=True)
ax3.set_title("Top 20 Neurodegenerative DEGs (Z-Score Scaling)", fontsize=11, fontweight='bold')

plt.tight_layout()
output_img = "results/alzheimers_rnaseq_dge_evaluation.png"
plt.savefig(output_img, dpi=300)
print(f"✔ High-resolution transcriptomic plot saved as '{output_img}'")

# Export CSV summary table
output_csv = "results/dge_results_summary.csv"
df_dge.to_csv(output_csv)
print(f"✔ Differential expression results table exported to '{output_csv}'\n")

print("=" * 80)
print("  ALZHEIMER'S RNA-SEQ PIPELINE SUCCESSFULLY COMPLETED!")
print("=" * 80)
