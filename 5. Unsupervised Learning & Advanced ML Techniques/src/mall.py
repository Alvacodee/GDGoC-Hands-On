import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Set style untuk visualisasi
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ============================================
# 1a. DATA LOADING AND EDA
# ============================================

# Load dataset
df = pd.read_csv('Mall_Customers.csv')

print("="*60)
print("DATASET OVERVIEW")
print("="*60)
print(f"\nShape of dataset: {df.shape}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())

print("\n" + "="*60)
print("DATA TYPES AND MISSING VALUES")
print("="*60)
print(df.info())
print(f"\nMissing values:\n{df.isnull().sum()}")

print("\n" + "="*60)
print("DESCRIPTIVE STATISTICS")
print("="*60)
print(df.drop(columns=["CustomerID"]).describe()
)

# ============================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================

# Deteksi nama kolom genre/gender (bisa 'Genre' atau 'Gender')
gender_col = 'Genre' if 'Genre' in df.columns else 'Gender'

# 1. Genre/Gender Distribution
print("\n" + "="*60)
print(f"{gender_col.upper()} COMPOSITION")
print("="*60)
print(df[gender_col].value_counts())
print(f"\nPercentage:\n{df[gender_col].value_counts(normalize=True) * 100}")

# Visualisasi EDA - OPTIMIZED
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Exploratory Data Analysis - Mall Customers', fontsize=16, fontweight='bold', y=0.995)

# 1. Genre Distribution
genre_counts = df[gender_col].value_counts()
axes[0, 0].pie(genre_counts, labels=genre_counts.index, autopct='%1.1f%%', 
               colors=['#FF6B9D', '#4ECDC4'], startangle=90)
axes[0, 0].set_title(f'{gender_col} Distribution', fontsize=12, pad=10)

# 2. Age Distribution
axes[0, 1].hist(df['Age'], bins=20, color='#95E1D3', edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Age', fontsize=10)
axes[0, 1].set_ylabel('Frequency', fontsize=10)
axes[0, 1].set_title(f'Age Distribution\n(Mean: {df["Age"].mean():.1f}, Std: {df["Age"].std():.1f})', 
                     fontsize=10, pad=10)
axes[0, 1].axvline(df['Age'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
axes[0, 1].legend(fontsize=8)

# 3. Annual Income Distribution
axes[0, 2].hist(df['Annual Income (k$)'], bins=20, color='#F38181', edgecolor='black', alpha=0.7)
axes[0, 2].set_xlabel('Annual Income (k$)', fontsize=10)
axes[0, 2].set_ylabel('Frequency', fontsize=10)
axes[0, 2].set_title(f'Annual Income Distribution\n(Mean: {df["Annual Income (k$)"].mean():.1f}, Std: {df["Annual Income (k$)"].std():.1f})', 
                     fontsize=10, pad=10)
axes[0, 2].axvline(df['Annual Income (k$)'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
axes[0, 2].legend(fontsize=8)

# 4. Spending Score Distribution
axes[1, 0].hist(df['Spending Score (1-100)'], bins=20, color='#AA96DA', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Spending Score (1-100)', fontsize=10)
axes[1, 0].set_ylabel('Frequency', fontsize=10)
axes[1, 0].set_title(f'Spending Score Distribution\n(Mean: {df["Spending Score (1-100)"].mean():.1f}, Std: {df["Spending Score (1-100)"].std():.1f})', 
                     fontsize=10, pad=10)
axes[1, 0].axvline(df['Spending Score (1-100)'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
axes[1, 0].legend(fontsize=8)

# 5. Box plots untuk outlier detection
numerical_features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
bp = axes[1, 1].boxplot([df[col] for col in numerical_features], 
                         labels=['Age', 'Income', 'Spending'],
                         patch_artist=True)
for patch, color in zip(bp['boxes'], ['#95E1D3', '#F38181', '#AA96DA']):
    patch.set_facecolor(color)
axes[1, 1].set_ylabel('Values', fontsize=10)
axes[1, 1].set_title('Box Plots - Outlier Detection', fontsize=10, pad=10)
axes[1, 1].tick_params(axis='x', labelsize=9)
axes[1, 1].grid(True, alpha=0.3)

# 6. Correlation heatmap
corr_data = df[numerical_features].corr()
im = axes[1, 2].imshow(corr_data, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[1, 2].set_xticks(range(len(numerical_features)))
axes[1, 2].set_yticks(range(len(numerical_features)))
axes[1, 2].set_xticklabels(['Age', 'Income', 'Spending'], rotation=0, fontsize=9)
axes[1, 2].set_yticklabels(['Age', 'Income', 'Spending'], fontsize=9)
axes[1, 2].set_title('Correlation Matrix', fontsize=10, pad=10)

# Correlation values to heatmap
for i in range(len(numerical_features)):
    for j in range(len(numerical_features)):
        text = axes[1, 2].text(j, i, f'{corr_data.iloc[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=9, fontweight='bold')

cbar = plt.colorbar(im, ax=axes[1, 2])
cbar.ax.tick_params(labelsize=8)
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("CORRELATION MATRIX")
print("="*60)
print(corr_data)

# ============================================
# 1b. FULL PREPROCESSING
# ============================================

print("\n" + "="*60)
print("FEATURE ENGINEERING - PREPROCESSING")
print("="*60)

# Exclude CustomerID
df_processed = df.drop('CustomerID', axis=1)

# i. One-Hot Encode Genre/Gender (drop_first=True to avoid multicollinearity)
print(f"\n1. One-Hot Encoding {gender_col}...")
df_encoded = pd.get_dummies(df_processed, columns=[gender_col], drop_first=True)
print(f"   Encoded columns: {df_encoded.columns.tolist()}")
print(f"   Shape after encoding: {df_encoded.shape}")

# ii. Scale numerical features
print("\n2. Scaling numerical features...")
scaler = StandardScaler()
numerical_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])

print(f"   Scaled features: {numerical_cols}")
print(f"\n   Sample of scaled data:")
print(df_encoded.head())

# iii. Convert to NumPy array (high-dimensional dataset)
preprocessed_array = df_encoded.values
preprocessed_df = df_encoded.copy()

print("\n" + "="*60)
print("FINAL PREPROCESSED DATASET")
print("="*60)
print(f"Shape of preprocessed array: {preprocessed_array.shape}")
print(f"Features: {df_encoded.columns.tolist()}")
print(f"\nFirst 5 rows of preprocessed data:")
print(preprocessed_df.head())

print("\n" + "="*60)
print("SUMMARY STATISTICS OF SCALED DATA")
print("="*60)
print(preprocessed_df.describe())

# Visualisasi data setelah scaling
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Distribution After Standardization', fontsize=16, fontweight='bold')

for idx, col in enumerate(numerical_cols):
    axes[idx].hist(preprocessed_df[col], bins=20, color='#5DADE2', edgecolor='black', alpha=0.7)
    axes[idx].set_xlabel(col, fontsize=10)
    axes[idx].set_ylabel('Frequency', fontsize=10)
    axes[idx].set_title(f'{col.split("(")[0].strip()}\n(Mean≈0, Std≈1)', fontsize=10, pad=10)
    axes[idx].axvline(0, color='red', linestyle='--', linewidth=2, label='Mean=0')
    axes[idx].legend(fontsize=9)

plt.tight_layout()
plt.show()

print("\nPreprocessing completed successfully!")
print(f"\nFinal outputs:")
print(f"  - preprocessed_df: DataFrame with shape {preprocessed_df.shape}")
print(f"  - preprocessed_array: NumPy array with shape {preprocessed_array.shape}")
print(f"  - scaler: Fitted StandardScaler object")

# ============================================
# 2. APPROACH 1: CLUSTERING ON HIGH-DIMENSIONAL DATA
# ============================================

print("\n" + "="*60)
print("APPROACH 1: CLUSTERING ON HIGH-DIMENSIONAL DATA")
print("="*60)

# ============================================
# 2a. OPTIMAL K SELECTION
# ============================================

print("\n2a. Optimal K Selection")
print("-" * 60)

# i. Elbow Method - WCSS
print("\ni. Calculating WCSS for Elbow Method...")
k_range = range(1, 11)
wcss = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(preprocessed_array)
    wcss.append(kmeans.inertia_)
    print(f"   K={k}: WCSS = {kmeans.inertia_:.2f}")

# ii. Silhouette Score
print("\nii. Calculating Silhouette Scores...")
silhouette_scores = []
k_range_silhouette = range(2, 11)

for k in k_range_silhouette:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(preprocessed_array)
    score = silhouette_score(preprocessed_array, labels)
    silhouette_scores.append(score)
    print(f"   K={k}: Silhouette Score = {score:.4f}")

# Visualisasi Elbow Method dan Silhouette Score
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Optimal K Selection - High-Dimensional Data', fontsize=16, fontweight='bold')

# Plot 1: Elbow Method
axes[0].plot(k_range, wcss, marker='o', linestyle='-', linewidth=2, markersize=8, color='#3498db')
axes[0].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[0].set_ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=11)
axes[0].set_title('Elbow Method', fontsize=13, fontweight='bold', pad=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(k_range)

# Highlight potential elbow points
for i, (k, w) in enumerate(zip(k_range, wcss)):
    axes[0].annotate(f'{w:.0f}', xy=(k, w), xytext=(0, 10), 
                    textcoords='offset points', ha='center', fontsize=9)

# Plot 2: Silhouette Score
axes[1].plot(k_range_silhouette, silhouette_scores, marker='s', linestyle='-', 
             linewidth=2, markersize=8, color='#e74c3c')
axes[1].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[1].set_ylabel('Silhouette Score', fontsize=11)
axes[1].set_title('Silhouette Score Analysis', fontsize=13, fontweight='bold', pad=10)
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(k_range_silhouette)

# Highlight best silhouette score
best_k_silhouette = k_range_silhouette[np.argmax(silhouette_scores)]
best_score = max(silhouette_scores)
axes[1].axvline(best_k_silhouette, color='green', linestyle='--', linewidth=2, 
                label=f'Best K={best_k_silhouette}')
axes[1].legend(fontsize=10)

for i, (k, score) in enumerate(zip(k_range_silhouette, silhouette_scores)):
    axes[1].annotate(f'{score:.3f}', xy=(k, score), xytext=(0, 10), 
                    textcoords='offset points', ha='center', fontsize=9)

plt.tight_layout()
plt.show()

# iii. Justification for optimal K
print("\n" + "="*60)
print("iii. OPTIMAL K SELECTION & JUSTIFICATION")
print("="*60)

# Find elbow point (using simple second derivative approach)
wcss_diff = np.diff(wcss)
wcss_diff2 = np.diff(wcss_diff)
elbow_k = np.argmax(wcss_diff2) + 2  # +2 because of two diff operations

print(f"\nElbow Method Analysis:")
print(f"  - Suggested K from elbow point: {elbow_k}")
print(f"  - WCSS decreases significantly until K={elbow_k}")

print(f"\nSilhouette Score Analysis:")
print(f"  - Best K by Silhouette Score: {best_k_silhouette}")
print(f"  - Maximum Silhouette Score: {best_score:.4f}")

# Final choice
optimal_k = best_k_silhouette  # You can adjust this based on your analysis

print(f"\n{'*'*60}")
print(f"FINAL OPTIMAL K SELECTION: {optimal_k}")
print(f"{'*'*60}")
print(f"\nJustification:")
print(f"  1. Elbow Method suggests K≈{elbow_k} where WCSS reduction slows")
print(f"  2. Silhouette Score is maximized at K={best_k_silhouette} ({best_score:.4f})")
print(f"  3. Higher silhouette score indicates better-defined clusters")
print(f"  4. K={optimal_k} provides the best balance between:")
print(f"     - Cluster separation (silhouette score)")
print(f"     - Model simplicity (not too many clusters)")
print(f"     - Interpretability for business insights")

# ============================================
# 2b. K-MEANS MODELING
# ============================================

print("\n" + "="*60)
print("2b. K-MEANS MODELING")
print("="*60)

print(f"\nTraining K-Means model with K={optimal_k}...")
kmeans_final = KMeans(n_clusters=optimal_k, n_init=10, random_state=42)
cluster_labels = kmeans_final.fit_predict(preprocessed_array)

print(f"Model training completed!")
print(f"\nCluster distribution:")
unique, counts = np.unique(cluster_labels, return_counts=True)
for cluster, count in zip(unique, counts):
    percentage = (count / len(cluster_labels)) * 100
    print(f"  Cluster {cluster}: {count} samples ({percentage:.1f}%)")

# Add cluster labels to original dataframe for analysis
df['Cluster'] = cluster_labels

# ============================================
# 2c. EVALUATION
# ============================================

print("\n" + "="*60)
print("2c. MODEL EVALUATION")
print("="*60)

final_silhouette = silhouette_score(preprocessed_array, cluster_labels)
print(f"\nFinal Silhouette Score: {final_silhouette:.4f}")
print(f"WCSS (Inertia): {kmeans_final.inertia_:.2f}")

print("\nInterpretation:")
if final_silhouette > 0.5:
    print("  Excellent cluster separation (score > 0.5)")
elif final_silhouette > 0.3:
    print("  Good cluster separation (score > 0.3)")
elif final_silhouette > 0.2:
    print("  Moderate cluster separation (score > 0.2)")
else:
    print("  Weak cluster separation (score ≤ 0.2)")

# Visualisasi hasil clustering
print("\n" + "="*60)
print("CLUSTER VISUALIZATION & ANALYSIS")
print("="*60)

# Create visualization with original features
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'Cluster Analysis (K={optimal_k}) - High-Dimensional Approach', 
             fontsize=16, fontweight='bold', y=0.995)

# Plot 1: Annual Income vs Spending Score
scatter1 = axes[0, 0].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                              c=cluster_labels, cmap='viridis', s=80, alpha=0.6, edgecolors='black')
axes[0, 0].set_xlabel('Annual Income (k$)', fontsize=10)
axes[0, 0].set_ylabel('Spending Score (1-100)', fontsize=10)
axes[0, 0].set_title('Income vs Spending Score', fontsize=11, fontweight='bold', pad=10)
axes[0, 0].grid(True, alpha=0.3)
cbar1 = plt.colorbar(scatter1, ax=axes[0, 0])
cbar1.ax.tick_params(labelsize=8)

# Plot 2: Age vs Spending Score
scatter2 = axes[0, 1].scatter(df['Age'], df['Spending Score (1-100)'], 
                              c=cluster_labels, cmap='viridis', s=80, alpha=0.6, edgecolors='black')
axes[0, 1].set_xlabel('Age', fontsize=10)
axes[0, 1].set_ylabel('Spending Score (1-100)', fontsize=10)
axes[0, 1].set_title('Age vs Spending Score', fontsize=11, fontweight='bold', pad=10)
axes[0, 1].grid(True, alpha=0.3)
cbar2 = plt.colorbar(scatter2, ax=axes[0, 1])
cbar2.ax.tick_params(labelsize=8)

# Plot 3: Age vs Annual Income
scatter3 = axes[1, 0].scatter(df['Age'], df['Annual Income (k$)'], 
                              c=cluster_labels, cmap='viridis', s=80, alpha=0.6, edgecolors='black')
axes[1, 0].set_xlabel('Age', fontsize=10)
axes[1, 0].set_ylabel('Annual Income (k$)', fontsize=10)
axes[1, 0].set_title('Age vs Income', fontsize=11, fontweight='bold', pad=10)
axes[1, 0].grid(True, alpha=0.3)
cbar3 = plt.colorbar(scatter3, ax=axes[1, 0])
cbar3.ax.tick_params(labelsize=8)

# Plot 4: Cluster characteristics
cluster_summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
x_pos = np.arange(len(cluster_summary))
width = 0.25

axes[1, 1].bar(x_pos - width, cluster_summary['Age'], width, label='Age', color='#95E1D3')
axes[1, 1].bar(x_pos, cluster_summary['Annual Income (k$)'], width, label='Income', color='#F38181')
axes[1, 1].bar(x_pos + width, cluster_summary['Spending Score (1-100)'], width, 
               label='Spending', color='#AA96DA')
axes[1, 1].set_xlabel('Cluster', fontsize=10)
axes[1, 1].set_ylabel('Average Value', fontsize=10)
axes[1, 1].set_title('Cluster Characteristics (Averages)', fontsize=11, fontweight='bold', pad=10)
axes[1, 1].set_xticks(x_pos)
axes[1, 1].set_xticklabels([f'C{i}' for i in range(optimal_k)], fontsize=9)
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Print cluster statistics
print("\nCluster Statistics (Original Scale):")
print("="*60)
for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    print(f"\nCluster {i} (n={len(cluster_data)}):")
    print(f"  Age: {cluster_data['Age'].mean():.1f} ± {cluster_data['Age'].std():.1f}")
    print(f"  Income: {cluster_data['Annual Income (k$)'].mean():.1f} ± {cluster_data['Annual Income (k$)'].std():.1f}")
    print(f"  Spending: {cluster_data['Spending Score (1-100)'].mean():.1f} ± {cluster_data['Spending Score (1-100)'].std():.1f}")
    print(f"  {gender_col}: {cluster_data[gender_col].value_counts().to_dict()}")

print("\n" + "="*60)
print("APPROACH 1 COMPLETED SUCCESSFULLY!")
print("="*60)

# ============================================
# 3. APPROACH 2: CLUSTERING AFTER DIMENSIONALITY REDUCTION (PCA)
# ============================================

print("\n" + "="*60)
print("APPROACH 2: CLUSTERING AFTER PCA")
print("="*60)

# ============================================
# 3a. APPLY PCA
# ============================================

print("\n3a. Apply PCA")
print("-" * 60)

# i. Apply PCA to the fully preprocessed data
print("\ni. Applying PCA to high-dimensional data...")
pca_full = PCA()
pca_full.fit(preprocessed_array)

explained_variance = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"   Number of features: {preprocessed_array.shape[1]}")
print(f"   Explained variance by each component:")
for i, var in enumerate(explained_variance):
    print(f"     PC{i+1}: {var:.4f} ({var*100:.2f}%)")

# ii. Plot cumulative explained variance
print("\nii. Plotting cumulative explained variance...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('PCA Analysis - Explained Variance', fontsize=16, fontweight='bold')

# Plot 1: Individual explained variance
axes[0].bar(range(1, len(explained_variance) + 1), explained_variance, 
            color='#3498db', alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Principal Component', fontsize=11)
axes[0].set_ylabel('Explained Variance Ratio', fontsize=11)
axes[0].set_title('Individual Explained Variance', fontsize=13, fontweight='bold', pad=10)
axes[0].set_xticks(range(1, len(explained_variance) + 1))
axes[0].tick_params(axis='both', labelsize=10)
axes[0].grid(True, alpha=0.3, axis='y')

# Add percentage labels on bars
for i, var in enumerate(explained_variance):
    axes[0].text(i+1, var, f'{var*100:.1f}%', ha='center', va='bottom', fontsize=9)

# Plot 2: Cumulative explained variance
axes[1].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 
             marker='o', linestyle='-', linewidth=2, markersize=8, color='#e74c3c')
axes[1].axhline(y=0.90, color='green', linestyle='--', linewidth=2, label='90% threshold')
axes[1].set_xlabel('Number of Principal Components', fontsize=11)
axes[1].set_ylabel('Cumulative Explained Variance', fontsize=11)
axes[1].set_title('Cumulative Explained Variance', fontsize=13, fontweight='bold', pad=10)
axes[1].set_xticks(range(1, len(cumulative_variance) + 1))
axes[1].tick_params(axis='both', labelsize=10)
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=10)
axes[1].set_ylim([0, 1.05])

# Add percentage labels
for i, var in enumerate(cumulative_variance):
    axes[1].text(i+1, var, f'{var*100:.1f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.show()

# iii. Determine minimum number of PCs for 90% variance
print("\niii. Determining optimal number of components...")
n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1

print(f"\n{'*'*60}")
print(f"MINIMUM COMPONENTS FOR 90% VARIANCE: {n_components_90}")
print(f"{'*'*60}")
print(f"\nVariance explained by {n_components_90} component(s): {cumulative_variance[n_components_90-1]*100:.2f}%")

print("\nDetailed breakdown:")
for i in range(n_components_90):
    print(f"  PC{i+1}: {explained_variance[i]*100:.2f}% (cumulative: {cumulative_variance[i]*100:.2f}%)")

# ============================================
# 3b. DATA TRANSFORMATION
# ============================================

print("\n" + "="*60)
print("3b. Data Transformation with PCA")
print("="*60)

print(f"\nTransforming data to {n_components_90}-dimensional space...")
pca = PCA(n_components=n_components_90)
pca_transformed_data = pca.fit_transform(preprocessed_array)

print(f"Transformation completed!")
print(f"\nOriginal shape: {preprocessed_array.shape}")
print(f"Transformed shape: {pca_transformed_data.shape}")
print(f"Dimensionality reduction: {preprocessed_array.shape[1]} -> {pca_transformed_data.shape[1]}")
print(f"Total variance explained: {cumulative_variance[n_components_90-1]*100:.2f}%")

# Show first few rows of transformed data
print(f"\nFirst 5 rows of PCA-transformed data:")
pca_df = pd.DataFrame(pca_transformed_data, 
                      columns=[f'PC{i+1}' for i in range(n_components_90)])
print(pca_df.head())

# Visualize PCA-transformed data (if 2 or more components)
if n_components_90 >= 2:
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(pca_transformed_data[:, 0], pca_transformed_data[:, 1], 
                        c='skyblue', s=100, alpha=0.6, edgecolors='black')
    ax.set_xlabel(f'PC1 ({explained_variance[0]*100:.1f}% variance)', fontsize=11)
    ax.set_ylabel(f'PC2 ({explained_variance[1]*100:.1f}% variance)', fontsize=11)
    ax.set_title('PCA-Transformed Data (First 2 Components)', fontsize=13, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)
    plt.tight_layout()
    plt.show()

# ============================================
# 3c. K-MEANS ON PCA DATA
# ============================================

print("\n" + "="*60)
print("3c. K-Means Clustering on PCA Data")
print("="*60)

# i. Optimal K selection on PCA data
print("\ni. Optimal K Selection on PCA-transformed data")
print("-" * 60)

# Elbow Method - WCSS for PCA data
print("\nCalculating WCSS for Elbow Method (PCA data)...")
k_range_pca = range(1, 11)
wcss_pca = []

for k in k_range_pca:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(pca_transformed_data)
    wcss_pca.append(kmeans.inertia_)
    print(f"   K={k}: WCSS = {kmeans.inertia_:.2f}")

# Silhouette Score for PCA data
print("\nCalculating Silhouette Scores (PCA data)...")
silhouette_scores_pca = []
k_range_silhouette_pca = range(2, 11)

for k in k_range_silhouette_pca:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pca_transformed_data)
    score = silhouette_score(pca_transformed_data, labels)
    silhouette_scores_pca.append(score)
    print(f"   K={k}: Silhouette Score = {score:.4f}")

# Visualisasi Elbow Method dan Silhouette Score untuk PCA
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Optimal K Selection - PCA-Transformed Data', fontsize=16, fontweight='bold')

# Plot 1: Elbow Method
axes[0].plot(k_range_pca, wcss_pca, marker='o', linestyle='-', 
             linewidth=2, markersize=8, color='#3498db')
axes[0].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[0].set_ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=11)
axes[0].set_title('Elbow Method (PCA Data)', fontsize=13, fontweight='bold', pad=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_xticks(k_range_pca)

for i, (k, w) in enumerate(zip(k_range_pca, wcss_pca)):
    axes[0].annotate(f'{w:.0f}', xy=(k, w), xytext=(0, 10), 
                    textcoords='offset points', ha='center', fontsize=9)

# Plot 2: Silhouette Score
axes[1].plot(k_range_silhouette_pca, silhouette_scores_pca, marker='s', 
             linestyle='-', linewidth=2, markersize=8, color='#e74c3c')
axes[1].set_xlabel('Number of Clusters (K)', fontsize=11)
axes[1].set_ylabel('Silhouette Score', fontsize=11)
axes[1].set_title('Silhouette Score Analysis (PCA Data)', fontsize=13, fontweight='bold', pad=10)
axes[1].grid(True, alpha=0.3)
axes[1].set_xticks(k_range_silhouette_pca)

best_k_silhouette_pca = k_range_silhouette_pca[np.argmax(silhouette_scores_pca)]
best_score_pca = max(silhouette_scores_pca)
axes[1].axvline(best_k_silhouette_pca, color='green', linestyle='--', 
                linewidth=2, label=f'Best K={best_k_silhouette_pca}')
axes[1].legend(fontsize=10)

for i, (k, score) in enumerate(zip(k_range_silhouette_pca, silhouette_scores_pca)):
    axes[1].annotate(f'{score:.3f}', xy=(k, score), xytext=(0, 10), 
                    textcoords='offset points', ha='center', fontsize=9)

plt.tight_layout()
plt.show()

# Determine optimal K for PCA data
wcss_diff_pca = np.diff(wcss_pca)
wcss_diff2_pca = np.diff(wcss_diff_pca)
elbow_k_pca = np.argmax(wcss_diff2_pca) + 2

print("\n" + "="*60)
print("OPTIMAL K SELECTION (PCA DATA)")
print("="*60)

print(f"\nElbow Method Analysis:")
print(f"  - Suggested K from elbow point: {elbow_k_pca}")

print(f"\nSilhouette Score Analysis:")
print(f"  - Best K by Silhouette Score: {best_k_silhouette_pca}")
print(f"  - Maximum Silhouette Score: {best_score_pca:.4f}")

optimal_k_pca = best_k_silhouette_pca

print(f"\n{'*'*60}")
print(f"FINAL OPTIMAL K FOR PCA DATA: {optimal_k_pca}")
print(f"{'*'*60}")

# ii. Train final K-Means model on PCA data
print("\nii. Training K-Means model on PCA-transformed data")
print("-" * 60)

print(f"\nTraining K-Means with K={optimal_k_pca}...")
kmeans_pca_final = KMeans(n_clusters=optimal_k_pca, n_init=10, random_state=42)
cluster_labels_pca = kmeans_pca_final.fit_predict(pca_transformed_data)

print(f"Model training completed!")
print(f"\nCluster distribution (PCA data):")
unique_pca, counts_pca = np.unique(cluster_labels_pca, return_counts=True)
for cluster, count in zip(unique_pca, counts_pca):
    percentage = (count / len(cluster_labels_pca)) * 100
    print(f"  Cluster {cluster}: {count} samples ({percentage:.1f}%)")

# iii. Calculate final Silhouette Score
print("\niii. Model Evaluation")
print("-" * 60)

final_silhouette_pca = silhouette_score(pca_transformed_data, cluster_labels_pca)
print(f"\nFinal Silhouette Score (PCA): {final_silhouette_pca:.4f}")
print(f"WCSS (Inertia): {kmeans_pca_final.inertia_:.2f}")

print("\nInterpretation:")
if final_silhouette_pca > 0.5:
    print("  Excellent cluster separation (score > 0.5)")
elif final_silhouette_pca > 0.3:
    print("  Good cluster separation (score > 0.3)")
elif final_silhouette_pca > 0.2:
    print("  Moderate cluster separation (score > 0.2)")
else:
    print("  Weak cluster separation (score ≤ 0.2)")

# Add PCA cluster labels to original dataframe
df['Cluster_PCA'] = cluster_labels_pca

# Visualisasi hasil clustering PCA
print("\n" + "="*60)
print("CLUSTER VISUALIZATION (PCA)")
print("="*60)

if n_components_90 >= 2:
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(f'Cluster Analysis (K={optimal_k_pca}) - PCA Approach', 
                 fontsize=15, fontweight='bold', y=0.995)
    
    # Plot 1: PCA space (PC1 vs PC2)
    scatter1 = axes[0, 0].scatter(pca_transformed_data[:, 0], pca_transformed_data[:, 1], 
                                  c=cluster_labels_pca, cmap='viridis', s=80, 
                                  alpha=0.6, edgecolors='black')
    axes[0, 0].set_xlabel(f'PC1 ({explained_variance[0]*100:.1f}%)', fontsize=9)
    axes[0, 0].set_ylabel(f'PC2 ({explained_variance[1]*100:.1f}%)', fontsize=9)
    axes[0, 0].set_title('Clusters in PCA Space', fontsize=10, fontweight='bold', pad=12)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(labelsize=8)
    cbar1 = plt.colorbar(scatter1, ax=axes[0, 0])
    cbar1.set_label('Cluster', fontsize=8)
    cbar1.ax.tick_params(labelsize=7)
    
    # Add cluster centers
    centers = kmeans_pca_final.cluster_centers_
    axes[0, 0].scatter(centers[:, 0], centers[:, 1], c='red', s=200, 
                      alpha=0.8, edgecolors='black', marker='X', label='Centroids', linewidths=1.5)
    axes[0, 0].legend(fontsize=8, loc='best')
    
    # Plot 2: Original space - Income vs Spending
    scatter2 = axes[0, 1].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                                  c=cluster_labels_pca, cmap='viridis', s=80, 
                                  alpha=0.6, edgecolors='black')
    axes[0, 1].set_xlabel('Annual Income (k$)', fontsize=9)
    axes[0, 1].set_ylabel('Spending Score (1-100)', fontsize=9)
    axes[0, 1].set_title('Income vs Spending\n(PCA Clusters)', fontsize=10, fontweight='bold', pad=12)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(labelsize=8)
    cbar2 = plt.colorbar(scatter2, ax=axes[0, 1])
    cbar2.set_label('Cluster', fontsize=8)
    cbar2.ax.tick_params(labelsize=7)
    
    # Plot 3: Original space - Age vs Spending
    scatter3 = axes[1, 0].scatter(df['Age'], df['Spending Score (1-100)'], 
                                  c=cluster_labels_pca, cmap='viridis', s=80, 
                                  alpha=0.6, edgecolors='black')
    axes[1, 0].set_xlabel('Age', fontsize=9)
    axes[1, 0].set_ylabel('Spending Score (1-100)', fontsize=9)
    axes[1, 0].set_title('Age vs Spending\n(PCA Clusters)', fontsize=10, fontweight='bold', pad=12)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(labelsize=8)
    cbar3 = plt.colorbar(scatter3, ax=axes[1, 0])
    cbar3.set_label('Cluster', fontsize=8)
    cbar3.ax.tick_params(labelsize=7)
    
    # Plot 4: Cluster characteristics comparison
    cluster_summary_pca = df.groupby('Cluster_PCA')[['Age', 'Annual Income (k$)', 
                                                       'Spending Score (1-100)']].mean()
    x_pos = np.arange(len(cluster_summary_pca))
    width = 0.25
    
    axes[1, 1].bar(x_pos - width, cluster_summary_pca['Age'], width, 
                   label='Age', color='#95E1D3', edgecolor='black', linewidth=0.5)
    axes[1, 1].bar(x_pos, cluster_summary_pca['Annual Income (k$)'], width, 
                   label='Income', color='#F38181', edgecolor='black', linewidth=0.5)
    axes[1, 1].bar(x_pos + width, cluster_summary_pca['Spending Score (1-100)'], width, 
                   label='Spending', color='#AA96DA', edgecolor='black', linewidth=0.5)
    axes[1, 1].set_xlabel('Cluster', fontsize=9)
    axes[1, 1].set_ylabel('Average Value', fontsize=9)
    axes[1, 1].set_title('Cluster Characteristics\n(PCA)', fontsize=10, fontweight='bold', pad=12)
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels([f'C{i}' for i in range(optimal_k_pca)], fontsize=8)
    axes[1, 1].tick_params(labelsize=8)
    axes[1, 1].legend(fontsize=8, loc='upper left')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.show()

# Print cluster statistics for PCA
print("\nCluster Statistics (PCA Approach - Original Scale):")
print("="*60)
for i in range(optimal_k_pca):
    cluster_data = df[df['Cluster_PCA'] == i]
    print(f"\nCluster {i} (n={len(cluster_data)}):")
    print(f"  Age: {cluster_data['Age'].mean():.1f} ± {cluster_data['Age'].std():.1f}")
    print(f"  Income: {cluster_data['Annual Income (k$)'].mean():.1f} ± {cluster_data['Annual Income (k$)'].std():.1f}")
    print(f"  Spending: {cluster_data['Spending Score (1-100)'].mean():.1f} ± {cluster_data['Spending Score (1-100)'].std():.1f}")
    print(f"  {gender_col}: {cluster_data[gender_col].value_counts().to_dict()}")

print("\n" + "="*60)
print("APPROACH 2 COMPLETED SUCCESSFULLY!")
print("="*60)

# ============================================
# 4. COMPARATIVE ANALYSIS AND SEGMENT PROFILING
# ============================================

print("\n" + "="*60)
print("4. COMPARATIVE ANALYSIS AND SEGMENT PROFILING")
print("="*60)

# ============================================
# 4a. VISUALIZE AND COMPARE CLUSTERS
# ============================================

print("\n4a. Visualize and Compare Clusters")
print("-" * 60)

print("\nCluster labels have been added to the original DataFrame:")
print(f"  - 'Cluster': from high-dimensional clustering (K={optimal_k})")
print(f"  - 'Cluster_PCA': from PCA-based clustering (K={optimal_k_pca})")

# Side-by-side comparison visualization
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle('Comparative Analysis: High-Dimensional vs PCA-Based Clustering', 
             fontsize=16, fontweight='bold')

# Left plot: High-dimensional clustering
scatter1 = axes[0].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                          c=df['Cluster'], cmap='viridis', s=100, alpha=0.7, 
                          edgecolors='black', linewidth=0.5)
axes[0].set_xlabel('Annual Income (k$)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Spending Score (1-100)', fontsize=12, fontweight='bold')
axes[0].set_title(f'High-Dimensional Clustering (K={optimal_k})', 
                 fontsize=13, fontweight='bold', pad=12)
axes[0].grid(True, alpha=0.3)
axes[0].tick_params(labelsize=10)
cbar1 = plt.colorbar(scatter1, ax=axes[0])
cbar1.set_label('Cluster', fontsize=10, fontweight='bold')
cbar1.ax.tick_params(labelsize=9)

# Right plot: PCA-based clustering
scatter2 = axes[1].scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], 
                          c=df['Cluster_PCA'], cmap='viridis', s=100, alpha=0.7, 
                          edgecolors='black', linewidth=0.5)
axes[1].set_xlabel('Annual Income (k$)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Spending Score (1-100)', fontsize=12, fontweight='bold')
axes[1].set_title(f'PCA-Based Clustering (K={optimal_k_pca})', 
                 fontsize=13, fontweight='bold', pad=12)
axes[1].grid(True, alpha=0.3)
axes[1].tick_params(labelsize=10)
cbar2 = plt.colorbar(scatter2, ax=axes[1])
cbar2.set_label('Cluster', fontsize=10, fontweight='bold')
cbar2.ax.tick_params(labelsize=9)

plt.tight_layout()
plt.show()

# ============================================
# 4b. CUSTOMER SEGMENT PROFILING
# ============================================

print("\n" + "="*60)
print("4b. Customer Segment Profiling")
print("="*60)

# i. Choose the better clustering result
print("\ni. Choosing the Better Clustering Result")
print("-" * 60)

print(f"\nComparison of both approaches:")
print(f"  High-Dimensional Clustering:")
print(f"    - Number of clusters: {optimal_k}")
print(f"    - Silhouette Score: {final_silhouette:.4f}")
print(f"    - Uses all features (Age, Income, Spending, Gender)")
print(f"\n  PCA-Based Clustering:")
print(f"    - Number of clusters: {optimal_k_pca}")
print(f"    - Silhouette Score: {final_silhouette_pca:.4f}")
print(f"    - Uses {n_components_90} principal components ({cumulative_variance[n_components_90-1]*100:.1f}% variance)")

# Determine which is better based on silhouette score
if final_silhouette > final_silhouette_pca:
    chosen_approach = "High-Dimensional"
    chosen_cluster_col = "Cluster"
    chosen_k = optimal_k
    chosen_score = final_silhouette
else:
    chosen_approach = "PCA-Based"
    chosen_cluster_col = "Cluster_PCA"
    chosen_k = optimal_k_pca
    chosen_score = final_silhouette_pca

print(f"\n{'*'*60}")
print(f"CHOSEN APPROACH: {chosen_approach} Clustering")
print(f"{'*'*60}")
print(f"\nReason: Higher Silhouette Score ({chosen_score:.4f})")
print(f"This indicates better-defined and more separated clusters.")

# ii. Calculate cluster profiles
print("\n" + "-" * 60)
print("ii. Cluster Profiles (Mean Values)")
print("-" * 60)

cluster_profiles = df.groupby(chosen_cluster_col)[['Age', 'Annual Income (k$)', 
                                                     'Spending Score (1-100)']].agg(['mean', 'std'])

print("\nDetailed Statistics by Cluster:")
print("="*80)
for i in range(chosen_k):
    cluster_data = df[df[chosen_cluster_col] == i]
    print(f"\nCluster {i} (N={len(cluster_data)} customers, {len(cluster_data)/len(df)*100:.1f}%):")
    print(f"  Age:              {cluster_data['Age'].mean():.1f} ± {cluster_data['Age'].std():.1f} years")
    print(f"  Annual Income:    ${cluster_data['Annual Income (k$)'].mean():.1f}k ± ${cluster_data['Annual Income (k$)'].std():.1f}k")
    print(f"  Spending Score:   {cluster_data['Spending Score (1-100)'].mean():.1f} ± {cluster_data['Spending Score (1-100)'].std():.1f}")
    print(f"  Gender Distribution: {cluster_data[gender_col].value_counts().to_dict()}")

# iii. Create customer personas
print("\n" + "="*60)
print("iii. Customer Segment Personas")
print("="*60)

# Create personas based on cluster characteristics
personas = {}

for i in range(chosen_k):
    cluster_data = df[df[chosen_cluster_col] == i]
    avg_age = cluster_data['Age'].mean()
    avg_income = cluster_data['Annual Income (k$)'].mean()
    avg_spending = cluster_data['Spending Score (1-100)'].mean()
    
    # Define persona based on characteristics
    # Age categories: Young (<30), Middle (30-50), Mature (>50)
    # Income categories: Low (<40), Medium (40-70), High (>70)
    # Spending categories: Low (<40), Medium (40-60), High (>60)
    
    age_cat = "Young" if avg_age < 30 else ("Middle-Aged" if avg_age < 50 else "Mature")
    income_cat = "Low-Income" if avg_income < 40 else ("Middle-Income" if avg_income < 70 else "High-Income")
    spending_cat = "Low Spenders" if avg_spending < 40 else ("Moderate Spenders" if avg_spending < 60 else "High Spenders")
    
    # Create descriptive persona names
    if avg_income > 70 and avg_spending > 60:
        persona_name = "Premium Customers"
        description = "High earners with high spending - ideal target for premium products"
    elif avg_income > 70 and avg_spending < 40:
        persona_name = "Careful High-Earners"
        description = "High income but conservative spending - need targeted promotions"
    elif avg_income < 40 and avg_spending > 60:
        persona_name = "Aspirational Shoppers"
        description = "Lower income but high spending - price-sensitive but engaged"
    elif avg_income < 40 and avg_spending < 40:
        persona_name = "Budget-Conscious Segment"
        description = "Lower income and spending - focus on value offerings"
    elif avg_spending > 60:
        persona_name = "Enthusiastic Shoppers"
        description = "High spending regardless of income - loyal customer base"
    elif avg_spending < 40:
        persona_name = "Selective Buyers"
        description = "Low spending patterns - need engagement strategies"
    else:
        persona_name = f"{age_cat} {spending_cat}"
        description = f"{income_cat} group with moderate engagement"
    
    personas[i] = {
        'name': persona_name,
        'description': description,
        'age': avg_age,
        'income': avg_income,
        'spending': avg_spending,
        'size': len(cluster_data),
        'percentage': len(cluster_data)/len(df)*100
    }

# Display personas
print("\nCustomer Personas:")
print("="*60)
for cluster_id, persona in personas.items():
    print(f"\n{'='*60}")
    print(f"CLUSTER {cluster_id}: {persona['name'].upper()}")
    print(f"{'='*60}")
    print(f"Description: {persona['description']}")
    print(f"\nProfile:")
    print(f"  • Average Age:           {persona['age']:.1f} years")
    print(f"  • Average Annual Income: ${persona['income']:.1f}k")
    print(f"  • Average Spending Score: {persona['spending']:.1f}/100")
    print(f"  • Segment Size:          {persona['size']} customers ({persona['percentage']:.1f}% of total)")
    
    # Marketing recommendations
    print(f"\nMarketing Recommendations:")
    if persona['income'] > 70 and persona['spending'] > 60:
        print("  - Target with premium/luxury products")
        print("  - Emphasize quality and exclusivity")
        print("  - Offer VIP programs and personalized service")
    elif persona['income'] > 70 and persona['spending'] < 40:
        print("  - Focus on value proposition and ROI")
        print("  - Use targeted discounts to increase engagement")
        print("  - Highlight durability and long-term benefits")
    elif persona['income'] < 40 and persona['spending'] > 60:
        print("  - Offer flexible payment options")
        print("  - Create loyalty programs with rewards")
        print("  - Maintain competitive pricing")
    elif persona['income'] < 40 and persona['spending'] < 40:
        print("  - Focus on basic value offerings")
        print("  - Provide bundle deals and discounts")
        print("  - Build trust through consistent quality")
    elif persona['spending'] > 60:
        print("  - Nurture loyalty with exclusive offers")
        print("  - Cross-sell and upsell opportunities")
        print("  - Engage through personalized marketing")
    else:
        print("  - Re-engagement campaigns needed")
        print("  - Survey to understand barriers to spending")
        print("  - Test different promotional strategies")

# Visualization of personas
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle(f'Customer Segment Personas - {chosen_approach} Clustering', 
             fontsize=16, fontweight='bold')

# Plot 1: Scatter with persona labels
colors = plt.cm.viridis(np.linspace(0, 1, chosen_k))
for i in range(chosen_k):
    cluster_data = df[df[chosen_cluster_col] == i]
    axes[0].scatter(cluster_data['Annual Income (k$)'], 
                   cluster_data['Spending Score (1-100)'],
                   c=[colors[i]], label=f"{personas[i]['name']}", 
                   s=100, alpha=0.7, edgecolors='black', linewidth=0.5)

axes[0].set_xlabel('Annual Income (k$)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Spending Score (1-100)', fontsize=12, fontweight='bold')
axes[0].set_title('Customer Segments by Income & Spending', fontsize=13, fontweight='bold', pad=12)
axes[0].legend(fontsize=9, loc='best', framealpha=0.9)
axes[0].grid(True, alpha=0.3)
axes[0].tick_params(labelsize=10)

# Plot 2: Segment sizes
segment_names = [personas[i]['name'] for i in range(chosen_k)]
segment_sizes = [personas[i]['size'] for i in range(chosen_k)]

bars = axes[1].bar(range(chosen_k), segment_sizes, color=colors, 
                   edgecolor='black', linewidth=1, alpha=0.8)
axes[1].set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Number of Customers', fontsize=12, fontweight='bold')
axes[1].set_title('Segment Size Distribution', fontsize=13, fontweight='bold', pad=12)
axes[1].set_xticks(range(chosen_k))
axes[1].set_xticklabels([f'C{i}' for i in range(chosen_k)], fontsize=10)
axes[1].tick_params(labelsize=10)
axes[1].grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (bar, size, pct) in enumerate(zip(bars, segment_sizes, 
                                          [personas[j]['percentage'] for j in range(chosen_k)])):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{size}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("CUSTOMER SEGMENT PROFILING COMPLETED!")
print("="*60)

print("\n" + "="*60)
print("ANALYSIS COMPLETED!")
print("="*60)