import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=== AI Assignment #2: Titanic EDA Analysis ===\n")

# =====================================================
# 1. DATA LOADING AND INITIAL INSPECTION
# =====================================================

print("1. DATA LOADING AND INITIAL INSPECTION")
print("="*50)

# Load the Titanic dataset from Seaborn
titanic = sns.load_dataset('titanic')

# Display first 5 rows
print("First 5 rows of the dataset:")
print(titanic.head())

print("\n" + "="*30)
print("Dataset Information:")
titanic.info()

print("\n" + "="*30)
print("Descriptive Statistics (All Columns):")
print(titanic.describe(include='all'))

print(f"\nDataset Shape: {titanic.shape}")
print(f"Missing Values by Column:")
print(titanic.isnull().sum())

# =====================================================
# 2. DATA CLEANING AND DESCRIPTIVE ANALYSIS
# =====================================================

print("\n\n2. DATA CLEANING AND DESCRIPTIVE ANALYSIS")
print("="*50)

# 2a. Impute missing ages using median age by pclass
print("2a. Imputing missing ages using median by passenger class:")

# Calculate median age for each pclass
median_ages_by_class = titanic.groupby('pclass')['age'].median()
print("Median ages by passenger class:")
print(median_ages_by_class)

# Create a copy for cleaning
titanic_cleaned = titanic.copy()

# Impute missing ages
for pclass in titanic_cleaned['pclass'].unique():
    mask = (titanic_cleaned['pclass'] == pclass) & (titanic_cleaned['age'].isnull())
    titanic_cleaned.loc[mask, 'age'] = median_ages_by_class[pclass]

print(f"\nMissing values in 'age' after imputation: {titanic_cleaned['age'].isnull().sum()}")

# 2b. Identify outliers in fare using IQR method
print("\n2b. Identifying outliers in 'fare' using IQR method:")

# Calculate Q1, Q3, and IQR
Q1 = titanic_cleaned['fare'].quantile(0.25)
Q3 = titanic_cleaned['fare'].quantile(0.75)
IQR = Q3 - Q1

# Define outlier boundaries
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Identify outliers
outliers_mask = (titanic_cleaned['fare'] < lower_bound) | (titanic_cleaned['fare'] > upper_bound)
num_outliers = outliers_mask.sum()

print(f"Q1: {Q1:.2f}")
print(f"Q3: {Q3:.2f}")
print(f"IQR: {IQR:.2f}")
print(f"Lower bound: {lower_bound:.2f}")
print(f"Upper bound: {upper_bound:.2f}")
print(f"Number of outliers in 'fare': {num_outliers}")
print(f"Percentage of outliers: {(num_outliers/len(titanic_cleaned))*100:.2f}%")

# =====================================================
# 3. FEATURE ENGINEERING & LINEAR ALGEBRA APPLICATION
# =====================================================

print("\n\n3. FEATURE ENGINEERING & LINEAR ALGEBRA APPLICATION")
print("="*50)

# 3a. Engineer FamilySize feature
print("3a. Creating FamilySize feature:")
titanic_cleaned['FamilySize'] = titanic_cleaned['sibsp'] + titanic_cleaned['parch'] + 1

print("FamilySize distribution:")
print(titanic_cleaned['FamilySize'].value_counts().sort_index())

# 3b. Create DataFrame with specific columns and convert to NumPy matrix
print("\n3b. Creating feature matrix:")
feature_columns = ['age', 'fare', 'FamilySize']
feature_df = titanic_cleaned[feature_columns].copy()

# Convert to NumPy matrix
feature_matrix = feature_df.values
print(f"Feature matrix shape: {feature_matrix.shape}")
print(f"First 5 rows of feature matrix:")
print(feature_matrix[:5])

# 3c. CHALLENGE: Manual feature scaling (standardization) using NumPy
print("\n3c. CHALLENGE: Manual feature scaling using NumPy operations:")

# Calculate mean and std for each column
means = np.mean(feature_matrix, axis=0)
stds = np.std(feature_matrix, axis=0)

print(f"Original means: {means}")
print(f"Original standard deviations: {stds}")

# Apply standardization formula Z = (X - μ) / σ using NumPy broadcasting
standardized_matrix = (feature_matrix - means) / stds

# Verify standardization
new_means = np.mean(standardized_matrix, axis=0)
new_stds = np.std(standardized_matrix, axis=0)

print(f"Standardized means (should be ~0): {new_means}")
print(f"Standardized standard deviations (should be ~1): {new_stds}")

print("\nFirst 5 rows of standardized matrix:")
print(standardized_matrix[:5])

# =====================================================
# 4. ADVANCED VISUALIZATION & RELATIONSHIP ANALYSIS
# =====================================================

print("\n\n4. ADVANCED VISUALIZATION & RELATIONSHIP ANALYSIS")
print("="*50)

# 4a. Violin plot: Age distribution by sex and survival
print("4a. Creating violin plot for age distribution by sex and survival:")

plt.figure(figsize=(12, 8))
sns.violinplot(data=titanic_cleaned, x='sex', y='age', hue='survived', 
               split=True, palette={0: "lightcoral", 1: "lightblue"})
plt.title('Age Distribution by Sex and Survival Status', fontsize=16, fontweight='bold')
plt.xlabel('Sex', fontsize=12)
plt.ylabel('Age (Years)', fontsize=12)
plt.legend(title='Survived', labels=['No', 'Yes'])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# 4b. Correlation heatmap
print("\n4b. Creating correlation heatmap:")

# Select numerical columns for correlation analysis
correlation_columns = ['pclass', 'age', 'fare', 'FamilySize', 'survived']
correlation_matrix = titanic_cleaned[correlation_columns].corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation_matrix))
sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0,
            fmt='.3f', linewidths=0.5, cbar_kws={"shrink": 0.8},
            mask=mask)
plt.title('Correlation Matrix of Titanic Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

print("Correlation matrix:")
print(correlation_matrix.round(3))

# 4c. CHALLENGE: Multi-faceted lmplot
print("\n4c. CHALLENGE: Creating multi-faceted scatter plot with lmplot:")

# Create the lmplot with facets
g = sns.lmplot(data=titanic_cleaned, x='age', y='fare', hue='survived',
               col='pclass', col_wrap=3, palette={0: "red", 1: "blue"},
               scatter_kws={'alpha': 0.6}, height=5, aspect=0.8)

# Customize the plot
g.fig.suptitle('Age vs Fare by Passenger Class and Survival Status', 
               fontsize=16, fontweight='bold', y=1.02)
for ax in g.axes.flat:
    ax.set_xlabel('Age (Years)')
    ax.set_ylabel('Fare')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# =====================================================
# 5. SAVE FINAl
# =====================================================

print("\n\n5. SAVING FINAL RESULTS")
print("="*50)

# 5a. Save cleaned and engineered DataFrame
print("5a. Saving cleaned and engineered DataFrame:")
titanic_cleaned.to_csv('titanic_cleaned_engineered.csv', index=False)
print("Saved: titanic_cleaned_engineered.csv")

# 5b. Correlation heatmap
print("Saved: correlation_heatmap.png")

# =====================================================
# ADDITIONAL INSIGHTS AND SUMMARY STATISTICS
# =====================================================

print("\n\nADDITIONAL INSIGHTS AND SUMMARY STATISTICS")
print("="*50)

print("Summary of key findings:")
print(f"• Total passengers: {len(titanic_cleaned)}")
print(f"• Overall survival rate: {titanic_cleaned['survived'].mean():.3f} ({titanic_cleaned['survived'].mean()*100:.1f}%)")
print(f"• Missing values imputed in 'age': {titanic['age'].isnull().sum()}")
print(f"• Outliers identified in 'fare': {num_outliers}")

print("\nSurvival rates by key features:")
survival_by_class = titanic_cleaned.groupby('pclass')['survived'].mean()
survival_by_sex = titanic_cleaned.groupby('sex')['survived'].mean()
survival_by_familysize = titanic_cleaned.groupby('FamilySize')['survived'].mean()

print("By passenger class:")
for pclass, rate in survival_by_class.items():
    print(f"  Class {pclass}: {rate:.3f} ({rate*100:.1f}%)")

print("By sex:")
for sex, rate in survival_by_sex.items():
    print(f"  {sex.capitalize()}: {rate:.3f} ({rate*100:.1f}%)")

print("By family size:")
for size, rate in survival_by_familysize.items():
    print(f"  Size {size}: {rate:.3f} ({rate*100:.1f}%)")

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print("="*50)