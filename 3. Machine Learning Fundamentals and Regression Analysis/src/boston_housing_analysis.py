import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi tampilan
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

print("="*60)
print("TUGAS AI #3: ANALISIS DATASET BOSTON HOUSING")
print("="*60)

# =====================================================
# 1. DATA LOADING DAN INITIAL INSPECTION
# =====================================================

print("\n1. PEMUATAN DATA DAN INSPEKSI AWAL")
print("-" * 50)

# Load dataset
df = pd.read_csv('HousingData.csv')

print("Dataset berhasil dimuat!")
print(f"Dimensi dataset: {df.shape}")

# Tampilkan 5 baris pertama
print("\n5 Baris Pertama Dataset:")
print(df.head())

# Informasi dataset
print("\nInformasi Dataset:")
print(df.info())

# Statistik deskriptif
print("\nStatistik Deskriptif:")
print(df.describe())

# Cek missing values
print(f"\nMissing Values per Column:")
missing_values = df.isnull().sum()
print(missing_values)
print(f"\nTotal missing values: {missing_values.sum()}")

# PENTING: Tangani missing values sebelum melanjutkan
if missing_values.sum() > 0:
    print("\n🚨 MENANGANI MISSING VALUES...")
    
    # Opsi 1: Fill missing values dengan median untuk numerical columns
    # Lebih robust untuk dataset dengan outliers
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"   - {col}: {missing_values[col]} missing values diisi dengan median ({median_val:.2f})")
    
    # Verifikasi tidak ada missing values lagi
    print(f"\nSetelah handling - Total missing values: {df.isnull().sum().sum()}")
else:
    print("\n✅ Tidak ada missing values dalam dataset.")

# =====================================================
# 2. DISTRIBUTION AND RELATIONSHIP ANALYSIS
# =====================================================

print("\n2. ANALISIS DISTRIBUSI DAN HUBUNGAN")
print("-" * 50)

# Visualisasi distribusi MEDV
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histogram
axes[0].hist(df['MEDV'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[0].set_title('Distribusi MEDV (Median Home Value)')
axes[0].set_xlabel('MEDV')
axes[0].set_ylabel('Frekuensi')

# Box plot
axes[1].boxplot(df['MEDV'])
axes[1].set_title('Box Plot MEDV')
axes[1].set_ylabel('MEDV')

plt.tight_layout()
plt.show()

# Analisis skewness dan outliers
skewness = df['MEDV'].skew()
Q1 = df['MEDV'].quantile(0.25)
Q3 = df['MEDV'].quantile(0.75)
IQR = Q3 - Q1
outlier_count = ((df['MEDV'] < (Q1 - 1.5 * IQR)) | (df['MEDV'] > (Q3 + 1.5 * IQR))).sum()

print(f"\nAnalisis MEDV:")
print(f"Skewness: {skewness:.3f}")
print(f"Jumlah outlier (metode IQR): {outlier_count}")
print(f"Interpretasi skewness: {'Right-skewed' if skewness > 0 else 'Left-skewed' if skewness < 0 else 'Symmetric'}")

# Scatter plots untuk RM dan LSTAT
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# MEDV vs RM
axes[0].scatter(df['RM'], df['MEDV'], alpha=0.6, color='green')
axes[0].set_xlabel('RM (Average number of rooms)')
axes[0].set_ylabel('MEDV (Median Home Value)')
axes[0].set_title('MEDV vs RM')

# MEDV vs LSTAT
axes[1].scatter(df['LSTAT'], df['MEDV'], alpha=0.6, color='red')
axes[1].set_xlabel('LSTAT (% Lower Status Population)')
axes[1].set_ylabel('MEDV (Median Home Value)')
axes[1].set_title('MEDV vs LSTAT')

plt.tight_layout()
plt.show()

# Heatmap korelasi
plt.figure(figsize=(12, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Heatmap Korelasi Semua Fitur')
plt.tight_layout()
plt.show()

# Top 3 korelasi dengan MEDV
medv_correlations = correlation_matrix['MEDV'].abs().sort_values(ascending=False)
top_3_features = medv_correlations[1:4]  # Exclude MEDV itself

print(f"\nTop 3 Fitur dengan Korelasi Terkuat terhadap MEDV:")
for i, (feature, corr) in enumerate(top_3_features.items(), 1):
    original_corr = correlation_matrix['MEDV'][feature]
    print(f"{i}. {feature}: {original_corr:.3f} ({'positif' if original_corr > 0 else 'negatif'})")

# =====================================================
# 3. ADVANCED PREPROCESSING AND FEATURE ENGINEERING
# =====================================================

print("\n3. PREPROCESSING LANJUTAN DAN FEATURE ENGINEERING")
print("-" * 50)

# Pisahkan features dan target
X = df.drop('MEDV', axis=1)
y = df['MEDV']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Cap outliers di y_train pada persentil 95
percentile_95 = np.percentile(y_train, 95)
y_train_capped = y_train.copy()
outliers_capped = (y_train_capped > percentile_95).sum()
y_train_capped = np.where(y_train_capped > percentile_95, percentile_95, y_train_capped)

print(f"\nOutlier Capping:")
print(f"95th percentile value: {percentile_95:.2f}")
print(f"Jumlah nilai yang di-cap: {outliers_capped}")

# StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nStandardization completed:")
print(f"Mean X_train_scaled: {X_train_scaled.mean():.6f}")
print(f"Std X_train_scaled: {X_train_scaled.std():.6f}")

# =====================================================
# 4. MODELING, EVALUATION, AND ASSUMPTION CHECKING
# =====================================================

print("\n4. PEMODELAN, EVALUASI, DAN PENGECEKAN ASUMSI")
print("-" * 50)

# Fungsi evaluasi
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"MAE: {mae:.3f}")
    print(f"MSE: {mse:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R²: {r2:.3f}")
    
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2}

# A. MODEL BASELINE - LINEAR REGRESSION
print("\nA. MODEL BASELINE - LINEAR REGRESSION")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_capped)
lr_pred = lr_model.predict(X_test_scaled)
lr_metrics = evaluate_model(y_test, lr_pred, "Linear Regression")

# B. PENGECEKAN ASUMSI MODEL
print("\nB. PENGECEKAN ASUMSI MODEL")

# Hitung residuals
residuals = y_test - lr_pred

# Plot residual
plt.figure(figsize=(10, 6))
plt.scatter(lr_pred, residuals, alpha=0.6, color='blue')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot - Linear Regression')
plt.grid(True, alpha=0.3)

# Simpan plot
plt.savefig('residual_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nResidual Analysis:")
print(f"Mean of residuals: {residuals.mean():.6f}")
print(f"Std of residuals: {residuals.std():.3f}")

# C. MODEL REFINEMENT - RIDGE REGRESSION
print("\nC. MODEL REFINEMENT - RIDGE REGRESSION")
ridge_model = Ridge(alpha=1.0, random_state=42)
ridge_model.fit(X_train_scaled, y_train_capped)
ridge_pred = ridge_model.predict(X_test_scaled)
ridge_metrics = evaluate_model(y_test, ridge_pred, "Ridge Regression")

# =====================================================
# 5. ANALISIS AKHIR
# =====================================================

print("\n5. ANALISIS AKHIR")
print("-" * 50)

# A. PERBANDINGAN MODEL
comparison_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Ridge Regression'],
    'R²': [lr_metrics['R2'], ridge_metrics['R2']],
    'RMSE': [lr_metrics['RMSE'], ridge_metrics['RMSE']]
})

print("\nPerbandingan Performance Model:")
print(comparison_df)

# Simpan ke CSV
comparison_df.to_csv('model_performance_comparison.csv', index=False)
print("\nFile 'model_performance_comparison.csv' telah disimpan.")

# B. ANALISIS KOEFISIEN MODEL TERBAIK
best_model = ridge_model if ridge_metrics['R2'] > lr_metrics['R2'] else lr_model
best_model_name = "Ridge Regression" if ridge_metrics['R2'] > lr_metrics['R2'] else "Linear Regression"

print(f"\nModel Terbaik: {best_model_name}")

# Koefisien
feature_names = X.columns
coefficients = best_model.coef_

coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients
}).sort_values('Coefficient', key=abs, ascending=False)

print(f"\nKoefisien Model {best_model_name}:")
print(coef_df)

# Koefisien terbesar
max_positive_coef = coef_df[coef_df['Coefficient'] > 0].iloc[0] if any(coef_df['Coefficient'] > 0) else None
max_negative_coef = coef_df[coef_df['Coefficient'] < 0].iloc[0] if any(coef_df['Coefficient'] < 0) else None

print(f"\nInterpretasi Koefisien:")
if max_positive_coef is not None:
    print(f"Koefisien positif terbesar: {max_positive_coef['Feature']} = {max_positive_coef['Coefficient']:.3f}")
    print(f"  → Setiap peningkatan 1 unit pada {max_positive_coef['Feature']} akan meningkatkan MEDV sebesar {max_positive_coef['Coefficient']:.3f}")

if max_negative_coef is not None:
    print(f"Koefisien negatif terbesar: {max_negative_coef['Feature']} = {max_negative_coef['Coefficient']:.3f}")
    print(f"  → Setiap peningkatan 1 unit pada {max_negative_coef['Feature']} akan menurunkan MEDV sebesar {abs(max_negative_coef['Coefficient']):.3f}")

print("\n" + "="*60)
print("ANALISIS SELESAI - Files yang dihasilkan:")
print("1. residual_plot.png")
print("2. model_performance_comparison.csv")
print("="*60)