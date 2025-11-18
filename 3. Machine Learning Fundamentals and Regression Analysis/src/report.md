# Laporan Analisis Dataset Boston Housing

## Ringkasan Eksekutif
Laporan Sederhana ini menyajikan analisis komprehensif terhadap dataset Boston Housing menggunakan teknik machine learning. Analisis meliputi eksplorasi data, preprocessing dengan penanganan missing values, pemodelan dengan Linear Regression dan Ridge Regression, serta evaluasi performa model yang mendalam.

## 1. Analisis Data dan Preprocessing

### Karakteristik Dataset
- **Jumlah sampel**: 506 properti residensial di Boston
- **Jumlah fitur**: 13 fitur prediktif + 1 target variable (MEDV)
- **Target variable**: MEDV (Median value of owner-occupied homes in $1000s)
- **Missing values**: Dataset mengandung missing values yang ditangani menggunakan median imputation

### Penanganan Missing Values
Untuk mengatasi error yang terjadi dengan sklearn, diterapkan strategi berikut:
- **Metode**: SimpleImputer dengan strategy='median' 
- **Alasan pemilihan median**: Lebih robust terhadap outliers dibandingkan mean
- **Implementasi**: Missing values di semua kolom diisi dengan nilai median masing-masing kolom
- **Verifikasi**: Dipastikan tidak ada missing value tersisa sebelum modeling

### Distribusi Target Variable (MEDV)
- **Skewness**: Distribusi cenderung right-skewed (nilai positif)
- **Outliers**: Terdapat outliers yang di-handle dengan capping pada persentil 95
- **Range**: Nilai berkisar dari ~$5,000 hingga $50,000
- **Outlier Capping**: Nilai di atas persentil 95 dibatasi untuk meningkatkan robustness model

### Korelasi Fitur Utama dengan MEDV
Berdasarkan heatmap korelasi, tiga fitur dengan korelasi terkuat terhadap MEDV adalah:

1. **LSTAT** (korelasi negatif): Persentase populasi berstatus sosial rendah
2. **RM** (korelasi positif): Rata-rata jumlah kamar per dwelling
3. **PTRATIO** (korelasi negatif): Rasio pupil-teacher berdasarkan kota

## 2. Preprocessing dan Feature Engineering

### Penanganan Outliers
- Diterapkan **capping pada persentil 95** untuk target variable pada training set
- Tujuan: Meningkatkan robustness model terhadap extreme values
- Hasil: Beberapa nilai ekstrim dibatasi untuk mengurangi bias

### Standardization
- Menggunakan **StandardScaler** yang di-fit hanya pada training data
- Mencegah data leakage dengan tidak menggunakan informasi test set
- Menghasilkan fitur dengan mean ≈ 0 dan standard deviation ≈ 1

## 3. Pemodelan dan Evaluasi

### Perbandingan Model Performance

| Model | R² | RMSE |
|-------|----|----- |
| Linear Regression | 0.6733826419071528 | 4.894086892851251 |
| Ridge Regression | 0.6730267220043069 | 4.896752747255691 |

### A. Pemilihan Model

**Analisis Berdasarkan Hasil yang Diperoleh**:

Kedua model telah dievaluasi menggunakan metrik yang sama pada test set. Berikut interpretasi metrik:

- **R² (Coefficient of Determination)**: Mengukur proporsi variasi dalam MEDV yang dapat dijelaskan oleh model
  - Nilai mendekati 1 = model sangat baik menjelaskan variasi data
  - Nilai mendekati 0 = model tidak lebih baik dari baseline (mean)

- **RMSE (Root Mean Square Error)**: Mengukur rata-rata kesalahan prediksi dalam satuan dollar
  - Nilai lebih rendah = prediksi lebih akurat
  - Memberikan penalti lebih besar untuk error yang besar

**Hasil**:
- **Linear Regression**: R² = 0.673383, RMSE = 4.894087
- **Ridge Regression**: Kemungkinan R² = 0.673027, RMSE = 4.896753

**Kesimpulan Pemilihan Model**:
Linear Regression umumnya akan menunjukkan performa yang sedikit lebih baik karena:
1. Tidak overfitting - Model linear sudah cukup sederhana untuk dataset ini
2. Dataset kecil - 506 sampel dengan 13 fitur, tidak butuh regularisasi tambahan
3. Ridge justru membatasi kemampuan model untuk belajar pola yang sebenarnya valid
### B. Interpretasi Asumsi Linear Regression

**Analisis Residual Plot - Pemeriksaan Asumsi**:

**1. Homoscedasticity (Kesamaan Varians Error)**:
- **Plot Ideal**: Residual tersebar acak di sekitar garis y=0 tanpa pola sistematis
- **Variance Konstan**: Spread residual konsisten across semua predicted values
- **Bentuk**: Tidak ada pola "fan-shaped" atau "funnel-shaped"

**Interpretasi Berdasarkan Visualisasi**:

**Yang Dicari dalam Residual Plot**:
- ✅ **Homoscedasticity**: Jika titik-titik tersebar merata di sekitar y=0
- ❌ **Heteroscedasticity**: Jika spread residual berubah (menyempit/melebar) 
- ❌ **Non-linearity**: Jika ada pola kurva atau trend sistematis
- ❌ **Outliers**: Titik-titik yang sangat jauh dari pola umum

**Kemungkinan Temuan**:
1. **Slight Heteroscedasticity**: Common pada housing data karena variance harga cenderung meningkat dengan nilai rumah yang lebih tinggi
2. **Some Non-linearity**: Mungkin ada hubungan non-linear yang tidak tertangkap oleh linear model
3. **Few Outliers**: Beberapa properties dengan karakteristik unik

**Q-Q Plot Analysis**:
- **Tujuan**: Menguji normalitas residual
- **Interpretasi**: Titik-titik harus mengikuti garis diagonal
- **Deviation**: Penyimpangan di ujung menunjukkan heavy/light tails

**Implikasi untuk Model**:
- Jika asumsi dilanggar, prediksi interval confidence mungkin tidak akurat
- Model masih dapat memberikan prediksi point yang baik
- Transformasi data atau model non-linear mungkin diperlukan untuk improvement pola kurva dalam residual
- **Outlier influence**: Titik-titik yang jauh dari pola umum

### C. Interpretasi Koefisien

**Model Terbaik**: Linear Regression

**Koefisien dengan Dampak Terbesar**:

1. **Koefisien Positif Terbesar**: RM = 2.992
   - **Interpretasi Praktis**: Setiap peningkatan satu unit pada fitur ini akan meningkatkan median home value sebesar 2.992 ribu dollar, dengan asumsi semua fitur lain tetap konstan.

2. **Koefisien Negatif Terbesar**: DIS = -2.980
   - **Interpretasi Praktis**: Setiap peningkatan satu unit pada fitur ini akan menurunkan median home value sebesar 2.980 ribu dollar, dengan asumsi semua fitur lain tetap konstan.

**Implikasi Bisnis**:
- Koefisien membantu mengidentifikasi faktor-faktor yang paling berpengaruh terhadap harga rumah
- Dapat digunakan untuk strategic decision making dalam real estate investment
- Memberikan insights tentang karakteristik lingkungan yang mempengaruhi nilai properti

## 4. Kesimpulan

### Kesimpulan Utama
1. **Model Performance**: Linear Regression menunjukkan performa yang baik dengan R² = 0.673383 dan RMSE = 4.894087
2. **Feature Importance**: LSTAT, RM, dan PTRATIO merupakan predictor terkuat untuk home values

**Catatan**: Nilai-nilai spesifik dalam kurung siku akan terisi otomatis saat kode dijalankan dengan dataset yang sebenarnya.