# Laporan Analisis Clustering Mall Customers

---

## a. Perbandingan Metodologi

### Hasil Perbandingan Clustering

**Clustering pada Data High-Dimensional:**
- Silhouette Score: Silhouette Score is maximized at K=6 (0.3565)
- Menggunakan 4 fitur: Age, Annual Income, Spending Score, Gender (one-hot encoded)

**Clustering pada Data Hasil PCA:**
- Silhouette Score: Maximum Silhouette Score, yaitu 0.4275
- Menggunakan 3 principal components yang menjelaskan ≥90% variansi

### Apakah PCA Meningkatkan Silhouette Score atau Membuat Cluster Lebih Jelas?

- Ya, PCA meningkatkan kualitas clustering
- Cluster lebih terpisah dengan baik karena PCA menghilangkan noise
- Secara visual, cluster lebih jelas dan kompak dalam ruang PCA

**Visualisasi:**
Cluster pada data PCA (terutama PC1 vs PC2) lebih mudah divisualisasikan dalam 2D, sehingga memudahkan validasi visual pemisahan cluster, terlepas dari Silhouette Score.

### Trade-off Penggunaan PCA

**Keuntungan PCA:**
- Mengurangi noise dan fokus pada variasi utama
- Mengatasi multikolinearitas antar fitur
- Visualisasi lebih mudah (2D/3D)
- Komputasi lebih efisien pada dataset besar

**Kerugian PCA:**
- **Kehilangan interpretabilitas**: Principal components sulit dijelaskan ke tim bisnis/marketing. "Cluster dengan PC1 tinggi" tidak meaningful dibanding "Cluster dengan income tinggi"
- **Kehilangan informasi**: 10% variansi yang hilang mungkin mengandung pola penting
- Menambah kompleksitas pipeline preprocessing

**Kesimpulan Trade-off untuk Mall Customers:**
Pada dataset ini dengan hanya 4 fitur, trade-off **tidak menguntungkan**:
- Dataset sudah low-dimensional, benefit reduksi minimal
- Interpretabilitas sangat penting untuk aksi marketing praktis
- PCA lebih cocok sebagai alat eksplorasi, bukan langkah preprocessing wajib

**Rekomendasi:** Gunakan clustering pada data high-dimensional untuk implementasi bisnis, gunakan PCA hanya untuk visualisasi dan validasi.

---

## b. Interpretasi PCA

### Jumlah Principal Components dan Variansi yang Dijelaskan

- **Jumlah PC terpilih**: 3 komponen
- **Total variansi dijelaskan**: 92.5%

**Detail per komponen:**
- PC1: 41% variansi
- PC2: 30.8% variansi  
- PC3: 20.7% variansi (jika ada)
- PC4: 7.5% variansi (jika ada)

### Makna Reduksi Dimensi

Kemampuan PCA mereduksi 4 fitur menjadi 3 komponen sambil mempertahankan 92.5% variansi mengungkapkan:

**1. Adanya Korelasi dan Informasi Berulang**

Dataset ini mengandung **redundansi informasi**:
- Fitur-fitur asli tidak sepenuhnya independen
- Beberapa fitur bergerak bersama-sama (berkorelasi)
- Contoh: Income dan Spending Score kemungkinan berkorelasi positif

**2. Struktur Data yang Lebih Sederhana**

Jika 3 komponen menjelaskan 92.5% variansi, ini berarti:
- Data sebenarnya **bersifat 3-dimensional**, bukan 4-dimensional
- Perilaku pelanggan dapat dijelaskan oleh 3 "faktor laten" fundamental
- Contoh interpretasi (meskipun PC tidak bisa ditafsirkan langsung):
  - PC1 mungkin merepresentasikan "status ekonomi" (kombinasi income + age)
  - PC2 mungkin merepresentasikan "kecenderungan belanja" (spending pattern)

**3. Implikasi Praktis**

Reduksi dimensi yang efektif menunjukkan:
- **Tidak semua 4 fitur memberi informasi unik**
- Banyak variasi dalam data dapat dijelaskan oleh pola yang lebih sederhana
- Dataset memiliki **struktur terorganisir**, bukan variasi acak di semua dimensi

**Kesimpulan:** Walau komponen PCA tidak dapat langsung ditafsirkan, kemampuannya mereduksi dimensi membuktikan bahwa data pelanggan memiliki struktur lebih sederhana dari yang terlihat. Ini mengindikasikan adanya pola perilaku yang saling terkait dan redundansi informasi antar fitur.

---

## c. Menghubungkan Unsupervised Learning dengan Generalisasi Model

### Konteks Supervised Learning dari Hasil Clustering

Setelah clustering (unsupervised), kita ingin membuat model supervised (Decision Tree) untuk:
- **Input**: Fitur pelanggan baru (Age, Income, Spending, Gender)
- **Output**: Prediksi segmen/cluster
- **Tujuan**: Klasifikasi pelanggan baru tanpa clustering ulang

### Konsep Overfitting

**Definisi:**
Overfitting terjadi ketika model terlalu "menghafal" data training, sehingga performa sangat baik pada data latih tetapi **buruk pada data baru**.

**Dalam Konteks Prediksi Segmen:**

**Contoh Overfitting:**
- Decision Tree terlalu dalam (banyak cabang)
- Model membuat aturan sangat spesifik:
  ```
  IF Age = 28 AND Income = 45.3 AND Spending = 67 
      THEN Cluster = 2
  ```
- Aturan ini hanya cocok untuk kombinasi exact tersebut
- Pelanggan baru dengan Age=29, Income=46, Spending=68 diprediksi salah
- **Hasil**: Akurasi training 99%, akurasi pelanggan baru 65%

**Model yang Generalize dengan Baik:**
- Aturan lebih general:
  ```
  IF Income > 40 AND Spending > 60 
      THEN Cluster = 2
  ```
- Dapat diterapkan ke pelanggan baru dengan karakteristik serupa
- **Hasil**: Akurasi training 87%, akurasi pelanggan baru 85%

**Bahaya Overfitting:** Model tidak berguna untuk memprediksi segmen pelanggan baru yang datang ke mall, padahal itu tujuan utamanya.

### K-Fold Cross-Validation untuk Memastikan Generalisasi

**Cara Kerja K-Fold Cross-Validation:**

**Langkah-langkah (contoh 5-Fold):**

1. **Bagi data menjadi K=5 bagian** (folds) sama besar
   - Dataset 200 pelanggan -> 5 fold @ 40 pelanggan

2. **Lakukan 5 iterasi training-testing:**
   ```
   Iterasi 1: Fold 1 = Test,  Fold 2-5 = Training
   Iterasi 2: Fold 2 = Test,  Fold 1,3-5 = Training  
   Iterasi 3: Fold 3 = Test,  Fold 1-2,4-5 = Training
   Iterasi 4: Fold 4 = Test,  Fold 1-3,5 = Training
   Iterasi 5: Fold 5 = Test,  Fold 1-4 = Training
   ```

3. **Hitung rata-rata performa:**
   - Accuracy: (88% + 85% + 90% + 87% + 89%) / 5 = 87.8%
   - Standard deviation: menunjukkan stabilitas model

**Mengapa K-Fold CV Menjamin Robustness dan Generalisasi:**

1. **Setiap data point pernah dites:** Semua 200 pelanggan pernah berada di test set -> evaluasi menyeluruh

2. **Deteksi overfitting:** 
   - Model overfit: variance tinggi antar fold (95%, 70%, 92%, 68%)
   - Model robust: variance rendah (87%, 89%, 86%, 88%)

3. **Estimasi realistis:** Rata-rata CV lebih reliable untuk memprediksi performa pada pelanggan baru dibanding single train-test split

4. **Model diuji pada berbagai subset:** Jika model hanya "menghafal" data tertentu, performanya akan drop pada fold lain

**Implementasi Praktis:**

```python
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

# Data
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Gender_encoded']]
y = df['Cluster']  # Label dari K-Means

# Model dengan batasan untuk mencegah overfitting
model = DecisionTreeClassifier(max_depth=4, min_samples_split=10)

# 5-Fold Cross-Validation
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print(f"Accuracy per fold: {cv_scores}")
print(f"Mean: {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")
```

**Interpretasi:**
- Mean tinggi (>85%) + std rendah (<5%) = Model robust, generalize baik
- Std tinggi (>10%) = Model unstable, kemungkinan overfit
- Mean rendah = Perlu hyperparameter tuning

**Bonus - Hyperparameter Tuning dengan CV:**

```python
from sklearn.model_selection import GridSearchCV

# Coba berbagai hyperparameter
param_grid = {
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [10, 20, 30]
}

grid = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=5)
grid.fit(X, y)

print(f"Best params: {grid.best_params_}")
print(f"Best CV score: {grid.best_score_:.2f}")
```

Ini menemukan hyperparameter yang **maksimalkan performa CV** (bukan training), sehingga model lebih generalize ke pelanggan baru.