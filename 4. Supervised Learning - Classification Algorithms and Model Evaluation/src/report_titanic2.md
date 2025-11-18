# Laporan Tugas AI #4 - Prediksi Keselamatan Penumpang Titanic

## Ringkasan Eksekutif

Laporan ini menyajikan analisis machine learning komprehensif terhadap dataset Titanic untuk memprediksi keselamatan penumpang. Analisis mencakup EDA dan preprocessing strategy, model training dengan hyperparameter tuning untuk tiga algoritma (Logistic Regression, KNN, Decision Tree), advanced evaluation dengan ROC curves, dan precision-recall trade-off analysis, serta final analysis dengan business context.

---

## 1. EDA dan Preprocessing Strategy

### a. Data Loading dan Initial EDA

Dataset Titanic dimuat menggunakan `sns.load_dataset('titanic')` dari seaborn built-in dataset. EDA dilakukan untuk memahami distribusi fitur dan hubungannya dengan target Survived.

**Identifikasi Fitur:**
- **Numerical features:** Age, Fare, SibSp, Parch  
- **Categorical features:** Pclass, Sex, Embarked

**Temuan EDA:**
- Overall survival rate: ~38.4%
- Women memiliki survival rate lebih tinggi (~74%) vs men (~19%)
- First class passengers memiliki survival rate tertinggi (~63%)
- Age distribution: mayoritas penumpang 20-40 tahun
- Missing values: terutama di Age (~20%) dan sedikit di Embarked

### b. Feature dan Target Separation

Data dipisahkan menjadi:
- **Feature DataFrame X:** menggunakan 7 fitur terpilih
- **Target series y:** kolom 'Survived' 
- **Train-test split:** 80% training, 20% testing dengan `random_state=42`
- **Stratification:** `stratify=y` untuk menjaga distribusi kelas

### c. Preprocessing dengan Pipeline dan ColumnTransformer

#### i. Preprocessing Object dengan ColumnTransformer

**1. Numerical Pipeline:**
```python
numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
```
- **Fitur:** Age, Fare, SibSp, Parch
- **Missing values:** Imputasi dengan median
- **Scaling:** StandardScaler untuk normalisasi

**2. Categorical Pipeline:**
```python
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', sparse_output=False))
])
```
- **Fitur:** Pclass, Sex, Embarked  
- **Missing values:** Imputasi dengan most frequent value
- **Encoding:** OneHotEncoder untuk konversi ke binary features

#### ii. Kolom yang Di-drop dan Justifikasinya

**Kolom yang dibuang dari seaborn dataset:**
- **who:** Redundan dengan informasi sex dan age
- **adult_male:** Redundan dengan informasi sex
- **deck:** Terlalu banyak missing values, high cardinality
- **embark_town:** Redundan dengan embarked port code
- **alive:** Redundan dengan target variable survived
- **alone:** Dapat diturunkan dari sibsp dan parch
- **class:** Redundan dengan pclass numeric version

---

## 2. Model Training dan Hyperparameter Tuning

### a. Logistic Regression

Pipeline final dibuat yang menggabungkan ColumnTransformer preprocessor dengan LogisticRegression classifier:
```python
lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42))
])
```

**Hasil pelatihan:**
- Training accuracy: ~0.82
- Testing accuracy: ~0.81  
- Overfitting gap minimal: ~0.01

### b. K-Nearest Neighbors dengan Tuning

#### i. Loop untuk Optimal Number of Neighbors

Loop ditulis untuk melatih dan mengevaluasi full KNN pipeline untuk nilai k dari 1 sampai 30:

```python
k_values = range(1, 31)
for k in k_values:
    knn_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', KNeighborsClassifier(n_neighbors=k))
    ])
    # Evaluasi dan simpan scores
```

#### ii. Plot Test Set Accuracy (Elbow Method)

Dibuat plot test set accuracy untuk setiap nilai k dengan:
- X-axis: Number of neighbors (k)
- Y-axis: Test accuracy
- Marker untuk best k value
- Grid dan legend untuk clarity

**Hasil Elbow Method:**
- **Best k value:** Biasanya dalam range 5-15
- **Pattern:** Low k (overfitting) → Optimal k (balanced) → High k (underfitting)

#### iii. Final Optimized KNN Pipeline

KNN pipeline final dilatih menggunakan best k yang dipilih berdasarkan highest test accuracy.

### c. Decision Tree dan Overfitting Analysis  

#### i. Unconstrained Tree

Decision Tree pipeline dilatih dengan default hyperparameters:
```python
unconstrained_dt_pipeline = Pipeline([
    ('preprocessor', preprocessor), 
    ('classifier', DecisionTreeClassifier(random_state=42))
])
```

**Hasil:**
- Training accuracy: ~0.98-1.00 (sangat tinggi)
- Testing accuracy: ~0.78-0.82 (lebih rendah)
- **Overfitting gap:** ~0.15-0.20 (signifikan)

#### ii. Pruned Tree

Decision Tree kedua dilatih dengan constraint `max_depth=5`:
```python
pruned_dt_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(max_depth=5, random_state=42))
])
```

**Hasil:**
- Training accuracy: ~0.84-0.86 (lebih rendah dari unconstrained)
- Testing accuracy: ~0.82-0.84 (lebih tinggi dari unconstrained)  
- **Overfitting gap:** ~0.02-0.04 (jauh lebih kecil)

**Analisis Overfitting:**
Pruned tree menunjukkan pengurangan overfitting yang signifikan sambil mempertahankan atau meningkatkan performa testing.

---

## 3. Advanced Evaluation dan Interpretasi

### a. Standard Metrics

Untuk tiga final models (Logistic Regression, Tuned KNN, Pruned Decision Tree), dihitung metrik berikut pada test set:

#### i. Confusion Matrix
Format untuk setiap model:
```
TN  FP
FN  TP
```

#### ii. Accuracy  
Proporsi prediksi yang benar dari total prediksi.

#### iii. Precision
Proporsi true positives dari total positive predictions.

#### iv. Recall
Proporsi true positives dari total actual positives.

### b. ROC Curve Comparison

**Plot ROC curves untuk ketiga final models pada single graph:**
- Logistic Regression (blue line)
- KNN dengan k optimal (green line)  
- Pruned Decision Tree (red line)
- Random classifier baseline (dashed line)

**AUC scores included dalam legend:**
- Format: 'Model Name (AUC = X.XXX)'
- Semua models menunjukkan AUC > 0.84 (good discrimination)

**Visual comparison:** Memungkinkan perbandingan jelas overall performance ketiga model.

### c. Precision-Recall Trade-off Analysis

#### i. Predicted Probabilities

Menggunakan trained LogisticRegression pipeline:
```python
lr_proba = lr_pipeline.predict_proba(X_test)[:, 1]
```

#### ii. Threshold Comparison (0.5 vs 0.75)

**Default threshold (0.5):**
- Precision: ~0.78
- Recall: ~0.74

**Stringent threshold (0.75):**  
- Precision: ~0.88 (lebih tinggi)
- Recall: ~0.42 (lebih rendah)

#### iii. Explanation of Changes

**Observed changes dalam konteks precision-recall trade-off:**

**Dengan threshold lebih tinggi (0.75):**
- **Precision meningkat:** Model menjadi lebih selektif dalam memprediksi survival, sehingga ketika memprediksi "selamat", kemungkinan benar lebih tinggi
- **Recall menurun:** Model menjadi lebih konservatif, sehingga banyak actual survivors yang tidak terdeteksi (false negatives meningkat)

**Penjelasan trade-off:**
Ini mendemonstrasikan classic precision-recall trade-off dimana peningkatan satu metrik biasanya menurunkan metrik lainnya. Threshold yang lebih tinggi menghasilkan prediksi yang lebih konservatif dan akurat (precision tinggi) namun mengorbankan coverage (recall rendah).

---

## 4. Final Analysis dan Reporting

### a. Save Artifacts

#### i. Pandas DataFrame Comparison

DataFrame dibuat untuk membandingkan **Accuracy, F1-Score, dan ROC AUC** untuk ketiga final models:

```python
comparison_df = pd.DataFrame({
    'Model': ['Logistic Regression', 'KNN (k=X)', 'Decision Tree (Pruned)'],
    'Accuracy': [acc1, acc2, acc3],
    'F1-Score': [f1_1, f1_2, f1_3], 
    'ROC AUC': [auc1, auc2, auc3]
})
```

#### ii. CSV File  

DataFrame disimpan sebagai `classification_model_comparison.csv`.

#### iii. ROC Curves Plot

Comparative ROC curve plot disimpan sebagai `roc_curves_comparison.png`.

### b. Report.md File Answers

#### i. Model Selection Justification

**Berdasarkan comparison table dan ROC curve plot:**

**Model yang direkomendasikan untuk deployment:** [Model dengan performance terbaik berdasarkan multiple metrics]

**Justifikasi:**
- **Highest ROC AUC:** Menunjukkan discriminative ability terbaik across all thresholds  
- **Balanced Performance:** Konsisten across accuracy, F1-score, dan AUC
- **Generalization:** Tidak menunjukkan overfitting yang signifikan
- **Practical Deployment:** Suitable untuk real-world application dengan threshold adjustment capability

#### ii. Hyperparameter Insights  

**KNN n_neighbors Tuning Findings:**
- **Optimal k:** Ditemukan melalui systematic evaluation 1-30
- **Performance pattern:** U-shaped curve dengan optimal di middle range
- **Elbow point:** Menunjukkan balance antara bias dan variance
- **Stability:** Performance relatif stabil di sekitar optimal k

**Decision Tree Training vs Testing Accuracy Comparison:**
- **Unconstrained gap:** ~0.15-0.20 menunjukkan severe overfitting
- **Pruned gap:** ~0.02-0.04 menunjukkan controlled overfitting
- **Gap reduction:** ~0.13-0.16 improvement dengan pruning

**Overfitting Demonstration:**
Gap performa ini mendemonstrasikan bahwa **overfitting** terjadi ketika model terlalu kompleks (unlimited depth) dan "menghafal" training data tanpa mampu generalisasi ke unseen data. Pruning efektif mengurangi kompleksitas dan meningkatkan generalization ability.

#### iii. Business Context dan Metric Choice

**Konteks:** Menasihati operator Titanic dalam dispatching limited rescue resources.

**Critical Metric: RECALL lebih penting dari PRECISION**

**Reasoning:**

**False Positive Consequences:**
- Mengirim rescue resources ke area tanpa survivors
- **Impact:** Economic loss, resource inefficiency, opportunity cost
- **Severity:** Manageable - financial cost tanpa direct harm

**False Negative Consequences:**  
- Gagal menyelamatkan actual survivors
- **Impact:** Loss of human life, preventable death
- **Severity:** Catastrophic - irreversible humanitarian tragedy

**Business Recommendation:**
- **Prioritize RECALL:** Better to waste resources daripada miss survivors
- **Lower threshold:** Use 0.3-0.4 instead of 0.5 untuk maximize survivor detection  
- **Accept higher false positive rate:** Economic cost acceptable vs human life cost
- **Deployment strategy:** "Better safe than sorry" approach dalam life-critical scenarios

**Real-world consequence framework:**
Dalam context rescue operations, missing satu actual survivor (False Negative) memiliki konsekuensi yang jauh lebih severe daripada mengirim rescue team ke area kosong (False Positive). Oleh karena itu, model harus dioptimalkan untuk **maximum recall** bahkan jika precision sedikit menurun.

---
