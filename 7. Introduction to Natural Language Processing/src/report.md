# Laporan Sentiment Analysis: IMDB Movie Reviews

## Ringkasan Eksekutif

Laporan ini menyajikan perbandingan komprehensif dari berbagai pendekatan representasi teks untuk sentiment analysis pada dataset IMDB 50K Movie Reviews. Dua pendekatan utama dievaluasi: model berbasis frekuensi (menggunakan optimasi GridSearchCV) dan model word embedding (menggunakan representasi GloVe).

## 1. Preprocessing and Vectorization Insights

### Kombinasi Terbaik

Berdasarkan hasil GridSearchCV, konfigurasi optimal yang ditemukan adalah:

Results Summary:
**Stemmed**     - Best Score: 0.8713 | TfidfVectorizer + LogisticRegression
**Lemmatized** - Best Score: 0.8724 | TfidfVectorizer + LogisticRegression

WINNER: Lemmatized preprocessing

Final Best Model Configuration:
  **Preprocessing**: lemmatized
  **Vectorizer**: TfidfVectorizer
  **Classifier**: LogisticRegression
  **CV Score**: 0.8724


### Hipotesis: Mengapa Kombinasi Ini Menang

Kombinasi pemenang kemungkinan berhasil karena beberapa faktor berikut:

TF-IDF dengan lemmatization memberikan representasi fitur yang paling informatif karena:

1. **TF-IDF lebih baik dari BoW**: TF-IDF mengurangi bobot kata-kata umum yang muncul di banyak dokumen sambil menekankan term yang lebih distinktif. Dalam sentiment analysis, kata seperti "excellent," "terrible," atau "disappointing" lebih diskriminatif dibanding kata-kata yang sering muncul tapi netral. Skema pembobotan ini membantu classifier fokus pada term yang mengandung sentimen.

2. **Lemmatization lebih baik dari Stemming**: Lemmatization mempertahankan makna kata lebih baik dibanding stemming. Contohnya:
   - Stemming: "better" → "better", "good" → "good" (akar kata berbeda)
   - Lemmatization: "better" → "good", "good" → "good" (akar kata sama)
   
   Konsolidasi ini membantu model mengenali bahwa "This movie is good" dan "This is better than I expected" mengekspresikan sentimen positif yang serupa.

3. **LogisticRegression lebih baik dari MultinomialNB**: LogisticRegression dapat menangkap decision boundary yang lebih kompleks dan menangani interaksi fitur dengan lebih baik. Model ini juga tidak mengasumsikan independensi fitur, yang sering dilanggar dalam data teks dimana ko-okurensi kata membawa makna.

## 2. Feature Representation Comparison

### Perbandingan Performa

**Frequency-Based Models (Lematization) vs Word Embedding (Glove)**

***Model Performance Results**

| Model | Accuracy | Precision (Positive) | Recall (Positive) | F1-Score (Positive) |
|-------|----------|---------------------|-------------------|---------------------|
| Frequency-Based (lemmatized) | 0.8690 | 0.857558 | 0.885 | 0.871063 |
| Word Embedding (GloVe) | 0.8045 | 0.813594 | 0.790 | 0.801624 |

### Analisis Kritis

**Perbedaan Fundamental antara Kedua Pendekatan:**

#### 1. Frequency-Based Models (BoW/TF-IDF)

**Cara Kerja:**
- Merepresentasikan dokumen sebagai vektor sparse dengan dimensi = ukuran vocabulary
- Setiap dimensi mewakili satu kata/token
- Nilai diisi dengan frekuensi (BoW) atau skor TF-IDF

**Kelebihan:**
- Sederhana dan interpretable
- Efisien untuk dataset besar
- Bekerja baik jika vocabulary kunci sudah cukup untuk klasifikasi

**Kelemahan:**
- Tidak menangkap semantic similarity (kata "good" dan "excellent" dianggap completely different)
- Menghasilkan high-dimensional sparse vectors
- Kehilangan word order dan context

#### 2. Word Embedding Models (GloVe)

**Cara Kerja:**
- Merepresentasikan setiap kata sebagai dense vector (100 dimensi)
- Word vectors di-train untuk menangkap semantic similarity
- Document vector = rata-rata dari word vectors

**Kelebihan:**
- Menangkap semantic relationships (kata serupa punya vector yang dekat)
- Dense representation (dimensi lebih kecil: 100 vs ribuan)
- Pre-trained embeddings mengandung knowledge dari corpus besar

**Kelemahan:**
- Averaging word vectors menghilangkan word order
- Tidak bisa handle negation dengan baik ("not good" = average of "not" + "good")
- Out-of-vocabulary words diabaikan

### Model Mana yang Lebih Baik?

**Frequency-Based Models**

Model frequency-based menang karena:
- Dataset sentiment analysis sering mengandung kata-kata kunci yang jelas ("excellent", "terrible", "loved", "hated")
- TF-IDF dapat menangkap kata-kata diskriminatif ini dengan baik
- Word order mungkin tidak terlalu krusial untuk review singkat
- Simple averaging di embedding model menghilangkan terlalu banyak informasi

## 3. Limitations and Future Architectures

### Keterbatasan Metode Averaging Word Embeddings

Metode averaging yang digunakan dalam implementasi ini memiliki beberapa keterbatasan signifikan:

1. **Kehilangan Word Order:**
   - "This movie is not good" dan "This movie is good, not bad" menghasilkan vector yang hampir sama
   - Negation dan modifier tidak tertangani dengan baik

2. **Kehilangan Konteks:**
   - Kata yang sama bisa punya makna berbeda tergantung konteks
   - Contoh: "this film was sick" (positif) vs "I felt sick watching this" (negatif)

3. **Equal Weighting:**
   - Semua kata diberi bobot sama saat averaging
   - Kata penting dan kata kurang penting tidak dibedakan

### Arsitektur Advanced: Transformers

**Nama Arsitektur:** Transformer (contoh: BERT, GPT, RoBERTa)

**Deskripsi Singkat:**

Transformer adalah arsitektur neural network yang menggunakan mekanisme self-attention untuk memproses sequential data. Berbeda dengan averaging sederhana, Transformer:

1. **Self-Attention Mechanism:**
   - Setiap kata "memperhatikan" kata-kata lain dalam kalimat
   - Model belajar kata mana yang penting untuk diprioritaskan
   - Contoh: dalam "not good", model belajar bahwa "not" sangat penting untuk mengubah makna "good"

2. **Contextual Embeddings:**
   - Setiap kata mendapat representation yang berbeda tergantung konteks
   - "sick" dalam "this movie is sick!" vs "I felt sick" akan punya embeddings berbeda
   - Tidak seperti GloVe dimana satu kata = satu vector tetap

3. **Bidirectional Context:**
   - Model seperti BERT membaca kalimat dari kiri-ke-kanan DAN kanan-ke-kiri
   - Menangkap full context dari kedua arah

4. **Pre-training + Fine-tuning:**
   - Pre-training pada corpus massive (billions of words)
   - Fine-tuning pada task spesifik (sentiment analysis)
   - Transfer learning yang sangat powerful

**Mengapa Transformer Akan Outperform Kedua Model Kita:**

1. **Context Awareness:** Transformer memahami bahwa "not good" berbeda dari "good", sedangkan averaging hanya melihat rata-rata kedua kata.

2. **Word Order Matters:** Self-attention mechanism memperhitungkan posisi dan urutan kata, tidak seperti BoW atau averaging yang bag-of-words-based.

3. **Better Generalization:** Pre-training pada data massive membuat model lebih robust dan bisa menangkap pola linguistik yang kompleks.

4. **Adaptive Representations:** Setiap kata disesuaikan dengan konteks kalimatnya, bukan fixed representation seperti GloVe.

**Contoh Kasus:**

Review: "This movie is not just good, it's absolutely amazing!"

- **BoW/TF-IDF:** Melihat words: [not, just, good, absolutely, amazing] -> mungkin confused karena ada "not" dan "good"
- **GloVe Averaging:** Average([not, just, good, absolutely, amazing]) -> kehilangan struktur "not just good"
- **Transformer (BERT):** Memahami "not just good" adalah intensifier, bukan negation. "not just" + "good" + intensifier "absolutely amazing" = sangat positif

## Kesimpulan

Kedua pendekatan (frequency-based dan embedding-based) memiliki trade-offs masing-masing. Frequency-based models sederhana dan efektif untuk pattern yang jelas, sementara embedding models menangkap semantic similarity yang lebih baik. Namun, keduanya masih tertinggal jauh dari arsitektur modern seperti Transformer yang dapat memahami context dan word order dengan lebih sophisticated.

Untuk production sentiment analysis system, rekomendasi adalah menggunakan pre-trained Transformer models seperti DistilBERT atau RoBERTa yang sudah fine-tuned untuk sentiment analysis, karena memberikan significant improvement dalam accuracy dan robustness.


**Catatan Implementasi:**
- Dataset: IMDB 50K Movie Reviews (subset 10,000 untuk eksperimen)
- Train-Test Split: 80-20
- Cross-validation: 5-fold
- Random state: 42 (untuk reproducibility)