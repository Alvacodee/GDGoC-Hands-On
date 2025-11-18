# Titanic Dataset Analysis Report

## Ringkasan Eksekutif

Analisis ini melakukan Exploratory Data Analysis (EDA) komprehensif pada dataset Titanic menggunakan Python, NumPy, Pandas, Matplotlib, dan Seaborn. Dataset berisi informasi 891 penumpang dengan berbagai fitur demografis dan ekonomi yang mempengaruhi tingkat kelangsungan hidup.

## Metodologi

1. **Pembersihan Data**: Imputasi nilai missing pada kolom 'age' menggunakan median berdasarkan kelas penumpang
2. **Feature Engineering**: Pembuatan fitur baru 'FamilySize' yang merupakan jumlah dari "sibsp", "parch", 1
3. **Analisis Outlier**: Identifikasi outlier menggunakan metode IQR
4. **Standardisasi Manual**: Implementasi standardisasi Z-score menggunakan operasi NumPy murni
5. **Visualisasi Lanjutan**: Violin plots, heatmap korelasi, dan multi-faceted scatter plots

## Temuan Kunci

### Statistik Dasar
- **Total Penumpang**: 891
- **Tingkat Kelangsungan Hidup Keseluruhan**: ~38.4%
- **Missing Values yang Diimputasi**: 177 nilai age
- **Outlier Fare**: ~116 penumpang (13% dari dataset)

### Pola Kelangsungan Hidup
- **Berdasarkan Kelas**: Kelas 1 (63%), Kelas 2 (47%), Kelas 3 (24%)
- **Berdasarkan Jenis Kelamin**: Perempuan (74%), Laki-laki (19%)
- **Berdasarkan Ukuran Keluarga**: Pola U-terbalik, dengan ukuran keluarga 2-4 memiliki tingkat survival tertinggi

---

## Jawaban Pertanyaan Tugas

### a) Tiga Insight Non-Obvious dari Analisis

#### 1. **Paradoks Ukuran Keluarga: Sweet Spot untuk Kelangsungan Hidup**

**Temuan**: Analisis menunjukkan pola U-terbalik dalam tingkat kelangsungan hidup berdasarkan ukuran keluarga. Penumpang yang bepergian sendiri (FamilySize = 1) memiliki tingkat survival ~30%, sementara mereka dengan ukuran keluarga 2-4 memiliki tingkat survival ~55-70%. Namun, ukuran keluarga yang sangat besar (>7) menunjukkan tingkat survival yang rendah (~0%).

**Mengapa Pola Ini Ada**: 
- Penumpang yang bepergian sendiri mungkin tidak memiliki motivasi tambahan atau bantuan untuk bertahan hidup
- Keluarga kecil-sedang memberikan keuntungan: saling membantu tanpa menjadi beban logistik yang besar
- Keluarga besar mungkin sulit untuk berkoordinasi dalam situasi darurat, dan kemungkinan tersebar di berbagai bagian kapal

#### 2. **Efek Interaksi Gender-Age yang Kompleks**

**Temuan**: Violin plot menunjukkan bahwa distribusi usia survivors berbeda secara signifikan antara laki-laki dan perempuan. Perempuan survivors memiliki distribusi usia yang lebih merata, sementara laki-laki survivors cenderung lebih muda atau lebih tua (bi-modal distribution).

**Mengapa Pola Ini Ada**:
- Kebijakan "women and children first" lebih menguntungkan perempuan di semua usia
- Laki-laki muda mungkin memiliki kekuatan fisik untuk bertahan hidup
- Laki-laki tua mungkin mendapat prioritas karena dianggap rentan
- Laki-laki usia menengah (20-50) mungkin diharapkan memberikan tempat mereka kepada perempuan dan anak-anak

#### 3. **Anomali Korelasi Fare-Survival dalam Konteks Multi-Class**

**Temuan**: Meskipun korelasi keseluruhan antara fare dan survival adalah positif (+0.257), analisis multi-faceted menunjukkan bahwa dalam setiap kelas, hubungan ini tidak selalu linear. Dalam kelas 1, fare tinggi bahkan bisa berkorelasi negatif dengan survival.

**Mengapa Pola Ini Ada**:
- Penumpang kelas 1 dengan fare sangat tinggi mungkin memiliki kabin di lokasi yang kurang menguntungkan untuk evakuasi
- Fare tinggi dalam kelas 1 mungkin mengindikasikan suite besar yang sulit untuk dievakuasi dengan cepat
- Beberapa penumpang dengan fare rendah mungkin adalah crew atau pekerja yang lebih familiar dengan kapal

### b) Dampak Transformasi Fitur Skewed terhadap Optimisasi Model

Fitur 'fare' menunjukkan distribusi yang sangat skewed (right-skewed) dengan beberapa nilai ekstrem yang sangat tinggi. Dari perspektif optimisasi model:

#### Mengapa Transformasi Diperlukan:

1. **Gradien yang Tidak Stabil**: 
   - Fitur skewed menghasilkan gradien yang bervariasi drastis across different regions of the cost function
   - Outlier dengan nilai fare sangat tinggi (>500) dapat mendominasi perhitungan gradien
   - Ini menyebabkan learning rate yang optimal untuk mayoritas data menjadi terlalu besar untuk outlier, atau sebaliknya

2. **Konvergensi yang Lambat**:
   - Gradient descent memerlukan learning rate yang sangat kecil untuk menghindari overshooting karena outlier
   - Learning rate kecil berarti konvergensi yang sangat lambat
   - Transformasi log membuat distribusi lebih normal dan gradien lebih konsisten

3. **Numerik Stability**:
   - Perbedaan scale yang ekstrem (fare: 0-512) dapat menyebabkan masalah numerik dalam perhitungan floating point
   - Setelah log transformation dan standardisasi, semua fitur memiliki scale yang comparable

#### Mengapa Log Transformation Efektif:
- Mengubah multiplicative relationships menjadi additive
- Mengurangi impact dari outlier ekstrem
- Membuat distribusi lebih mendekati normal (yang optimal untuk banyak algoritma ML)

### c) Korelasi vs Kausalitas: Analisis Pclass dan Survived

**Pertanyaan**: Apakah korelasi negatif antara 'pclass' dan 'survived' membuktikan bahwa berada di kelas penumpang yang lebih rendah menyebabkan peluang survival yang lebih rendah?

#### Jawaban: TIDAK

Korelasi negatif (-0.338) antara pclass dan survived **TIDAK membuktikan kausalitas (sebab-akibat)** karena beberapa alasan fundamental:

#### 1. **Prinsip "Correlation ≠ Causation"**:
- Korelasi hanya menunjukkan hubungan statistik, bukan hubungan sebab-akibat
- Bisa jadi ada faktor ketiga yang mempengaruhi both variables
- Atau hubungan kausal berjalan dalam arah yang berbeda

#### 2. **Confounding Variables yang Mengidentifikasi**:

**a) Status Sosial Ekonomi**:
- Passenger class adalah proxy untuk wealth dan social status
- Orang kaya cenderung lebih sehat, lebih kuat secara fisik
- Mereka mungkin memiliki akses lebih baik ke informasi tentang evakuasi

**b) Lokasi Kabin**:
- Kelas 1 berada di deck atas, lebih dekat dengan lifeboats
- Kelas 3 berada di deck bawah, lebih jauh dari pintu keluar
- Physical proximity adalah faktor kausal yang sebenarnya

**c) Akses Informasi**:
- Penumpang kelas 1 kemungkinan mendapat informasi emergency lebih awal
- Mereka mungkin memiliki hubungan dengan crew
- Communication networks berbeda antar kelas

**d) Physical Fitness dan Age**:
- Analisis menunjukkan pclass berkorelasi dengan age
- Penumpang kelas 1 cenderung lebih tua tapi mungkin lebih well-nourished
- Kesehatan dan fitness mempengaruhi kemampuan survival

#### 3. **Variabel Perancu Utama: Lokasi Fisik**

Faktor confounding paling signifikan adalah **lokasi fisik di kapal**:
- **Mempengaruhi Pclass**: Tiket yang lebih mahal = lokasi yang lebih baik
- **Mempengaruhi Survived**: Proximity ke lifeboats dan pintu keluar emergency

Jadi, bukan pclass itu  sendiri yang menyebabkan perbedaan survival, tetapi lokasi fisik yang associated dengan pclass tersebut.

#### Kesimpulan:
Pclass adalah **proxy variable** untuk berbagai faktor yang benar-benar mempengaruhi survival (lokasi, akses informasi, kondisi fisik, dll). Korelasi yang diamati mencerminkan underlying causal pathways yang kompleks, bukan direct causal relationship antara class membership dan survival outcome.

---

## Rekomendasi untuk Analisis Lanjutan

1. **Analisis Kabin**: Jika data lokasi kabin tersedia, analisis spatial relationship dengan lifeboats
2. **Time-series Analysis**: Jika ada data waktu evakuasi, analisis sequence of events
3. **Network Analysis**: Analisis family groups dan their collective survival patterns
4. **Advanced Feature Engineering**: Interaksi terms antara age, gender, dan pclass

## Keterbatasan Analisis

1. **Missing Data**: Meskipun age diimputasi, masih ada bias dari data yang hilang
2. **Historical Context**: Norma sosial 1912 sangat berbeda dengan sekarang
3. **Survival Bias**: Data hanya dari mereka yang tercatat, kemungkinan ada bias reporting

*Analisis ini mendemonstrasikan pentingnya pendekatan multi-faceted dalam EDA dan kehati-hatian dalam interpretasi hasil statistik, terutama dalam membedakan korelasi dan kausalitas.*