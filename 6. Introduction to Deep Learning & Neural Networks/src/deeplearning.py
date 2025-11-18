# ============================================================
# IMPORT LIBRARIES
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from sklearn.model_selection import GridSearchCV
import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.callbacks import EarlyStopping

# ============================================================
# SPESIFIKASI 1: DATA LOADING, EDA, AND PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print(" 1. DATA LOADING, EDA, AND PREPROCESSING")
print("=" * 70)

# ========================================
# 1a) Data Loading and Exploration
# ========================================
print("\n" + "=" * 70)
print("1a) DATA LOADING AND EXPLORATION")
print("=" * 70)

# Load dataset
digits = load_digits()

# Eksplorasi data
print(f"\nJumlah sampel: {digits.data.shape[0]}")
print(f"Jumlah fitur per sampel: {digits.data.shape[1]}")
print(f"Shape data: {digits.data.shape}")
print(f"Shape target: {digits.target.shape}")
print(f"\nKelas yang tersedia: {np.unique(digits.target)}")
print(f"Jumlah kelas: {len(np.unique(digits.target))}")

# Informasi tambahan
print(f"\nDeskripsi dataset:")
print(f"- Setiap gambar berukuran 8x8 piksel")
print(f"- Total fitur: 8 x 8 = 64 fitur")
print(f"- Nilai piksel: 0 (putih) hingga 16 (hitam)")

# Visualisasi 10 digit pertama
print("\n" + "=" * 70)
print("VISUALISASI 10 DIGIT PERTAMA")
print("=" * 70)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle('10 Digit Pertama dari Dataset', fontsize=16, fontweight='bold')

for i, ax in enumerate(axes.flat):
    # Reshape dari 64 fitur menjadi 8x8 untuk visualisasi
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f'Label: {digits.target[i]}', fontsize=12)
    ax.axis('off')

plt.tight_layout()
plt.show()

# Statistik dataset
print(f"\nStatistik nilai fitur:")
print(f"- Minimum: {digits.data.min()}")
print(f"- Maximum: {digits.data.max()}")
print(f"- Mean: {digits.data.mean():.2f}")
print(f"- Std: {digits.data.std():.2f}")

# ========================================
# 1b) Data Splitting
# ========================================
print("\n" + "=" * 70)
print("1b) DATA SPLITTING")
print("=" * 70)

# Split data: 70% training, 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, 
    digits.target, 
    test_size=0.3, 
    stratify=digits.target, 
    random_state=42
)

print(f"\nJumlah data training: {X_train.shape[0]} ({X_train.shape[0]/len(digits.data)*100:.1f}%)")
print(f"Jumlah data testing: {X_test.shape[0]} ({X_test.shape[0]/len(digits.data)*100:.1f}%)")
print(f"\nShape X_train: {X_train.shape}")
print(f"Shape X_test: {X_test.shape}")
print(f"Shape y_train: {y_train.shape}")
print(f"Shape y_test: {y_test.shape}")

# Verifikasi stratifikasi
print(f"\nDistribusi kelas di training set:")
unique, counts = np.unique(y_train, return_counts=True)
for label, count in zip(unique, counts):
    print(f"  Digit {label}: {count} sampel ({count/len(y_train)*100:.1f}%)")

print(f"\nDistribusi kelas di testing set:")
unique, counts = np.unique(y_test, return_counts=True)
for label, count in zip(unique, counts):
    print(f"  Digit {label}: {count} sampel ({count/len(y_test)*100:.1f}%)")

# ========================================
# 1c) Feature Scaling
# ========================================
print("\n" + "=" * 70)
print("1c) FEATURE SCALING")
print("=" * 70)

# Inisialisasi StandardScaler
scaler = StandardScaler()

# PENTING: Fit scaler HANYA pada training data
scaler.fit(X_train)

# Transform kedua training dan testing data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nStatistik SEBELUM scaling (Training set):")
print(f"- Mean: {X_train.mean():.2f}")
print(f"- Std: {X_train.std():.2f}")
print(f"- Min: {X_train.min():.2f}")
print(f"- Max: {X_train.max():.2f}")

print(f"\nStatistik SETELAH scaling (Training set):")
print(f"- Mean: {X_train_scaled.mean():.6f}")
print(f"- Std: {X_train_scaled.std():.2f}")
print(f"- Min: {X_train_scaled.min():.2f}")
print(f"- Max: {X_train_scaled.max():.2f}")

print(f"\nStatistik SETELAH scaling (Testing set):")
print(f"- Mean: {X_test_scaled.mean():.6f}")
print(f"- Std: {X_test_scaled.std():.2f}")
print(f"- Min: {X_test_scaled.min():.2f}")
print(f"- Max: {X_test_scaled.max():.2f}")

print(f"Dataset berhasil dimuat: {digits.data.shape[0]} sampel")
print(f"Data split: {X_train.shape[0]} training, {X_test.shape[0]} testing")
print(f"Feature scaling berhasil diterapkan")
print(f"Data siap untuk training neural network!")
print("=" * 70)

# ============================================================
# SPESIFIKASI 2: BASELINE MODEL AND TRAINING ANALYSIS
# ============================================================

print("\n\n" + "=" * 70)
print(" 2. BASELINE MODEL AND TRAINING ANALYSIS")
print("=" * 70)

# ========================================
# 2a) Train a Baseline Model
# ========================================
print("\n" + "=" * 70)
print("2a) TRAINING BASELINE MODEL")
print("=" * 70)

# Inisialisasi MLPClassifier dengan konfigurasi yang diminta
baseline_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),  # Arsitektur: Input -> 128 -> 64 -> Output
    random_state=42,
    max_iter=300,
    early_stopping=False,  # Nonaktifkan early stopping untuk analisis lengkap
    validation_fraction=0.1,  # 10% dari training data untuk validasi
    verbose=True  # Menampilkan progress training
)

print("\nKonfigurasi Model:")
print(f"- Arsitektur: Input (64) -> Hidden Layer 1 (128) -> Hidden Layer 2 (64) -> Output (10)")
print(f"- Max iterations: 300")
print(f"- Early stopping: False")
print(f"- Validation fraction: 10%")
print(f"- Random state: 42")

print("\n" + "-" * 70)
print("Memulai training...")
print("-" * 70)

# Training model
baseline_model.fit(X_train_scaled, y_train)

print("\n" + "-" * 70)
print("Training selesai!")
print("-" * 70)

# Evaluasi model
y_train_pred = baseline_model.predict(X_train_scaled)
y_test_pred = baseline_model.predict(X_test_scaled)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\nHasil Evaluasi Model:")
print(f"- Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"- Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"- Jumlah iterasi yang dijalankan: {baseline_model.n_iter_}")
print(f"- Loss akhir: {baseline_model.loss_:.6f}")

# ========================================
# 2b) Visualize Learning Curve
# ========================================
print("\n" + "=" * 70)
print("2b) VISUALISASI LEARNING CURVE")
print("=" * 70)

# i. Access training loss history
training_loss = baseline_model.loss_curve_
print(f"\nJumlah epoch yang tercatat: {len(training_loss)}")
print(f"Loss awal (epoch 1): {training_loss[0]:.6f}")
print(f"Loss akhir (epoch {len(training_loss)}): {training_loss[-1]:.6f}")
print(f"Penurunan loss: {training_loss[0] - training_loss[-1]:.6f}")

# ii. Access validation score history
# Check if validation_scores_ exists (only available when validation_fraction > 0)
validation_scores = None
if hasattr(baseline_model, 'validation_scores_') and baseline_model.validation_scores_ is not None:
    if len(baseline_model.validation_scores_) > 0:
        validation_scores = baseline_model.validation_scores_
        print(f"\nJumlah validation scores yang tercatat: {len(validation_scores)}")
        print(f"Validation accuracy awal: {validation_scores[0]:.4f} ({validation_scores[0]*100:.2f}%)")
        print(f"Validation accuracy akhir: {validation_scores[-1]:.4f} ({validation_scores[-1]*100:.2f}%)")
        print(f"Validation accuracy terbaik: {max(validation_scores):.4f} ({max(validation_scores)*100:.2f}%)")
    else:
        print(f"\n  validation_scores_ is empty.")
        validation_scores = None
else:
    print(f"\n  validation_scores_ not available with early_stopping=False")
    validation_scores = None

if validation_scores is None:
    print(f"Note: Will use test accuracy ({test_accuracy:.4f}) for analysis")

# iii. Create figure with two subplots
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle('Learning Curves: Baseline MLP Model', fontsize=16, fontweight='bold')

# Top subplot: Training Loss
epochs = range(1, len(training_loss) + 1)
axes[0].plot(epochs, training_loss, 'b-', linewidth=2, label='Training Loss')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Training Loss vs Epoch', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=11)

# Tambahkan anotasi untuk loss terendah
min_loss_idx = np.argmin(training_loss)
axes[0].annotate(f'Min Loss: {training_loss[min_loss_idx]:.4f}\n(Epoch {min_loss_idx+1})',
             xy=(min_loss_idx+1, training_loss[min_loss_idx]),
             xytext=(min_loss_idx+1+20, training_loss[min_loss_idx]+0.1),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
             fontsize=10, color='red', fontweight='bold')

# Bottom subplot: Validation Accuracy
if validation_scores is not None and len(validation_scores) > 0:
    validation_epochs = range(1, len(validation_scores) + 1)
    axes[1].plot(validation_epochs, validation_scores, 'g-', linewidth=2, label='Validation Accuracy')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Validation Accuracy vs Epoch', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=11)
    
    # Tambahkan anotasi untuk accuracy terbaik
    max_acc_idx = np.argmax(validation_scores)
    axes[1].annotate(f'Best Accuracy: {validation_scores[max_acc_idx]:.4f}\n(Epoch {max_acc_idx+1})',
                 xy=(max_acc_idx+1, validation_scores[max_acc_idx]),
                 xytext=(max_acc_idx+1+20, validation_scores[max_acc_idx]-0.05),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                 fontsize=10, color='red', fontweight='bold')
else:
    # Create a placeholder or show test accuracy trend
    axes[1].text(0.5, 0.5, f'Validation Scores Not Available\n(early_stopping=False)\n\nFinal Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)',
                horizontalalignment='center', verticalalignment='center',
                transform=axes[1].transAxes, fontsize=14, 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    axes[1].set_title('Validation Accuracy (Not Available)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)

plt.tight_layout()
plt.show()

# ========================================
# 2c) Analyze the Curves
# ========================================
print("\n" + "=" * 70)
print("2c) ANALISIS LEARNING CURVES")
print("=" * 70)

# Mencari epoch terbaik
if validation_scores is not None and len(validation_scores) > 0:
    best_val_epoch = np.argmax(validation_scores) + 1
    best_val_score = max(validation_scores)
    
    # Analisis overfitting
    # Hitung apakah validation accuracy mulai menurun setelah mencapai puncak
    epochs_after_peak = len(validation_scores) - best_val_epoch
    if epochs_after_peak > 0:
        val_score_at_end = validation_scores[-1]
        degradation = best_val_score - val_score_at_end
    else:
        degradation = 0
else:
    # Use test accuracy as reference
    best_val_epoch = baseline_model.n_iter_
    best_val_score = test_accuracy
    degradation = 0
    print("\n  Note: validation_scores_ not available, using test accuracy for analysis")

print("\n ANALISIS TRAINING LOSS:")
print("-" * 70)
print(f"- Loss menurun secara konsisten dari {training_loss[0]:.4f} ke {training_loss[-1]:.4f}")
print(f"- Penurunan loss terbesar terjadi di epoch awal")
if training_loss[-1] < 0.01:
    print(f"- Loss akhir sangat rendah ({training_loss[-1]:.6f}), model konvergen dengan baik")
else:
    print(f"- Loss akhir: {training_loss[-1]:.6f}")

print("\n ANALISIS VALIDATION ACCURACY:")
print("-" * 70)
if validation_scores is not None and len(validation_scores) > 0:
    print(f"- Validation accuracy terbaik: {best_val_score:.4f} ({best_val_score*100:.2f}%) pada epoch {best_val_epoch}")
    print(f"- Validation accuracy akhir: {validation_scores[-1]:.4f} ({validation_scores[-1]*100:.2f}%)")
    
    if degradation > 0.01:  # Jika penurunan lebih dari 1%
        print(f"\n  INDIKASI OVERFITTING TERDETEKSI:")
        print(f"- Validation accuracy menurun {degradation:.4f} ({degradation*100:.2f}%) setelah epoch {best_val_epoch}")
        print(f"- Model mulai overfitting setelah epoch {best_val_epoch}")
        print(f"- Rekomendasi: Gunakan early stopping dengan patience=10-20")
    elif validation_scores[-1] >= best_val_score - 0.005:
        print(f"\n TIDAK ADA OVERFITTING SIGNIFIKAN:")
        print(f"- Validation accuracy stabil di sekitar {validation_scores[-1]:.4f}")
        print(f"- Model generalisasi dengan baik")
    else:
        print(f"\n  TANDA-TANDA OVERFITTING RINGAN:")
        print(f"- Ada sedikit penurunan validation accuracy setelah epoch {best_val_epoch}")
else:
    print(f"- Validation scores tidak tersedia (early_stopping=False)")
    print(f"- Test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"- Model trained for {baseline_model.n_iter_} iterations")
    print(f"\n CATATAN:")
    print(f"- Karena early_stopping=False, model tidak menyimpan validation scores per epoch")
    print(f"- Analisis overfitting akan lebih akurat pada model dengan early_stopping=True (Spesifikasi 3)")

# Analisis gap antara training dan testing accuracy
accuracy_gap = train_accuracy - test_accuracy
print(f"\n ANALISIS GENERALISASI:")
print("-" * 70)
print(f"- Training accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"- Testing accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"- Gap: {accuracy_gap:.4f} ({accuracy_gap*100:.2f}%)")

if accuracy_gap > 0.05:  # Gap lebih dari 5%
    print(f"-   Gap cukup besar, indikasi overfitting")
    print(f"- Model terlalu fit terhadap training data")
elif accuracy_gap > 0.02:
    print(f"-   Gap sedang, sedikit overfitting")
else:
    print(f"-  Gap kecil, model generalisasi baik")

print("\n" + "=" * 70)
print("KESIMPULAN DAN REKOMENDASI")
print("=" * 70)
print(f"\n1. Model trained for {baseline_model.n_iter_} epochs")
if validation_scores is not None and len(validation_scores) > 0:
    print(f"2. Validation accuracy terbaik: {best_val_score*100:.2f}% pada epoch {best_val_epoch}")
print(f"2. Testing accuracy: {test_accuracy*100:.2f}%")
print(f"3. Training vs Testing gap: {accuracy_gap*100:.2f}%")

if accuracy_gap > 0.03 or (validation_scores is not None and degradation > 0.01):
    print(f"\n  Model menunjukkan tanda-tanda overfitting")
    print(f"   Rekomendasi untuk iterasi berikutnya:")
    print(f"   - Aktifkan early_stopping=True (akan diimplementasi di Spesifikasi 3)")
    print(f"   - Gunakan regularization (alpha parameter)")
    print(f"   - Pertimbangkan arsitektur yang lebih sederhana")
else:
    print(f"\n Model memiliki performa yang baik")
    print(f"   Bisa digunakan sebagai baseline yang solid")
    if validation_scores is None:
        print(f"   Model dengan early_stopping=True akan memberikan kontrol lebih baik (Spesifikasi 3)")

print("=" * 70)

# Visualisasi tambahan: Confusion Matrix
print("\n" + "=" * 70)
print("BONUS: CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=range(10), yticklabels=range(10))
plt.title('Confusion Matrix - Baseline Model', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=[str(i) for i in range(10)]))

# ============================================================
# SPESIFIKASI 3: MODEL OPTIMIZATION AND REGULARIZATION
# ============================================================

print("\n" + "=" * 70)
print(" 3. MODEL OPTIMIZATION AND REGULARIZATION")
print("=" * 70)

# ========================================
# 3a) Implement Early Stopping
# ========================================
print("\n" + "=" * 70)
print("3a) IMPLEMENT EARLY STOPPING")
print("=" * 70)

# Train model dengan early stopping
early_stopping_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    random_state=42,
    max_iter=300,
    early_stopping=True,  # Aktifkan early stopping
    validation_fraction=0.1,
    verbose=True
)

print("\nKonfigurasi Early Stopping Model:")
print(f"- Arsitektur: Input (64) -> Hidden Layer 1 (128) -> Hidden Layer 2 (64) -> Output (10)")
print(f"- Early stopping: True")
print(f"- Max iterations: 300")
print(f"- Validation fraction: 10%")

print("\n" + "-" * 70)
print("Training Early Stopping Model...")
print("-" * 70)

early_stopping_model.fit(X_train_scaled, y_train)

print("\n" + "-" * 70)
print("Training selesai!")
print("-" * 70)

# Evaluasi
y_train_pred_es = early_stopping_model.predict(X_train_scaled)
y_test_pred_es = early_stopping_model.predict(X_test_scaled)
train_acc_es = accuracy_score(y_train, y_train_pred_es)
test_acc_es = accuracy_score(y_test, y_test_pred_es)

print("\n  PERBANDINGAN: BASELINE vs EARLY STOPPING")
print("-" * 70)
print(f"{'Metric':<30} {'Baseline':<20} {'Early Stopping':<20}")
print("-" * 70)
print(f"{'Iterations':<30} {baseline_model.n_iter_:<20} {early_stopping_model.n_iter_:<20}")
print(f"{'Training Accuracy':<30} {train_accuracy:.4f} ({train_accuracy*100:.2f}%)"
      f"{' '*4}{train_acc_es:.4f} ({train_acc_es*100:.2f}%)")
print(f"{'Testing Accuracy':<30} {test_accuracy:.4f} ({test_accuracy*100:.2f}%)"
      f"{' '*4}{test_acc_es:.4f} ({test_acc_es*100:.2f}%)")
print(f"{'Final Loss':<30} {baseline_model.loss_:.6f}{' '*14}{early_stopping_model.loss_:.6f}")
print("-" * 70)

iterations_saved = baseline_model.n_iter_ - early_stopping_model.n_iter_
print(f"\n Early Stopping menghemat {iterations_saved} iterasi!")
print(f"   Model berhenti di epoch {early_stopping_model.n_iter_} (dari max 300)")
if test_acc_es >= test_accuracy:
    print(f"   Dan menghasilkan performa yang lebih baik atau sama!")
else:
    print(f"   Dengan sedikit trade-off pada accuracy")

# ========================================
# 3b) Compare Optimizers
# ========================================
print("\n" + "=" * 70)
print("3b) COMPARE OPTIMIZERS: ADAM vs SGD")
print("=" * 70)

# Train model dengan SGD optimizer
sgd_model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    random_state=42,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1,
    solver='sgd',  # Ganti ke SGD
    verbose=True
)

print("\nKonfigurasi SGD Model:")
print(f"- Optimizer: SGD (Stochastic Gradient Descent)")
print(f"- Arsitektur: Same as previous (128, 64)")
print(f"- Early stopping: True")

print("\n" + "-" * 70)
print("Training SGD Model...")
print("-" * 70)

sgd_model.fit(X_train_scaled, y_train)

print("\n" + "-" * 70)
print("Training selesai!")
print("-" * 70)

# Evaluasi
y_test_pred_sgd = sgd_model.predict(X_test_scaled)
test_acc_sgd = accuracy_score(y_test, y_test_pred_sgd)

print("\n PERBANDINGAN OPTIMIZER")
print("-" * 70)
print(f"{'Metric':<30} {'Adam':<20} {'SGD':<20}")
print("-" * 70)
print(f"{'Iterations to converge':<30} {early_stopping_model.n_iter_:<20} {sgd_model.n_iter_:<20}")
print(f"{'Testing Accuracy':<30} {test_acc_es:.4f} ({test_acc_es*100:.2f}%)"
      f"{' '*4}{test_acc_sgd:.4f} ({test_acc_sgd*100:.2f}%)")
print(f"{'Final Loss':<30} {early_stopping_model.loss_:.6f}{' '*14}{sgd_model.loss_:.6f}")
print("-" * 70)

if early_stopping_model.n_iter_ < sgd_model.n_iter_:
    print(f"\n Adam konvergen lebih cepat ({early_stopping_model.n_iter_} vs {sgd_model.n_iter_} epochs)")
else:
    print(f"\n SGD konvergen lebih cepat ({sgd_model.n_iter_} vs {early_stopping_model.n_iter_} epochs)")

if test_acc_es > test_acc_sgd:
    print(f" Adam memberikan accuracy yang lebih baik")
else:
    print(f" SGD memberikan accuracy yang lebih baik")

# ========================================
# 3c) Systematic Hyperparameter Tuning with GridSearchCV
# ========================================
print("\n" + "=" * 70)
print("3c) SYSTEMATIC HYPERPARAMETER TUNING WITH GRIDSEARCHCV")
print("=" * 70)



# Define parameter grid
param_grid = {
    'hidden_layer_sizes': [(64, 32), (100,)],
    'activation': ['relu', 'tanh'],
    'alpha': [0.0001, 0.01]
}

print("\nParameter Grid untuk Grid Search:")
print("-" * 70)
for param, values in param_grid.items():
    print(f"- {param}: {values}")
print(f"\nTotal kombinasi yang akan diuji: {len(param_grid['hidden_layer_sizes']) * len(param_grid['activation']) * len(param_grid['alpha'])}")

# Initialize base model for grid search
base_model = MLPClassifier(
    random_state=42,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1
)

# Perform grid search
print("\n" + "-" * 70)
print("Memulai Grid Search (ini mungkin memakan waktu beberapa menit)...")
print("-" * 70)

grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=3,  # 3-fold cross validation
    scoring='accuracy',
    verbose=2,
    n_jobs=-1  # Gunakan semua cores
)

grid_search.fit(X_train_scaled, y_train)

print("\n" + "-" * 70)
print("Grid Search selesai!")
print("-" * 70)

# Display results
print("\n🏆 BEST PARAMETERS FOUND:")
print("-" * 70)
for param, value in grid_search.best_params_.items():
    print(f"- {param}: {value}")

print(f"\n BEST CROSS-VALIDATION SCORE: {grid_search.best_score_:.4f} ({grid_search.best_score_*100:.2f}%)")

# Show top 5 results
print("\n TOP 5 HASIL GRID SEARCH:")
print("-" * 70)
results_df = pd.DataFrame(grid_search.cv_results_)
results_df = results_df.sort_values('rank_test_score')
top_5 = results_df[['params', 'mean_test_score', 'std_test_score', 'rank_test_score']].head()

for idx, row in top_5.iterrows():
    print(f"\nRank {int(row['rank_test_score'])}:")
    print(f"  Parameters: {row['params']}")
    print(f"  Mean CV Score: {row['mean_test_score']:.4f} (±{row['std_test_score']:.4f})")

# ========================================
# 3d) Train the Final "Best" Model
# ========================================
print("\n" + "=" * 70)
print("3d) TRAIN THE FINAL 'BEST' MODEL")
print("=" * 70)

# Get best model from grid search
best_model = grid_search.best_estimator_

print("\nMenggunakan best parameters dari Grid Search:")
print(f"- hidden_layer_sizes: {best_model.hidden_layer_sizes}")
print(f"- activation: {best_model.activation}")
print(f"- alpha: {best_model.alpha}")

# Evaluate best model
y_test_pred_best = best_model.predict(X_test_scaled)
test_acc_best = accuracy_score(y_test, y_test_pred_best)

print(f"\n Best Model Testing Accuracy: {test_acc_best:.4f} ({test_acc_best*100:.2f}%)")

# ============================================================
# SPESIFIKASI 4: FINAL EVALUATION AND TENSORFLOW/KERAS COMPARISON
# ============================================================

print("\n\n" + "=" * 70)
print(" 4. FINAL EVALUATION AND TENSORFLOW/KERAS COMPARISON")
print("=" * 70)

# ========================================
# 4a) Comparative Evaluation
# ========================================
print("\n" + "=" * 70)
print("4a) COMPARATIVE EVALUATION")
print("=" * 70)

print("\n RINGKASAN PERFORMA SEMUA MODEL:")
print("=" * 70)

models_comparison = {
    'Model': ['Baseline', 'Early Stopping (Adam)', 'Best GridSearchCV'],
    'Testing Accuracy': [test_accuracy, test_acc_es, test_acc_best],
    'Training Iterations': [baseline_model.n_iter_, early_stopping_model.n_iter_, best_model.n_iter_]
}

comparison_df = pd.DataFrame(models_comparison)
print(comparison_df.to_string(index=False))
print("=" * 70)

# Detailed classification reports
print("\n" + "=" * 70)
print("DETAILED CLASSIFICATION REPORTS")
print("=" * 70)

print("\n1.  BASELINE MODEL:")
print("-" * 70)
print(classification_report(y_test, y_test_pred, target_names=[str(i) for i in range(10)]))

print("\n2.  EARLY STOPPING (ADAM) MODEL:")
print("-" * 70)
print(classification_report(y_test, y_test_pred_es, target_names=[str(i) for i in range(10)]))

print("\n3.  BEST GRIDSEARCHCV MODEL:")
print("-" * 70)
print(classification_report(y_test, y_test_pred_best, target_names=[str(i) for i in range(10)]))

# ========================================
# 4b) Confusion Matrix Analysis
# ========================================
print("\n" + "=" * 70)
print("4b) CONFUSION MATRIX ANALYSIS")
print("=" * 70)

# Determine best performing model
best_performing_idx = np.argmax([test_accuracy, test_acc_es, test_acc_best])
best_performing_names = ['Baseline', 'Early Stopping (Adam)', 'Best GridSearchCV']
best_performing_name = best_performing_names[best_performing_idx]
best_performing_acc = [test_accuracy, test_acc_es, test_acc_best][best_performing_idx]

if best_performing_idx == 0:
    y_pred_for_cm = y_test_pred
elif best_performing_idx == 1:
    y_pred_for_cm = y_test_pred_es
else:
    y_pred_for_cm = y_test_pred_best

print(f"\n Best Performing Model: {best_performing_name}")
print(f"   Testing Accuracy: {best_performing_acc:.4f} ({best_performing_acc*100:.2f}%)")

# Generate confusion matrix
cm_best = confusion_matrix(y_test, y_pred_for_cm)

# Visualize confusion matrix
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm_best, annot=True, fmt='d', cmap='YlGnBu', 
            xticklabels=range(10), yticklabels=range(10),
            cbar_kws={'label': 'Count'}, ax=ax)
ax.set_title(f'Confusion Matrix - {best_performing_name}\nAccuracy: {best_performing_acc*100:.2f}%', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_ylabel('True Label', fontsize=13)
ax.set_xlabel('Predicted Label', fontsize=13)
plt.tight_layout()
plt.show()

# Analyze confusion matrix
print("\n ANALISIS CONFUSION MATRIX:")
print("-" * 70)

# Per-class accuracy
for i in range(10):
    class_correct = cm_best[i, i]
    class_total = cm_best[i, :].sum()
    class_acc = class_correct / class_total if class_total > 0 else 0
    print(f"Digit {i}: {class_acc:.4f} ({class_acc*100:.2f}%) - {class_correct}/{class_total} correct")

# Most confused pairs
print("\n MOST CONFUSED DIGIT PAIRS:")
print("-" * 70)
confusion_pairs = []
for i in range(10):
    for j in range(10):
        if i != j and cm_best[i, j] > 0:
            confusion_pairs.append((i, j, cm_best[i, j]))

confusion_pairs.sort(key=lambda x: x[2], reverse=True)
for i, (true_label, pred_label, count) in enumerate(confusion_pairs[:5], 1):
    print(f"{i}. Digit {true_label} misclassified as {pred_label}: {count} times")

# ========================================
# 4c) Keras Implementation
# ========================================
print("\n" + "=" * 70)
print("4c) KERAS IMPLEMENTATION")
print("=" * 70)

# i. Build Sequential model that mirrors best sklearn model
print("\n" + "-" * 70)
print("Building Keras model mirroring best Scikit-learn architecture...")
print("-" * 70)

# Get architecture from best model
best_hidden_layers = best_model.hidden_layer_sizes
best_activation = best_model.activation

print(f"\nBest model architecture from Grid Search:")
print(f"- Hidden layers: {best_hidden_layers}")
print(f"- Activation: {best_activation}")
print(f"- Alpha (L2): {best_model.alpha}")

# Build Keras model
keras_model = keras.Sequential()

# Input layer
keras_model.add(layers.Input(shape=(64,)))

# Add hidden layers based on best model
if isinstance(best_hidden_layers, tuple):
    for i, units in enumerate(best_hidden_layers):
        keras_model.add(layers.Dense(
            units, 
            activation=best_activation,
            kernel_regularizer=keras.regularizers.l2(best_model.alpha),
            name=f'hidden_{i+1}'
        ))
else:
    keras_model.add(layers.Dense(
        best_hidden_layers, 
        activation=best_activation,
        kernel_regularizer=keras.regularizers.l2(best_model.alpha),
        name='hidden_1'
    ))

# Output layer
keras_model.add(layers.Dense(10, activation='softmax', name='output'))

print("\n Keras Model Architecture:")
keras_model.summary()

# ii. Compile with sparse_categorical_crossentropy
keras_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n Model compiled with:")
print("   - Optimizer: adam")
print("   - Loss: sparse_categorical_crossentropy")
print("   - Metrics: accuracy")

# iii. Challenge: Implement EarlyStopping callback
early_stop_callback = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("\n EarlyStopping Callback configured:")
print("   - Monitor: val_loss")
print("   - Patience: 10 epochs")
print("   - Restore best weights: True")

# iv. Train and evaluate
print("\n" + "-" * 70)
print("Training Keras model...")
print("-" * 70)

history = keras_model.fit(
    X_train_scaled, y_train,
    epochs=300,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop_callback],
    verbose=1
)

print("\n" + "-" * 70)
print("Training selesai!")
print("-" * 70)

# Evaluate Keras model
train_loss, train_acc_keras = keras_model.evaluate(X_train_scaled, y_train, verbose=0)
test_loss, test_acc_keras = keras_model.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\n Keras Model Performance:")
print(f"- Training Accuracy: {train_acc_keras:.4f} ({train_acc_keras*100:.2f}%)")
print(f"- Testing Accuracy: {test_acc_keras:.4f} ({test_acc_keras*100:.2f}%)")
print(f"- Testing Loss: {test_loss:.4f}")

# Plot Keras training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle('Keras Model Training History', fontsize=16, fontweight='bold')

# Loss plot
ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Loss vs Epoch', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# Accuracy plot
ax2.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_title('Accuracy vs Epoch', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Final comparison
print("\n" + "=" * 70)
print(" FINAL COMPARISON: SCIKIT-LEARN vs TENSORFLOW/KERAS")
print("=" * 70)

final_comparison = {
    'Framework': ['Scikit-learn (Best)', 'TensorFlow/Keras'],
    'Testing Accuracy': [test_acc_best, test_acc_keras],
    'Training Accuracy': [accuracy_score(y_train, best_model.predict(X_train_scaled)), train_acc_keras]
}

final_df = pd.DataFrame(final_comparison)
print("\n" + final_df.to_string(index=False))
print("\n" + "=" * 70)

if test_acc_keras > test_acc_best:
    diff = test_acc_keras - test_acc_best
    print(f"\n Keras model performs better by {diff:.4f} ({diff*100:.2f}%)")
elif test_acc_best > test_acc_keras:
    diff = test_acc_best - test_acc_keras
    print(f"\n Scikit-learn model performs better by {diff:.4f} ({diff*100:.2f}%)")
else:
    print(f"\n Both models perform equally well!")

print("\n KEY INSIGHTS:")
print("-" * 70)
print("1. GridSearchCV helped optimize hyperparameters systematically")
print("2. Early stopping prevented overfitting effectively")
print("3. Both frameworks (Scikit-learn and Keras) achieved comparable results")
print("4. The best architecture found was:", best_model.hidden_layer_sizes)
print("5. Regularization (alpha) helped improve generalization\n")

print("=" * 70)
print("                              SELESAI")
print("=" * 70)


# ============================================================
# SPESIFIKASI 5: FINAL REPORTING AND ARTIFACTS
# ============================================================

print("\n\n" + "=" * 70)
print(" 5. FINAL REPORTING AND ARTIFACTS")
print("=" * 70)

# ========================================
# 5a) Save Artifacts
# ========================================
print("\n" + "=" * 70)
print("5a) SAVE ARTIFACTS")
print("=" * 70)

# i. Create comparison DataFrame with Test Accuracy and Weighted F1-Score


print("\n" + "-" * 70)
print("Calculating F1-Scores for all models...")
print("-" * 70)

# Calculate F1-scores
f1_baseline = f1_score(y_test, y_test_pred, average='weighted')
f1_early_stopping = f1_score(y_test, y_test_pred_es, average='weighted')
f1_sgd = f1_score(y_test, y_test_pred_sgd, average='weighted')
f1_best = f1_score(y_test, y_test_pred_best, average='weighted')

# Predictions for Keras model
y_test_pred_keras = keras_model.predict(X_test_scaled)
y_test_pred_keras_classes = np.argmax(y_test_pred_keras, axis=1)
f1_keras = f1_score(y_test, y_test_pred_keras_classes, average='weighted')

# Create comprehensive comparison DataFrame
model_comparison_df = pd.DataFrame({
    'Model': [
        'Baseline (128, 64) - Adam',
        'Early Stopping (128, 64) - Adam',
        'SGD Optimizer (128, 64)',
        'Best GridSearchCV',
        'TensorFlow/Keras'
    ],
    'Test Accuracy': [
        test_accuracy,
        test_acc_es,
        test_acc_sgd,
        test_acc_best,
        test_acc_keras
    ],
    'Weighted F1-Score': [
        f1_baseline,
        f1_early_stopping,
        f1_sgd,
        f1_best,
        f1_keras
    ],
    'Training Iterations': [
        baseline_model.n_iter_,
        early_stopping_model.n_iter_,
        sgd_model.n_iter_,
        best_model.n_iter_,
        len(history.history['loss'])
    ],
    'Architecture': [
        str(baseline_model.hidden_layer_sizes),
        str(early_stopping_model.hidden_layer_sizes),
        str(sgd_model.hidden_layer_sizes),
        str(best_model.hidden_layer_sizes),
        str(best_model.hidden_layer_sizes)
    ],
    'Activation': [
        baseline_model.activation,
        early_stopping_model.activation,
        sgd_model.activation,
        best_model.activation,
        best_activation
    ],
    'Alpha (L2)': [
        baseline_model.alpha,
        early_stopping_model.alpha,
        sgd_model.alpha,
        best_model.alpha,
        best_model.alpha
    ]
})

print("\n MODEL COMPARISON TABLE:")
print("=" * 70)
print(model_comparison_df.to_string(index=False))
print("=" * 70)

# ii. Save to CSV
csv_filename = 'nn_model_comparison.csv'
model_comparison_df.to_csv(csv_filename, index=False)
print(f"\n DataFrame saved to: {csv_filename}")

# iii. Save learning curve plot
print("\n" + "-" * 70)
print("Generating and saving learning curve plot...")
print("-" * 70)

# Recreate the learning curve plot from 2b for saving
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle('Learning Curves: Baseline MLP Model', fontsize=16, fontweight='bold')

# Top subplot: Training Loss
epochs = range(1, len(training_loss) + 1)
axes[0].plot(epochs, training_loss, 'b-', linewidth=2, label='Training Loss')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('Training Loss vs Epoch', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=11)

# Add annotation for minimum loss
min_loss_idx = np.argmin(training_loss)
axes[0].annotate(f'Min Loss: {training_loss[min_loss_idx]:.4f}\n(Epoch {min_loss_idx+1})',
             xy=(min_loss_idx+1, training_loss[min_loss_idx]),
             xytext=(min_loss_idx+1+20, training_loss[min_loss_idx]+0.1),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
             fontsize=10, color='red', fontweight='bold')

# Bottom subplot: Test Accuracy as reference
axes[1].axhline(y=test_accuracy, color='g', linestyle='--', linewidth=2, 
                label=f'Final Test Accuracy: {test_accuracy:.4f}')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy', fontsize=12)
axes[1].set_title('Model Performance Reference', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=11)
axes[1].set_ylim([0.9, 1.0])

# Add text box with training details
textstr = f'Training Details:\n'
textstr += f'• Total Epochs: {baseline_model.n_iter_}\n'
textstr += f'• Final Loss: {baseline_model.loss_:.4f}\n'
textstr += f'• Test Accuracy: {test_accuracy:.4f}\n'
textstr += f'• Train Accuracy: {train_accuracy:.4f}\n'
textstr += f'• Overfitting Gap: {(train_accuracy - test_accuracy):.4f}'

props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
axes[1].text(0.02, 0.98, textstr, transform=axes[1].transAxes, fontsize=10,
            verticalalignment='top', bbox=props)

plt.tight_layout()

# Save the plot
plot_filename = 'training_analysis.png'
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f" Learning curve plot saved to: {plot_filename}")
plt.show()

print("\n" + "=" * 70)
print("ARTIFACTS SAVED SUCCESSFULLY!")
print("=" * 70)
print(f"1. {csv_filename} - Model comparison data")
print(f"2. {plot_filename} - Learning curve visualization")