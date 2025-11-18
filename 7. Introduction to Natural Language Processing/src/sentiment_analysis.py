import pandas as pd
import numpy as np
import re
import time
import matplotlib.pyplot as plt
import seaborn as sns
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

tqdm.pandas()

# ============================================================================
# 1a. DATA LOADING DAN SUBSETTING
# ============================================================================

# Load data IMDB dan ambil subset (spy ga lama)
def load_and_subset_data(filepath, n_samples=5000):
    print("Loading IMDB dataset...")
    df = pd.read_csv(filepath)
    
    # Ambil sample seimbang: 5000 positive, 5000 negative
    pos_reviews = df[df['sentiment'] == 'positive'].sample(n=n_samples, random_state=42)
    neg_reviews = df[df['sentiment'] == 'negative'].sample(n=n_samples, random_state=42)
    
    df_subset = pd.concat([pos_reviews, neg_reviews], ignore_index=True)
    df_subset = df_subset.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Dataset loaded: {len(df_subset)} reviews")
    return df_subset

# Load dan subset data
df = load_and_subset_data('IMDB Dataset.csv', n_samples=5000)

# ============================================================================
# EDA
# ============================================================================

print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

print("\n1. Dataset Info:")
print(df.info())

# Cek missing values
print("\n2. Missing Values:")
print(df.isnull().sum())

# Cek balance class
print("\n3. Class Distribution:")
print(df['sentiment'].value_counts())
print(f"\nPersentase:")
print(df['sentiment'].value_counts(normalize=True) * 100)

# Visualisasi class distribution
plt.figure(figsize=(8, 5))
df['sentiment'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Class Distribution (Balanced Subset)', fontsize=14, fontweight='bold')
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300)
print("\nSaved: class_distribution.png")

# Statistik panjang review
df['review_length'] = df['review'].apply(lambda x: len(x.split()))
print("\n4. Review Length Statistics:")
print(df['review_length'].describe())

# Visualisasi panjang review
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
df.boxplot(column='review_length', by='sentiment', ax=plt.gca())
plt.title('Review Length by Sentiment')
plt.suptitle('')
plt.xlabel('Sentiment')
plt.ylabel('Number of Words')

plt.subplot(1, 2, 2)
df['review_length'].hist(bins=50, edgecolor='black')
plt.title('Overall Review Length Distribution')
plt.xlabel('Number of Words')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('review_length_analysis.png', dpi=300)
print("Saved: review_length_analysis.png")

# Sample reviews
print("\n5. Sample Reviews:")
print("\nPositive Review Example:")
print(df[df['sentiment'] == 'positive']['review'].iloc[0][:300] + "...")
print("\nNegative Review Example:")
print(df[df['sentiment'] == 'negative']['review'].iloc[0][:300] + "...")

# ============================================================================
# 1b. FUNGSI PREPROCESSING: STEMMING VS LEMMATIZATION
# ============================================================================

# Preprocessing STEMMING
def preprocess_text_stem(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation dan numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    
    return ' '.join(tokens)


# Preprocessing LEMMATIZATION
def preprocess_text_lemma(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation dan numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)


# ============================================================================
# 1c. APPLY PREPROCESSING
# ============================================================================

print("\n" + "="*60)
print("APPLYING PREPROCESSING FUNCTIONS")
print("="*60)

# Apply stemming
print("\nApplying stemming preprocessing...")
df['clean_stemmed'] = df['review'].progress_apply(preprocess_text_stem)
print("Stemming complete")

# Apply lemmatization
print("Applying lemmatization preprocessing...")
df['clean_lemmatized'] = df['review'].progress_apply(preprocess_text_lemma)
print("Lemmatization complete")

# ============================================================================
# KOMPARASI HASIL PREPROCESSING
# ============================================================================

print("\n" + "="*60)
print("PREPROCESSING COMPARISON")
print("="*60)

sample_idx = 0
print(f"\nOriginal Review (first 200 chars):")
print(df['review'].iloc[sample_idx][:200] + "...")

print(f"\nStemmed Version (first 200 chars):")
print(df['clean_stemmed'].iloc[sample_idx][:200] + "...")

print(f"\nLemmatized Version (first 200 chars):")
print(df['clean_lemmatized'].iloc[sample_idx][:200] + "...")

# Hitung rata-rata jumlah token
df['stemmed_tokens'] = df['clean_stemmed'].apply(lambda x: len(x.split()))
df['lemmatized_tokens'] = df['clean_lemmatized'].apply(lambda x: len(x.split()))

print("\nToken Count Comparison:")
print(f"Average tokens after stemming: {df['stemmed_tokens'].mean():.2f}")
print(f"Average tokens after lemmatization: {df['lemmatized_tokens'].mean():.2f}")

# Save hasil preprocessing
df_output = df[['review', 'sentiment', 'clean_stemmed', 'clean_lemmatized']]
df_output.to_csv('preprocessed_data.csv', index=False)
print("\nSaved: preprocessed_data.csv")

# ============================================================================
# TASK 2: APPROACH 1 - OPTIMIZING FREQUENCY-BASED MODELS (GRIDSEARCHCV)
# ============================================================================


print("\n\n" + "="*60)
print("OPTIMIZING FREQUENCY-BASED MODELS")
print("="*60)

# Encode sentiment -> binary
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# ============================================================================
# 2a. BUILD COMPREHENSIVE PIPELINE
# ============================================================================

print("\n" + "="*60)
print("BUILDING PIPELINE & PARAMETER GRID")
print("="*60)

# Setup pipeline
pipeline = Pipeline([
    ('vectorizer', CountVectorizer()),
    ('classifier', MultinomialNB())
])

# Parameter grid untuk test semua kombinasi
param_grid = [
    {
        'vectorizer': [CountVectorizer()],
        'classifier': [MultinomialNB(), LogisticRegression(solver='liblinear', max_iter=1000)]
    },
    {
        'vectorizer': [TfidfVectorizer()],
        'classifier': [MultinomialNB(), LogisticRegression(solver='liblinear', max_iter=1000)]
    }
]

print("\nPipeline Steps:")
print("1. Vectorizer: CountVectorizer (BoW) or TfidfVectorizer")
print("2. Classifier: MultinomialNB or LogisticRegression")
print(f"\nTotal combinations: 4 (2 vectorizers x 2 classifiers)")

# ============================================================================
# 2b. GRIDSEARCH #1 - STEMMED DATA
# ============================================================================

print("\n" + "="*60)
print("GRIDSEARCH #1: STEMMED DATA")
print("="*60)

# Split data stemmed
X_stem = df['clean_stemmed']
y = df['label']

X_train_stem, X_test_stem, y_train, y_test = train_test_split(
    X_stem, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {len(X_train_stem)} reviews")
print(f"Test set: {len(X_test_stem)} reviews")

# GridSearchCV untuk stemmed data
grid_search_stem = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=5, 
    scoring='accuracy',
    verbose=2,
    n_jobs=-1
)

print("\nRunning GridSearchCV on stemmed data...")
print("This may take several minutes...\n")

start_time = time.time()
grid_search_stem.fit(X_train_stem, y_train)
elapsed_time = time.time() - start_time

print(f"\nGridSearch completed in {elapsed_time/60:.2f} minutes")
print(f"\nBest Parameters (Stemmed):")
print(f"  Vectorizer: {grid_search_stem.best_params_['vectorizer'].__class__.__name__}")
print(f"  Classifier: {grid_search_stem.best_params_['classifier'].__class__.__name__}")
print(f"\nBest CV Score (Stemmed): {grid_search_stem.best_score_:.4f}")

# Simpan hasil
best_model_stem = grid_search_stem.best_estimator_
best_score_stem = grid_search_stem.best_score_
best_params_stem = grid_search_stem.best_params_

# ============================================================================
# 2b. GRIDSEARCH #2 - LEMMATIZED DATA
# ============================================================================

print("\n" + "="*60)
print("GRIDSEARCH #2: LEMMATIZED DATA")
print("="*60)

# Split data lemmatized
X_lemma = df['clean_lemmatized']

X_train_lemma, X_test_lemma, y_train, y_test = train_test_split(
    X_lemma, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {len(X_train_lemma)} reviews")
print(f"Test set: {len(X_test_lemma)} reviews")

# GridSearchCV untuk lemmatized data
grid_search_lemma = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=5, 
    scoring='accuracy',
    verbose=2,
    n_jobs=-1
)

print("\nRunning GridSearchCV on lemmatized data...")
print("This may take several minutes...\n")

start_time = time.time()
grid_search_lemma.fit(X_train_lemma, y_train)
elapsed_time = time.time() - start_time

print(f"\nGridSearch completed in {elapsed_time/60:.2f} minutes")
print(f"\nBest Parameters (Lemmatized):")
print(f"  Vectorizer: {grid_search_lemma.best_params_['vectorizer'].__class__.__name__}")
print(f"  Classifier: {grid_search_lemma.best_params_['classifier'].__class__.__name__}")
print(f"\nBest CV Score (Lemmatized): {grid_search_lemma.best_score_:.4f}")

# Simpan hasil
best_model_lemma = grid_search_lemma.best_estimator_
best_score_lemma = grid_search_lemma.best_score_
best_params_lemma = grid_search_lemma.best_params_

# ============================================================================
# 2c. IDENTIFIKASI MODEL TERBAIK SECARA KESELURUHAN
# ============================================================================

print("\n" + "="*60)
print("COMPARISON & BEST MODEL SELECTION")
print("="*60)

print("\nResults Summary:")
print(f"Stemmed     - Best Score: {best_score_stem:.4f} | {best_params_stem['vectorizer'].__class__.__name__} + {best_params_stem['classifier'].__class__.__name__}")
print(f"Lemmatized  - Best Score: {best_score_lemma:.4f} | {best_params_lemma['vectorizer'].__class__.__name__} + {best_params_lemma['classifier'].__class__.__name__}")

# Tentukan model terbaik overall
if best_score_stem > best_score_lemma:
    print(f"\nWINNER: Stemmed preprocessing")
    final_model = best_model_stem
    final_preprocessing = 'stemmed'
    X_train_final = X_train_stem
    X_test_final = X_test_stem
    final_score = best_score_stem
    final_params = best_params_stem
else:
    print(f"\nWINNER: Lemmatized preprocessing")
    final_model = best_model_lemma
    final_preprocessing = 'lemmatized'
    X_train_final = X_train_lemma
    X_test_final = X_test_lemma
    final_score = best_score_lemma
    final_params = best_params_lemma

print(f"\nFinal Best Model Configuration:")
print(f"  Preprocessing: {final_preprocessing}")
print(f"  Vectorizer: {final_params['vectorizer'].__class__.__name__}")
print(f"  Classifier: {final_params['classifier'].__class__.__name__}")
print(f"  CV Score: {final_score:.4f}")

# Train final model on full training set (sudah di-fit saat GridSearch)
print("\n" + "="*60)
print("FINAL MODEL EVALUATION")
print("="*60)

# Predict on test set
y_pred = final_model.predict(X_test_final)

# Evaluation
print("\nTest Set Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# Simpan model terbaik untuk Task 4
best_frequency_model = final_model
best_frequency_X_test = X_test_final
best_frequency_y_test = y_test
best_frequency_y_pred = y_pred
best_frequency_preprocessing = final_preprocessing

print("\nBest frequency-based model saved for final comparison (Task 4)")

# ============================================================================
# TASK 3: APPROACH 2 - SENTIMENT ANALYSIS WITH WORD EMBEDDINGS
# ============================================================================

print("\n\n" + "="*60)
print("SENTIMENT ANALYSIS WITH WORD EMBEDDINGS")
print("="*60)

# ============================================================================
# 3a. LOAD PRE-TRAINED EMBEDDINGS
# ============================================================================

print("\n" + "="*60)
print("LOADING GLOVE EMBEDDINGS")
print("="*60)

def load_glove_embeddings(filepath):
    print(f"Loading GloVe embeddings from {filepath}...")
    embeddings_dict = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading GloVe"):
            values = line.split()
            word = values[0]
            vector = np.array(values[1:], dtype='float32')
            embeddings_dict[word] = vector
    
    print(f"Loaded {len(embeddings_dict)} word vectors")
    return embeddings_dict

glove_embeddings = load_glove_embeddings('glove.6B.100d.txt')

# Cek dimensi embedding
sample_word = list(glove_embeddings.keys())[0]
embedding_dim = len(glove_embeddings[sample_word])
print(f"Embedding dimension: {embedding_dim}")

# ============================================================================
# 3b. CREATE DOCUMENT VECTORS
# ============================================================================

print("\n" + "="*60)
print("CREATING DOCUMENT VECTORS")
print("="*60)

def get_document_vector(text, embeddings_dict, embedding_dim=100):
    # Tokenize text
    words = text.split()
    
    # Collect word vectors
    word_vectors = []
    for word in words:
        if word in embeddings_dict:
            word_vectors.append(embeddings_dict[word])
    
    # Handle empty case (no words in GloVe)
    if len(word_vectors) == 0:
        return np.zeros(embedding_dim)
    
    # Average word vectors
    doc_vector = np.mean(word_vectors, axis=0)
    return doc_vector

print("\nConverting reviews to document vectors...")
print("Using lemmatized text for embeddings...")

# ============================================================================
# 3c. CREATE FEATURE MATRIX
# ============================================================================

# Apply function ke semua reviews (lemmatized)
X_embeddings = np.array([
    get_document_vector(text, glove_embeddings, embedding_dim) 
    for text in tqdm(df['clean_lemmatized'], desc="Creating doc vectors")
])

print(f"\nFeature matrix created: {X_embeddings.shape}")
print(f"  Samples: {X_embeddings.shape[0]}")
print(f"  Features: {X_embeddings.shape[1]}")

# ============================================================================
# 3d. TRAIN CLASSIFIER
# ============================================================================

print("\n" + "="*60)
print("TRAINING EMBEDDING-BASED CLASSIFIER")
print("="*60)

# Split data
X_train_emb, X_test_emb, y_train_emb, y_test_emb = train_test_split(
    X_embeddings, df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print(f"\nTraining set: {len(X_train_emb)} samples")
print(f"Test set: {len(X_test_emb)} samples")

# Train LogisticRegression (MultinomialNB tidak cocok untuk dense vectors dengan nilai negatif)
print("\nTraining LogisticRegression on embeddings...")
embedding_model = LogisticRegression(solver='liblinear', max_iter=1000)

start_time = time.time()
embedding_model.fit(X_train_emb, y_train_emb)
elapsed_time = time.time() - start_time

print(f"Training completed in {elapsed_time:.2f} seconds")

# Predict
y_pred_emb = embedding_model.predict(X_test_emb)

# Evaluation
print("\nTest Set Performance:")
print(f"Accuracy: {accuracy_score(y_test_emb, y_pred_emb):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_emb, y_pred_emb, target_names=['Negative', 'Positive']))

# ============================================================================
# TASK 4: FINAL EVALUATION AND INTERPRETATION
# ============================================================================

print("\n\n" + "="*60)
print("FINAL EVALUATION AND INTERPRETATION")
print("="*60)

# ============================================================================
# 4a. COMPARATIVE EVALUATION
# ============================================================================

print("\n" + "="*60)
print("COMPARATIVE EVALUATION")
print("="*60)

print("\n1. BEST FREQUENCY-BASED MODEL")
print("-" * 60)
print(f"Preprocessing: {best_frequency_preprocessing}")
print(f"Vectorizer: {final_params['vectorizer'].__class__.__name__}")
print(f"Classifier: {final_params['classifier'].__class__.__name__}")
print(f"\nTest Set Performance:")
print(f"Accuracy: {accuracy_score(best_frequency_y_test, best_frequency_y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(best_frequency_y_test, best_frequency_y_pred, 
                          target_names=['Negative', 'Positive']))

print("\n2. WORD EMBEDDING MODEL")
print("-" * 60)
print(f"Embedding: GloVe (100d)")
print(f"Preprocessing: lemmatized")
print(f"Classifier: LogisticRegression")
print(f"\nTest Set Performance:")
print(f"Accuracy: {accuracy_score(y_test_emb, y_pred_emb):.4f}")
print("\nClassification Report:")
print(classification_report(y_test_emb, y_pred_emb, 
                          target_names=['Negative', 'Positive']))

# ============================================================================
# 4b. CREATE SUMMARY TABLE
# ============================================================================

print("\n" + "="*60)
print("SUMMARY TABLE")
print("="*60)


# Get metrics untuk frequency-based model
freq_precision, freq_recall, freq_f1, _ = precision_recall_fscore_support(
    best_frequency_y_test, best_frequency_y_pred, average=None
)
freq_accuracy = accuracy_score(best_frequency_y_test, best_frequency_y_pred)

# Get metrics untuk embedding model
emb_precision, emb_recall, emb_f1, _ = precision_recall_fscore_support(
    y_test_emb, y_pred_emb, average=None
)
emb_accuracy = accuracy_score(y_test_emb, y_pred_emb)

# Buat summary table
summary_data = {
    'Model': [
        f'Frequency-Based ({best_frequency_preprocessing})',
        'Word Embedding (GloVe)'
    ],
    'Accuracy': [freq_accuracy, emb_accuracy],
    'Precision (Positive)': [freq_precision[1], emb_precision[1]],
    'Recall (Positive)': [freq_recall[1], emb_recall[1]],
    'F1-Score (Positive)': [freq_f1[1], emb_f1[1]]
}

summary_df = pd.DataFrame(summary_data)
print("\n")
print(summary_df.to_string(index=False))

# Save ke .csv
summary_df.to_csv('sentiment_model_comparison.csv', index=False)
print("\nSaved: sentiment_model_comparison.csv")

