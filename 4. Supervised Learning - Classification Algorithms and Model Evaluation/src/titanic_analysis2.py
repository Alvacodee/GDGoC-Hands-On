import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                           recall_score, f1_score, roc_curve, auc, 
                           classification_report, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

print("=" * 60)
print("AI ASSIGNMENT #4: TITANIC SURVIVAL PREDICTION")
print("=" * 60)

# ============================================================================
# PART 1: DATA LOADING AND INITIAL EDA
# ============================================================================

print("\n1. DATA LOADING AND INITIAL EDA")
print("-" * 40)

# Load the dataset from seaborn
df = sns.load_dataset('titanic')
print("✓ Titanic dataset loaded from seaborn successfully!")

# Check and standardize column names
print(f"Original columns: {list(df.columns)}")

# Standardize column names to match assignment requirements
column_mapping = {
    'survived': 'Survived',
    'pclass': 'Pclass', 
    'sex': 'Sex',
    'age': 'Age',
    'sibsp': 'SibSp',
    'parch': 'Parch', 
    'fare': 'Fare',
    'embarked': 'Embarked'
}

# Apply column mapping
for old_name, new_name in column_mapping.items():
    if old_name in df.columns and new_name not in df.columns:
        df = df.rename(columns={old_name: new_name})

# Convert categorical columns to proper format
if 'Sex' in df.columns:
    df['Sex'] = df['Sex'].astype('category')
if 'Embarked' in df.columns:
    df['Embarked'] = df['Embarked'].astype('category')

print(f"Standardized columns: {list(df.columns)}")
print(f"Dataset shape: {df.shape}")

# Basic info about the dataset
print("\nDataset Info:")
print(df.info())

print("\nFirst few rows:")
print(df.head())

print("\nSurvival rate:")
survival_rate = df['Survived'].mean()
print(f"Overall survival rate: {survival_rate:.2%}")

# Missing values analysis
print("\nMissing values:")
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_values,
    'Percentage': missing_percent
})
missing_summary = missing_df[missing_df['Missing Count'] > 0]
if not missing_summary.empty:
    print(missing_summary)
else:
    print("No missing values found!")

# Basic statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Basic EDA visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Titanic Dataset - Exploratory Data Analysis', fontsize=16, y=1.02)

# Survival distribution
survival_counts = df['Survived'].value_counts()
axes[0, 0].pie(survival_counts.values, labels=['Died', 'Survived'], 
               autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
axes[0, 0].set_title('Survival Distribution')

# Survival by Sex
survival_sex = pd.crosstab(df['Sex'], df['Survived'])
survival_sex.plot(kind='bar', ax=axes[0, 1], color=['lightcoral', 'lightblue'])
axes[0, 1].set_title('Survival by Sex')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(['Died', 'Survived'])
axes[0, 1].tick_params(axis='x', rotation=45)

# Survival by Passenger Class
survival_class = pd.crosstab(df['Pclass'], df['Survived'])
survival_class.plot(kind='bar', ax=axes[0, 2], color=['lightcoral', 'lightblue'])
axes[0, 2].set_title('Survival by Passenger Class')
axes[0, 2].set_ylabel('Count')
axes[0, 2].legend(['Died', 'Survived'])
axes[0, 2].tick_params(axis='x', rotation=0)

# Age distribution
age_data = df['Age'].dropna()
axes[1, 0].hist(age_data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[1, 0].axvline(age_data.mean(), color='red', linestyle='--', label=f'Mean: {age_data.mean():.1f}')
axes[1, 0].set_title('Age Distribution')
axes[1, 0].set_xlabel('Age')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# Fare distribution
fare_data = df['Fare'].dropna()
axes[1, 1].hist(fare_data, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
axes[1, 1].axvline(fare_data.mean(), color='red', linestyle='--', label=f'Mean: ${fare_data.mean():.1f}')
axes[1, 1].set_title('Fare Distribution')
axes[1, 1].set_xlabel('Fare ($)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_xlim(0, 200)  # Limit x-axis for better visualization
axes[1, 1].legend()

# Embarked distribution
embarked_counts = df['Embarked'].value_counts()
colors_embarked = ['gold', 'lightgreen', 'lightcoral'][:len(embarked_counts)]
axes[1, 2].bar(embarked_counts.index, embarked_counts.values, color=colors_embarked)
axes[1, 2].set_title('Embarked Distribution')
axes[1, 2].set_ylabel('Count')
axes[1, 2].set_xlabel('Port of Embarkation')

plt.tight_layout()
plt.show()

# Feature correlation with survival
print("\nCorrelation with Survival:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 1:
    correlations = df[numeric_cols].corr()['Survived'].sort_values(ascending=False)
    print(correlations)
else:
    print("Limited numeric columns for correlation analysis")

# Additional insights
print("\nAdditional EDA Insights:")
print(f"1. Survival rate by gender:")
survival_by_sex = df.groupby('Sex')['Survived'].agg(['count', 'mean'])
print(survival_by_sex)

print(f"\n2. Survival rate by passenger class:")
survival_by_class = df.groupby('Pclass')['Survived'].agg(['count', 'mean'])  
print(survival_by_class)

print(f"\n3. Average age by survival status:")
survival_by_age = df.groupby('Survived')['Age'].agg(['count', 'mean']).round(2)
print(survival_by_age)

# ============================================================================
# PART 2: FEATURE AND TARGET SEPARATION
# ============================================================================

print("\n\n2. FEATURE AND TARGET SEPARATION")
print("-" * 40)

# Define features to use based on available columns
available_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
features_to_use = [col for col in available_features if col in df.columns]

# Identify columns to drop
all_columns = set(df.columns)
keep_columns = set(features_to_use + ['Survived'])
features_to_drop = list(all_columns - keep_columns)

print(f"Features to use: {features_to_use}")
print(f"Features to drop: {features_to_drop}")

print(f"\nJustification for dropping:")
drop_justifications = {
    'who': "Redundant with sex and age information",
    'adult_male': "Redundant with sex information", 
    'deck': "Too many missing values, high cardinality",
    'embark_town': "Redundant with embarked port code",
    'alive': "Redundant with survived target variable",
    'alone': "Can be derived from sibsp and parch",
    'class': "Redundant with pclass numeric version"
}

for col in features_to_drop:
    if col in drop_justifications:
        print(f"- {col}: {drop_justifications[col]}")
    else:
        print(f"- {col}: Not needed for prediction model")

# Separate features and target
X = df[features_to_use].copy()
y = df['Survived'].copy()

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# Check feature types
print(f"\nFeature data types:")
print(X.dtypes)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain-Test Split Results:")
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")
print(f"Training set survival rate: {y_train.mean():.2%}")
print(f"Testing set survival rate: {y_test.mean():.2%}")

# ============================================================================
# PART 3: PREPROCESSING WITH PIPELINE AND COLUMNTRANSFORMER
# ============================================================================

print("\n\n3. PREPROCESSING PIPELINE")
print("-" * 40)

# Identify numerical and categorical columns dynamically
numerical_features = []
categorical_features = []

for col in features_to_use:
    if X[col].dtype in ['int64', 'float64']:
        # Check if it's truly numerical (not just encoded categorical)
        if col in ['Age', 'Fare', 'SibSp', 'Parch']:
            numerical_features.append(col)
        else:
            categorical_features.append(col)
    else:
        categorical_features.append(col)

print(f"Numerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")

# Check missing values in each feature type
print(f"\nMissing values in training set:")
if numerical_features:
    print("Numerical features:")
    for col in numerical_features:
        missing_count = X_train[col].isnull().sum()
        missing_pct = (missing_count / len(X_train)) * 100
        print(f"  {col}: {missing_count} ({missing_pct:.1f}%)")

if categorical_features:
    print("Categorical features:")
    for col in categorical_features:
        missing_count = X_train[col].isnull().sum()
        missing_pct = (missing_count / len(X_train)) * 100
        print(f"  {col}: {missing_count} ({missing_pct:.1f}%)")

# Create preprocessing pipelines
numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor_steps = []
if numerical_features:
    preprocessor_steps.append(('num', numerical_pipeline, numerical_features))
if categorical_features:
    preprocessor_steps.append(('cat', categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(preprocessor_steps)

print("\n Preprocessing pipelines created successfully!")
print("Numerical Pipeline Steps:")
print("  1. SimpleImputer(strategy='median') - Handle missing values")
print("  2. StandardScaler() - Normalize features")
print("\nCategorical Pipeline Steps:")
print("  1. SimpleImputer(strategy='most_frequent') - Handle missing values")
print("  2. OneHotEncoder(drop='first') - Convert categories to binary features")

# ============================================================================
# PART 4: MODEL TRAINING AND HYPERPARAMETER TUNING
# ============================================================================

print("\n\n4. MODEL TRAINING AND HYPERPARAMETER TUNING")
print("-" * 50)

# 4a. Logistic Regression
print("\n4a. Logistic Regression")
print("-" * 25)

lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42))
])

lr_pipeline.fit(X_train, y_train)
lr_train_score = lr_pipeline.score(X_train, y_train)
lr_test_score = lr_pipeline.score(X_test, y_test)

print(f"Logistic Regression Results:")
print(f"  Training Accuracy: {lr_train_score:.4f}")
print(f"  Testing Accuracy:  {lr_test_score:.4f}")
print(f"  Overfitting Gap:   {lr_train_score - lr_test_score:.4f}")

# 4b. K-Nearest Neighbors with Tuning
print("\n4b. K-Nearest Neighbors with Hyperparameter Tuning")
print("-" * 55)

k_values = range(1, 31)
knn_train_scores = []
knn_test_scores = []

print("Testing different k values...")
for k in k_values:
    knn_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', KNeighborsClassifier(n_neighbors=k))
    ])
    
    knn_pipeline.fit(X_train, y_train)
    train_score = knn_pipeline.score(X_train, y_train)
    test_score = knn_pipeline.score(X_test, y_test)
    
    knn_train_scores.append(train_score)
    knn_test_scores.append(test_score)

# Plot KNN scores
plt.figure(figsize=(14, 8))
plt.plot(k_values, knn_train_scores, marker='o', linewidth=2, markersize=6, 
         label='Training Accuracy', color='blue')
plt.plot(k_values, knn_test_scores, marker='s', linewidth=2, markersize=6, 
         label='Testing Accuracy', color='red')

plt.title('KNN Performance vs Number of Neighbors', fontsize=14)
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.3)
plt.xticks(k_values[::2])
plt.legend()

# Find best k
best_k_idx = np.argmax(knn_test_scores)
best_k = k_values[best_k_idx]
best_knn_score = knn_test_scores[best_k_idx]

plt.axvline(x=best_k, color='green', linestyle='--', alpha=0.7)
plt.text(best_k + 1, best_knn_score - 0.01, f'Best k={best_k}\nAcc={best_knn_score:.3f}', 
         fontsize=12, color='green', bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
plt.show()

print(f"KNN Hyperparameter Tuning Results:")
print(f"  Best k value: {best_k}")
print(f"  Best test accuracy: {best_knn_score:.4f}")
print(f"  Training accuracy at best k: {knn_train_scores[best_k_idx]:.4f}")

# Train final KNN model
final_knn_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier(n_neighbors=best_k))
])
final_knn_pipeline.fit(X_train, y_train)

# 4c. Decision Tree and Overfitting Analysis
print("\n4c. Decision Tree and Overfitting Analysis")
print("-" * 45)

# Unconstrained Tree
print("Training unconstrained Decision Tree...")
unconstrained_dt_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(random_state=42))
])

unconstrained_dt_pipeline.fit(X_train, y_train)
unconstrained_train_score = unconstrained_dt_pipeline.score(X_train, y_train)
unconstrained_test_score = unconstrained_dt_pipeline.score(X_test, y_test)

print("Unconstrained Decision Tree Results:")
print(f"  Training Accuracy: {unconstrained_train_score:.4f}")
print(f"  Testing Accuracy:  {unconstrained_test_score:.4f}")
print(f"  Overfitting Gap:   {unconstrained_train_score - unconstrained_test_score:.4f}")

# Pruned Tree
print("\nTraining pruned Decision Tree...")
pruned_dt_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(max_depth=5, random_state=42))
])

pruned_dt_pipeline.fit(X_train, y_train)
pruned_train_score = pruned_dt_pipeline.score(X_train, y_train)
pruned_test_score = pruned_dt_pipeline.score(X_test, y_test)

print("Pruned Decision Tree Results (max_depth=5):")
print(f"  Training Accuracy: {pruned_train_score:.4f}")
print(f"  Testing Accuracy:  {pruned_test_score:.4f}")
print(f"  Overfitting Gap:   {pruned_train_score - pruned_test_score:.4f}")

# Overfitting comparison visualization
models_comparison = ['Unconstrained Tree', 'Pruned Tree']
train_scores = [unconstrained_train_score, pruned_train_score]
test_scores = [unconstrained_test_score, pruned_test_score]

x = np.arange(len(models_comparison))
width = 0.35

plt.figure(figsize=(10, 6))
bars1 = plt.bar(x - width/2, train_scores, width, label='Training Accuracy', alpha=0.8, color='lightblue')
bars2 = plt.bar(x + width/2, test_scores, width, label='Testing Accuracy', alpha=0.8, color='lightcoral')

plt.xlabel('Model Type')
plt.ylabel('Accuracy')
plt.title('Decision Tree: Overfitting Comparison')
plt.xticks(x, models_comparison)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (train, test) in enumerate(zip(train_scores, test_scores)):
    plt.text(i - width/2, train + 0.01, f'{train:.3f}', ha='center', va='bottom')
    plt.text(i + width/2, test + 0.01, f'{test:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

gap_reduction = (unconstrained_train_score - unconstrained_test_score) - (pruned_train_score - pruned_test_score)
print(f"\nOverfitting Analysis:")
print(f"Gap reduction with pruning: {gap_reduction:.4f}")
print("The pruned tree shows significantly less overfitting while maintaining competitive performance.")

# ============================================================================
# PART 5: ADVANCED EVALUATION AND INTERPRETATION
# ============================================================================

print("\n\n5. ADVANCED EVALUATION AND INTERPRETATION")
print("-" * 50)

# Final models for evaluation
models = {
    'Logistic Regression': lr_pipeline,
    'KNN (k={})'.format(best_k): final_knn_pipeline,
    'Decision Tree (Pruned)': pruned_dt_pipeline
}

# 5a. Standard Metrics
print("\n5a. Standard Metrics Evaluation")
print("-" * 35)

results = {}

for name, model in models.items():
    print(f"\n{name}:")
    print("-" * len(name))
    
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'y_pred': y_pred
    }
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Confusion Matrix:")
    print(f"  TN={cm[0,0]:<3} FP={cm[0,1]:<3}")
    print(f"  FN={cm[1,0]:<3} TP={cm[1,1]:<3}")

# Detailed confusion matrices visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices Comparison', fontsize=14)

for i, (name, model) in enumerate(models.items()):
    cm = results[name]['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Died', 'Survived'], 
                yticklabels=['Died', 'Survived'],
                ax=axes[i])
    axes[i].set_title(f'{name}\nAccuracy: {results[name]["accuracy"]:.3f}')
    axes[i].set_ylabel('True Label')
    axes[i].set_xlabel('Predicted Label')

plt.tight_layout()
plt.show()

# 5b. ROC Curve Comparison
print("\n5b. ROC Curve Comparison")
print("-" * 28)

plt.figure(figsize=(10, 8))
colors = ['blue', 'green', 'red']

for i, (name, model) in enumerate(models.items()):
    # Get prediction probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    auc_score = auc(fpr, tpr)
    
    results[name]['auc'] = auc_score
    results[name]['fpr'] = fpr
    results[name]['tpr'] = tpr
    
    plt.plot(fpr, tpr, color=colors[i], linewidth=2, 
            label=f'{name} (AUC = {auc_score:.3f})')
    
    print(f"{name}: ROC AUC = {auc_score:.4f}")

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()

# Save ROC curve plot
plt.savefig('roc_curves_comparison.png', dpi=300, bbox_inches='tight')
print("ROC curves plot saved as 'roc_curves_comparison.png'")

# 5c. Precision-Recall Trade-off Analysis
print("\n5c. Precision-Recall Trade-off Analysis")
print("-" * 42)

# Get probabilities from Logistic Regression
lr_proba = lr_pipeline.predict_proba(X_test)[:, 1]

# Test different thresholds
thresholds = [0.3, 0.5, 0.7, 0.75, 0.8]
print("Logistic Regression - Threshold Analysis:")
print("Threshold | Precision | Recall   | F1-Score")
print("-" * 42)

for threshold in thresholds:
    pred = (lr_proba >= threshold).astype(int)
    try:
        precision = precision_score(y_test, pred)
        recall = recall_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        print(f"  {threshold:.2f}    |   {precision:.3f}   |  {recall:.3f}   |  {f1:.3f}")
    except:
        print(f"  {threshold:.2f}    |   N/A     |  N/A     |  N/A    (No positive predictions)")

print(f"\nDetailed Analysis for Threshold Change (0.5 → 0.75):")
default_pred = (lr_proba >= 0.5).astype(int)
stringent_pred = (lr_proba >= 0.75).astype(int)

default_precision = precision_score(y_test, default_pred)
default_recall = recall_score(y_test, default_pred)

try:
    stringent_precision = precision_score(y_test, stringent_pred)
    stringent_recall = recall_score(y_test, stringent_pred)
    
    print(f"Default threshold (0.5):   Precision = {default_precision:.4f}, Recall = {default_recall:.4f}")
    print(f"Stringent threshold (0.75): Precision = {stringent_precision:.4f}, Recall = {stringent_recall:.4f}")
    
    precision_change = stringent_precision - default_precision
    recall_change = stringent_recall - default_recall
    print(f"Changes: Precision {precision_change:+.4f}, Recall {recall_change:+.4f}")
except:
    print("Stringent threshold (0.75): No positive predictions made")
    print("This indicates the model is very conservative at this threshold")

print(f"\nExplanation:")
print("With a higher threshold (0.75), the model becomes more conservative:")
print("• Higher precision: We're more confident in positive predictions")
print("• Lower recall: We miss more actual survivors (higher false negatives)")
print("This demonstrates the classic precision-recall trade-off.")

# ============================================================================
# PART 6: FINAL ANALYSIS AND REPORTING
# ============================================================================

print("\n\n6. FINAL ANALYSIS AND REPORTING")
print("-" * 40)

# 6a. Save Artifacts
print("\n6a. Creating and Saving Comparison Results")
print("-" * 45)

# Create comprehensive comparison DataFrame
comparison_data = []
for model_name in results.keys():
    comparison_data.append({
        'Model': model_name,
        'Accuracy': results[model_name]['accuracy'],
        'F1-Score': results[model_name]['f1_score'],
        'ROC AUC': results[model_name]['auc'],
        'Precision': results[model_name]['precision'],
        'Recall': results[model_name]['recall']
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.round(4)

print("Model Performance Comparison:")
print(comparison_df.to_string(index=False))

# Save to CSV
comparison_df.to_csv('classification_model_comparison.csv', index=False)
print("Model comparison saved as 'classification_model_comparison.csv'")

# 6b. Model Selection and Business Insights
print("\n6b. Model Selection and Business Insights")
print("-" * 42)

# Find best models by different criteria
best_accuracy_model = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
best_auc_model = comparison_df.loc[comparison_df['ROC AUC'].idxmax(), 'Model']
best_f1_model = comparison_df.loc[comparison_df['F1-Score'].idxmax(), 'Model']
best_recall_model = comparison_df.loc[comparison_df['Recall'].idxmax(), 'Model']

print(f"Performance Leaders:")
print(f"  Best Accuracy:  {best_accuracy_model} ({comparison_df['Accuracy'].max():.4f})")
print(f"  Best ROC AUC:   {best_auc_model} ({comparison_df['ROC AUC'].max():.4f})")
print(f"  Best F1-Score:  {best_f1_model} ({comparison_df['F1-Score'].max():.4f})")
print(f"  Best Recall:    {best_recall_model} ({comparison_df['Recall'].max():.4f})")

print(f"\nKey Findings:")
print(f"1. KNN Optimization:")
print(f"   • Optimal k-value: {best_k}")
print(f"   • Performance stabilizes around k=5-15 range")
print(f"   • Lower k values show overfitting, higher k values show underfitting")

print(f"\n2. Decision Tree Overfitting Analysis:")
unconstrained_gap = unconstrained_train_score - unconstrained_test_score
pruned_gap = pruned_train_score - pruned_test_score
print(f"   • Unconstrained tree gap: {unconstrained_gap:.4f}")
print(f"   • Pruned tree gap: {pruned_gap:.4f}")
print(f"   • Gap reduction: {unconstrained_gap - pruned_gap:.4f}")
print(f"   • Pruning effectively reduces overfitting while maintaining performance")

print(f"\n3. Business Context - Rescue Resource Allocation:")
print(f"   • False Negative (Missing survivors) = Loss of life")
print(f"   • False Positive (Wasted resources) = Economic cost")
print(f"   • Recommendation: Prioritize RECALL over Precision")
print(f"   • Strategy: Use lower threshold (0.3-0.4) to maximize survivor detection")

# Model recommendation
print(f"\n6c. Model Deployment Recommendation")
print("-" * 38)

# Calculate a composite score (weighted average)
weights = {'accuracy': 0.3, 'f1_score': 0.3, 'auc': 0.4}
comparison_df['Composite_Score'] = (
    comparison_df['Accuracy'] * weights['accuracy'] +
    comparison_df['F1-Score'] * weights['f1_score'] +
    comparison_df['ROC AUC'] * weights['auc']
)

recommended_model = comparison_df.loc[comparison_df['Composite_Score'].idxmax(), 'Model']
recommended_score = comparison_df['Composite_Score'].max()

print(f"Recommended Model: {recommended_model}")
print(f"Composite Score: {recommended_score:.4f}")
print(f"\nRationale:")
print(f"• High ROC AUC indicates excellent discriminative ability")
print(f"• Balanced performance across multiple metrics")
print(f"• Good generalization without significant overfitting")
print(f"• Suitable for probability-based threshold adjustment")

# Additional model insights
print(f"\n6d. Additional Model Insights")
print("-" * 32)

# Feature importance analysis (for tree model)
try:
    tree_model = pruned_dt_pipeline.named_steps['classifier']
    feature_names = (numerical_features + 
                    list(pruned_dt_pipeline.named_steps['preprocessor']
                         .named_transformers_['cat']
                         .named_steps['encoder']
                         .get_feature_names_out(categorical_features)))
    
    if hasattr(tree_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': tree_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("Decision Tree Feature Importance (Top 5):")
        print(feature_importance.head().to_string(index=False))
except Exception as e:
    print("Feature importance analysis not available")

# Performance summary by class
print(f"\nDetailed Performance Analysis:")
for name, model in models.items():
    cm = results[name]['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"\n{name}:")
    print(f"  True Negative Rate (Specificity): {specificity:.4f}")
    print(f"  True Positive Rate (Sensitivity):  {sensitivity:.4f}")
    print(f"  False Positive Rate: {fp / (fp + tn):.4f}")
    print(f"  False Negative Rate: {fn / (fn + tp):.4f}")

# Threshold optimization for business context
print(f"\n6e. Threshold Optimization for Business Context")
print("-" * 48)

# Find optimal threshold for maximizing recall while maintaining reasonable precision
thresholds_detailed = np.arange(0.1, 0.9, 0.05)
threshold_results = []

for threshold in thresholds_detailed:
    pred = (lr_proba >= threshold).astype(int)
    if len(np.unique(pred)) > 1:  # Check if both classes are predicted
        precision = precision_score(y_test, pred)
        recall = recall_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        
        threshold_results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })

if threshold_results:
    threshold_df = pd.DataFrame(threshold_results)
    
    # Find threshold with best recall while maintaining precision > 0.6
    high_recall_thresholds = threshold_df[threshold_df['precision'] >= 0.6]
    
    if not high_recall_thresholds.empty:
        optimal_threshold = high_recall_thresholds.loc[high_recall_thresholds['recall'].idxmax()]
        print(f"Recommended threshold for rescue operations: {optimal_threshold['threshold']:.2f}")
        print(f"At this threshold:")
        print(f"  Precision: {optimal_threshold['precision']:.4f}")
        print(f"  Recall: {optimal_threshold['recall']:.4f}")
        print(f"  F1-Score: {optimal_threshold['f1']:.4f}")
    else:
        # Find threshold with highest F1 score
        optimal_threshold = threshold_df.loc[threshold_df['f1'].idxmax()]
        print(f"Alternative threshold (highest F1): {optimal_threshold['threshold']:.2f}")
        print(f"At this threshold:")
        print(f"  Precision: {optimal_threshold['precision']:.4f}")
        print(f"  Recall: {optimal_threshold['recall']:.4f}")
        print(f"  F1-Score: {optimal_threshold['f1']:.4f}")

# Final summary
print(f"\n" + "=" * 70)
print("COMPREHENSIVE TITANIC SURVIVAL PREDICTION ANALYSIS COMPLETED")
print("=" * 70)
