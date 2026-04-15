# ==================================================================================
# 🎨 CUSTOMER CHURN PREDICTION - ADVANCED VERSION WITH VISUALIZATIONS
# ==================================================================================
# Advanced Models + XGBoost + LightGBM + Beautiful Visualizations
# Matplotlib + Seaborn for professional charts
# ==================================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Data processing
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score, confusion_matrix, 
                            precision_score, recall_score, f1_score, 
                            roc_curve, auc, precision_recall_curve)

# Models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Advanced models
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not installed. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️  LightGBM not installed. Install with: pip install lightgbm")

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Class balancing
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

# ==================================================================================
# SET VISUALIZATION STYLE
# ==================================================================================

# Set beautiful seaborn style
sns.set_style("whitegrid")
sns.set_palette("husl")

# Custom matplotlib settings
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['lines.linewidth'] = 2

print("\n" + "="*90)
print("🎨 ADVANCED CUSTOMER CHURN PREDICTION WITH VISUALIZATIONS")
print("="*90)

# ==================================================================================
# DATA LOADING AND PREPROCESSING
# ==================================================================================

print("\n📥 Loading and preprocessing data...")

try:
    df = pd.read_csv("Customer Churn prediction.csv")
except FileNotFoundError:
    print("❌ Error: File not found!")
    exit()

# Clean
df.dropna(inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# Prepare
X = df.drop('Churn', axis=1)
y = df['Churn']

categorical_columns = X.select_dtypes(include=['object']).columns
for col in categorical_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Data loaded and preprocessed")
print(f"   Total samples: {len(X)}")
print(f"   Training: {len(X_train)}, Testing: {len(X_test)}")
print(f"   Churn rate: {y.mean():.2%}")

# ==================================================================================
# VISUALIZATION 1: DATA DISTRIBUTION
# ==================================================================================

print("\n📊 Creating Visualization 1: Data Distribution...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Data Distribution Analysis', fontsize=16, fontweight='bold', y=1.00)

# Churn distribution
ax = axes[0, 0]
churn_counts = y.value_counts()
colors = ['#2ecc71', '#e74c3c']
ax.bar(['No Churn', 'Churn'], churn_counts.values, color=colors, alpha=0.7, edgecolor='black')
ax.set_title('Churn Distribution')
ax.set_ylabel('Count')
for i, v in enumerate(churn_counts.values):
    ax.text(i, v + 50, str(v), ha='center', fontweight='bold')

# Churn percentage
ax = axes[0, 1]
sizes = churn_counts.values
labels = [f'No Churn\n{churn_counts.values[0]} ({churn_counts.values[0]/len(y)*100:.1f}%)',
          f'Churn\n{churn_counts.values[1]} ({churn_counts.values[1]/len(y)*100:.1f}%)']
ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90,
       explode=(0, 0.1), shadow=True)
ax.set_title('Churn Percentage')

# Feature count by type
ax = axes[1, 0]
feature_types = X.dtypes.value_counts()
ax.bar(feature_types.index.astype(str), feature_types.values, color='skyblue', edgecolor='black')
ax.set_title('Feature Types Distribution')
ax.set_ylabel('Count')
ax.set_xlabel('Data Type')

# Class balance train vs test
ax = axes[1, 1]
train_churn = y_train.mean()
test_churn = y_test.mean()
x_pos = np.arange(2)
ax.bar(x_pos - 0.2, [1 - train_churn, 1 - test_churn], 0.4, label='No Churn', color='#2ecc71')
ax.bar(x_pos + 0.2, [train_churn, test_churn], 0.4, label='Churn', color='#e74c3c')
ax.set_ylabel('Proportion')
ax.set_title('Train vs Test Churn Rate')
ax.set_xticks(x_pos)
ax.set_xticklabels(['Training', 'Testing'])
ax.legend()
ax.set_ylim(0, 1)

plt.tight_layout()
plt.savefig('01_data_distribution.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 01_data_distribution.png")
plt.close()

# ==================================================================================
# CLASS BALANCING WITH SMOTE
# ==================================================================================

print("\n⚖️  Applying SMOTE for class balancing...")

if SMOTE_AVAILABLE:
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    print(f"   ✅ Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"   ✅ After SMOTE: {pd.Series(y_train_balanced).value_counts().to_dict()}")
    X_train = X_train_balanced
    y_train = y_train_balanced
else:
    print("   ⚠️  SMOTE not available. Skipping balancing...")

# ==================================================================================
# TRAIN ALL MODELS
# ==================================================================================

print("\n🤖 Training models...")

def create_models():
    models = {}
    
    print("   1. Random Forest...", end=" ")
    models['RandomForest'] = RandomForestClassifier(
        n_estimators=150, max_depth=15, random_state=42, n_jobs=-1
    )
    print("✅")
    
    print("   2. Gradient Boosting...", end=" ")
    models['GradientBoosting'] = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42
    )
    print("✅")
    
    print("   3. Logistic Regression...", end=" ")
    models['LogisticRegression'] = LogisticRegression(
        max_iter=2000, random_state=42, class_weight='balanced'
    )
    print("✅")
    
    if XGBOOST_AVAILABLE:
        print("   4. XGBoost...", end=" ")
        models['XGBoost'] = XGBClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=6,
            scale_pos_weight=(len(y_train) - y_train.sum()) / y_train.sum(),
            random_state=42, verbosity=0, n_jobs=-1
        )
        print("✅")
    
    if LIGHTGBM_AVAILABLE:
        print("   5. LightGBM...", end=" ")
        models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=6, num_leaves=31,
            is_unbalanced=True, random_state=42, verbose=-1, n_jobs=-1
        )
        print("✅")
    
    print("   6. Support Vector Machine...", end=" ")
    models['SVM'] = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, 
                        random_state=42, class_weight='balanced')
    print("✅")
    
    print("   7. K-Nearest Neighbors...", end=" ")
    models['KNN'] = KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1)
    print("✅")
    
    return models

models = create_models()

# Train all models
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'roc_curve': roc_curve(y_test, y_pred_proba),
            'pr_curve': precision_recall_curve(y_test, y_pred_proba)
        }
    except Exception as e:
        print(f"❌ Error training {name}: {str(e)}")

print(f"\n✅ Trained {len(results)} models!")

# ==================================================================================
# VISUALIZATION 2: MODEL PERFORMANCE COMPARISON
# ==================================================================================

print("\n📊 Creating Visualization 2: Model Comparison...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

model_names = list(results.keys())
metrics = ['accuracy', 'roc_auc', 'precision', 'recall', 'f1', 'cv_mean']
metric_labels = ['Accuracy', 'ROC-AUC', 'Precision', 'Recall', 'F1-Score', 'CV Score (5-fold)']

for idx, (ax, metric, label) in enumerate(zip(axes.flat, metrics, metric_labels)):
    values = [results[m][metric] for m in model_names]
    colors = ['#2ecc71' if v == max(values) else '#3498db' for v in values]
    
    bars = ax.barh(model_names, values, color=colors, edgecolor='black', alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_title(label, fontweight='bold')
    ax.set_xlabel('Score')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(val + 0.02, i, f'{val:.3f}', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('02_model_comparison.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 02_model_comparison.png")
plt.close()

# ==================================================================================
# VISUALIZATION 3: ROC CURVES FOR ALL MODELS
# ==================================================================================

print("\n📊 Creating Visualization 3: ROC Curves...")

fig, ax = plt.subplots(figsize=(12, 8))

# Plot ROC curve for each model
colors = plt.cm.Set3(np.linspace(0, 1, len(results)))

for (name, result), color in zip(results.items(), colors):
    fpr, tpr, _ = result['roc_curve']
    roc_auc = result['roc_auc']
    ax.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.4f})', 
            linewidth=2.5, color=color)

# Plot diagonal (random classifier)
ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier (AUC = 0.5)', alpha=0.5)

ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.01)

plt.tight_layout()
plt.savefig('03_roc_curves.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 03_roc_curves.png")
plt.close()

# ==================================================================================
# VISUALIZATION 4: PRECISION-RECALL CURVES
# ==================================================================================

print("\n📊 Creating Visualization 4: Precision-Recall Curves...")

fig, ax = plt.subplots(figsize=(12, 8))

colors = plt.cm.Set3(np.linspace(0, 1, len(results)))

for (name, result), color in zip(results.items(), colors):
    precision, recall, _ = result['pr_curve']
    pr_auc = auc(recall, precision)
    ax.plot(recall, precision, label=f'{name} (AUC = {pr_auc:.4f})', 
            linewidth=2.5, color=color)

ax.set_xlabel('Recall (True Positive Rate)', fontsize=12, fontweight='bold')
ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
ax.set_title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.01)

plt.tight_layout()
plt.savefig('04_precision_recall_curves.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 04_precision_recall_curves.png")
plt.close()

# ==================================================================================
# VISUALIZATION 5: CONFUSION MATRICES
# ==================================================================================

print("\n📊 Creating Visualization 5: Confusion Matrices...")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold')

for idx, (ax, (name, result)) in enumerate(zip(axes.flat, results.items())):
    cm = result['confusion_matrix']
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    ax.set_title(f'{name}\n(Acc: {result["accuracy"]:.3f}, AUC: {result["roc_auc"]:.3f})',
                fontweight='bold', fontsize=11)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('05_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 05_confusion_matrices.png")
plt.close()

# ==================================================================================
# VISUALIZATION 6: FEATURE IMPORTANCE
# ==================================================================================

print("\n📊 Creating Visualization 6: Feature Importance...")

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Feature Importance from Tree-Based Models', fontsize=16, fontweight='bold')

tree_models = ['RandomForest', 'GradientBoosting', 'XGBoost', 'LightGBM']
axes_list = axes.flatten()

for idx, model_name in enumerate(tree_models):
    if model_name not in results:
        axes_list[idx].text(0.5, 0.5, f'{model_name} not available', 
                          ha='center', va='center', transform=axes_list[idx].transAxes)
        continue
    
    model = results[model_name]['model']
    
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importance
        }).sort_values('Importance', ascending=True).tail(10)
        
        axes_list[idx].barh(importance_df['Feature'], importance_df['Importance'],
                           color='teal', edgecolor='black', alpha=0.7)
        axes_list[idx].set_title(f'{model_name}', fontweight='bold', fontsize=12)
        axes_list[idx].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('06_feature_importance.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 06_feature_importance.png")
plt.close()

# ==================================================================================
# VISUALIZATION 7: METRICS HEATMAP
# ==================================================================================

print("\n📊 Creating Visualization 7: Metrics Heatmap...")

# Create metrics dataframe
metrics_data = []
for name in results.keys():
    metrics_data.append({
        'Model': name,
        'Accuracy': results[name]['accuracy'],
        'ROC-AUC': results[name]['roc_auc'],
        'Precision': results[name]['precision'],
        'Recall': results[name]['recall'],
        'F1-Score': results[name]['f1'],
        'CV Score': results[name]['cv_mean']
    })

metrics_df = pd.DataFrame(metrics_data).set_index('Model')

fig, ax = plt.subplots(figsize=(12, 8))

sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax,
            cbar_kws={'label': 'Score'}, linewidths=0.5, linecolor='gray')

ax.set_title('Model Performance Metrics Heatmap', fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Models', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('07_metrics_heatmap.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 07_metrics_heatmap.png")
plt.close()

# ==================================================================================
# VISUALIZATION 8: MODEL RANKING
# ==================================================================================

print("\n📊 Creating Visualization 8: Model Ranking...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Ranking by ROC-AUC
ranking_df = pd.DataFrame([
    {'Model': name, 'ROC-AUC': results[name]['roc_auc']}
    for name in results.keys()
]).sort_values('ROC-AUC', ascending=True)

colors = ['#2ecc71' if i == len(ranking_df) - 1 else '#e74c3c' if i == 0 else '#3498db' 
          for i in range(len(ranking_df))]

axes[0].barh(ranking_df['Model'], ranking_df['ROC-AUC'], color=colors, edgecolor='black', alpha=0.8)
axes[0].set_xlim(0, 1)
axes[0].set_title('Models Ranked by ROC-AUC', fontweight='bold', fontsize=12)
axes[0].set_xlabel('ROC-AUC Score')

for i, (idx, row) in enumerate(ranking_df.iterrows()):
    axes[0].text(row['ROC-AUC'] + 0.02, i, f'{row["ROC-AUC"]:.4f}', 
                va='center', fontweight='bold')

# Ranking by F1-Score
ranking_f1 = pd.DataFrame([
    {'Model': name, 'F1-Score': results[name]['f1']}
    for name in results.keys()
]).sort_values('F1-Score', ascending=True)

colors = ['#2ecc71' if i == len(ranking_f1) - 1 else '#e74c3c' if i == 0 else '#3498db' 
          for i in range(len(ranking_f1))]

axes[1].barh(ranking_f1['Model'], ranking_f1['F1-Score'], color=colors, edgecolor='black', alpha=0.8)
axes[1].set_xlim(0, 1)
axes[1].set_title('Models Ranked by F1-Score', fontweight='bold', fontsize=12)
axes[1].set_xlabel('F1-Score')

for i, (idx, row) in enumerate(ranking_f1.iterrows()):
    axes[1].text(row['F1-Score'] + 0.02, i, f'{row["F1-Score"]:.4f}', 
                va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('08_model_ranking.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 08_model_ranking.png")
plt.close()

# ==================================================================================
# VISUALIZATION 9: CROSS-VALIDATION SCORES
# ==================================================================================

print("\n📊 Creating Visualization 9: Cross-Validation Analysis...")

cv_data = []
for name in results.keys():
    cv_data.append({
        'Model': name,
        'Mean CV Score': results[name]['cv_mean'],
        'Std Dev': results[name]['cv_std']
    })

cv_df = pd.DataFrame(cv_data).sort_values('Mean CV Score', ascending=False)

fig, ax = plt.subplots(figsize=(12, 6))

x_pos = np.arange(len(cv_df))
ax.bar(x_pos, cv_df['Mean CV Score'], yerr=cv_df['Std Dev'],
       color='skyblue', edgecolor='black', alpha=0.8, capsize=5)

ax.set_xticks(x_pos)
ax.set_xticklabels(cv_df['Model'], rotation=45, ha='right')
ax.set_ylabel('CV Score (ROC-AUC)', fontsize=11, fontweight='bold')
ax.set_title('Cross-Validation Scores (5-Fold) with Standard Deviation', 
            fontsize=13, fontweight='bold')
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, (idx, row) in enumerate(cv_df.iterrows()):
    ax.text(i, row['Mean CV Score'] + row['Std Dev'] + 0.02, 
           f'{row["Mean CV Score"]:.3f}', ha='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('09_cross_validation.png', dpi=300, bbox_inches='tight')
print("   ✅ Saved: 09_cross_validation.png")
plt.close()

# ==================================================================================
# FINAL SUMMARY
# ==================================================================================

print("\n" + "="*90)
print("📊 SUMMARY & RESULTS")
print("="*90)

# Create summary table
summary_df = pd.DataFrame([
    {
        'Model': name,
        'Accuracy': f"{results[name]['accuracy']:.4f}",
        'ROC-AUC': f"{results[name]['roc_auc']:.4f}",
        'Precision': f"{results[name]['precision']:.4f}",
        'Recall': f"{results[name]['recall']:.4f}",
        'F1-Score': f"{results[name]['f1']:.4f}",
        'CV Score': f"{results[name]['cv_mean']:.4f} ± {results[name]['cv_std']:.4f}"
    }
    for name in results.keys()
]).sort_values('ROC-AUC', ascending=False)

print("\n", summary_df.to_string(index=False))

# Best models
best_by_auc = summary_df.iloc[0]['Model']
print(f"\n🏆 Best Model by ROC-AUC: {best_by_auc}")

# Save summary to CSV
summary_df.to_csv('model_results_summary.csv', index=False)
print("\n✅ Saved model results to: model_results_summary.csv")

# ==================================================================================
# GENERATED FILES
# ==================================================================================

print("\n" + "="*90)
print("📁 GENERATED VISUALIZATIONS")
print("="*90)

visualizations = [
    "01_data_distribution.png - Data distribution and class balance",
    "02_model_comparison.png - Performance metrics comparison",
    "03_roc_curves.png - ROC curves for all models",
    "04_precision_recall_curves.png - PR curves for all models",
    "05_confusion_matrices.png - Confusion matrices grid",
    "06_feature_importance.png - Feature importance from tree models",
    "07_metrics_heatmap.png - Metrics heatmap",
    "08_model_ranking.png - Model rankings by metrics",
    "09_cross_validation.png - Cross-validation scores",
    "model_results_summary.csv - CSV summary of all results"
]

for viz in visualizations:
    print(f"  ✅ {viz}")

print("\n" + "="*90)
print("✅ ADVANCED ANALYSIS COMPLETE!")
print("="*90)
print("\n💡 Next Steps:")
print("   1. Review the 9 generated PNG files")
print("   2. Analyze which model performs best")
print("   3. Examine feature importance plots")
print("   4. Deploy best model to Streamlit")
print("="*90 + "\n")