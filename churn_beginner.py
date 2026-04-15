import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
 
    # ✅ STEP 1: LOAD DATA
try:
        df = pd.read_csv("Customer Churn prediction.csv")
except FileNotFoundError:
        print("❌ File not found!")
        exit()
 
print("✅ Data Loaded")
print(df.head())
 
    # ✅ STEP 2: CLEAN DATA
    print("\n📊 STEP 2: Cleaning Data")
    df.dropna(inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df.drop('customerID', axis=1, inplace=True)
 
    # ✅ STEP 3: PREPARE DATA
    print("\n🔧 STEP 3: Preparing Data")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
 
    categorical_columns = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
 
    # ✅ SCALE DATA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)
 
    # ✅ STEP 4: SPLIT DATA
    print("\n✂️ STEP 4: Splitting Data")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
 
    # ✅ STEP 5: TRAIN MODELS
    print("\n🤖 STEP 5: Training Models")
    models = {}
 
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf
 
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    models['GradientBoosting'] = gb
 
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    models['LogisticRegression'] = lr
 
    # ✅ STEP 6: EVALUATE MODELS
    print("\n📈 STEP 6: Evaluating Models")
    results = {}
 
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
 
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob[:, 1])
 
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
 
        results[name] = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall
        }
 
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
 
    # ✅ FIND BEST MODEL (OUTSIDE LOOP!)
    best_model_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    best_model = models[best_model_name]
 
    print(f"\n🏆 Best Model: {best_model_name}")
 
    # ✅ STEP 7: FEATURE IMPORTANCE
    print("\n⭐ STEP 7: Feature Importance")
    importance = best_model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)
 
    print(importance_df.head(10))
 
    # ✅ STEP 8: MAKE PREDICTIONS
    print("\n🔮 STEP 8: Making Predictions")
    sample = X_test.iloc[0:1]
    prediction = best_model.predict(sample)[0]
    probability = best_model.predict_proba(sample)[0]
 
    print(f"Prediction: {'Churn' if prediction == 1 else 'No Churn'}")
    print(f"Probability: {probability[1]:.2%}")
 
    print("\n" + "="*70)
    print("✅ PROJECT COMPLETE!")
    print("="*70)
