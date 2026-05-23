import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix, precision_recall_fscore_support
import requests
import io

def main():
    # 1. Data Acquisition
    print("Step 1: Downloading dataset...")
    url = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
    response = requests.get(url)
    df = pd.read_csv(io.StringIO(response.text))
    print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.\n")

    # 2. Preprocessing
    print("Step 2: Preprocessing data...")
    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])

    # Separate features and target
    X = df.drop('credit_risk', axis=1)
    y = df['credit_risk']

    # Split the data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Preprocessing complete.\n")

    # 3. Model Training and Evaluation
    print("Step 3: Training models...")
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
        roc_auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'model': model,
            'y_prob': y_prob,
            'y_pred': y_pred
        }
        
        print(f"--- {name} ---")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC: {roc_auc:.4f}\n")

    # 4. Visualizations
    print("Step 4: Generating visualizations...")
    
    # Model Comparison Bar Chart
    metrics = ['precision', 'recall', 'f1_score', 'roc_auc']
    comparison_data = []
    for name, res in results.items():
        for metric in metrics:
            comparison_data.append({'Model': name, 'Metric': metric, 'Value': res[metric]})

    df_comp = pd.DataFrame(comparison_data)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_comp, x='Metric', y='Value', hue='Model')
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('full_model_comparison.png')
    print("- Saved: full_model_comparison.png")

    # ROC Curves
    plt.figure(figsize=(8, 8))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        plt.plot(fpr, tpr, label=f'{name} (AUC = {res["roc_auc"]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.savefig('full_roc_curves.png')
    print("- Saved: full_roc_curves.png")

    # Feature Importance (for Random Forest)
    best_model = results['Random Forest']['model']
    importances = best_model.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

    plt.figure(figsize=(10, 8))
    feat_imp.head(15).plot(kind='barh')
    plt.title('Top 15 Feature Importances (Random Forest)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('full_feature_importance.png')
    print("- Saved: full_feature_importance.png")

    print("\nAll steps completed successfully.")

if __name__ == "__main__":
    main()
