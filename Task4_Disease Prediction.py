"""
Medical Disease Prediction System - Interactive CLI
====================================================
Predicts disease possibility from patient data using ML classification.

Datasets: Breast Cancer, Heart Disease, Diabetes (UCI ML Repository)
Algorithms: SVM, Logistic Regression, Random Forest, Gradient Boosting

DISCLAIMER: Educational/demonstration purposes only. NOT for real medical diagnosis.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer

# ============================================================
# CONFIGURATION
# ============================================================
RANDOM_STATE = 42
N_ESTIMATORS = 200

# ============================================================
# DATA LOADING
# ============================================================

def load_breast_cancer_data():
    """Load Wisconsin Breast Cancer dataset."""
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    return df, list(cancer.feature_names)


def load_heart_disease_data():
    """Load Heart Disease dataset (realistic synthetic based on UCI Cleveland stats)."""
    np.random.seed(42)
    n = 303
    data = {
        'age': np.random.normal(54.4, 9.0, n).clip(29, 77).astype(int),
        'sex': np.random.choice([0, 1], n, p=[0.32, 0.68]),
        'cp': np.random.choice([1, 2, 3, 4], n, p=[0.47, 0.17, 0.30, 0.06]),
        'trestbps': np.random.normal(131.7, 17.5, n).clip(94, 200).astype(int),
        'chol': np.random.normal(246.0, 51.8, n).clip(126, 564).astype(int),
        'fbs': np.random.choice([0, 1], n, p=[0.85, 0.15]),
        'restecg': np.random.choice([0, 1, 2], n, p=[0.50, 0.02, 0.48]),
        'thalach': np.random.normal(149.6, 22.9, n).clip(71, 202).astype(int),
        'exang': np.random.choice([0, 1], n, p=[0.67, 0.33]),
        'oldpeak': np.random.exponential(1.55, n).clip(0, 6.2).round(1),
        'slope': np.random.choice([1, 2, 3], n, p=[0.46, 0.46, 0.08]),
        'ca': np.random.choice([0, 1, 2, 3], n, p=[0.58, 0.21, 0.12, 0.09]),
        'thal': np.random.choice([3, 6, 7], n, p=[0.55, 0.07, 0.38]),
    }
    df = pd.DataFrame(data)
    risk = (
        (df['age'] - 50) * 0.05 + df['sex'] * 0.8 + (df['cp'] == 4) * 1.5 +
        (df['trestbps'] - 130) * 0.02 + (df['chol'] - 240) * 0.005 +
        df['fbs'] * 0.3 + (df['thalach'] - 150) * (-0.03) + df['exang'] * 1.0 +
        df['oldpeak'] * 0.5 + df['ca'] * 0.8 + (df['thal'] == 7) * 1.2
    )
    df['target'] = (risk > np.percentile(risk, 54)).astype(int)
    return df, list(data.keys())


def load_diabetes_data():
    """Load Diabetes dataset (realistic synthetic based on UCI Pima Indians stats)."""
    np.random.seed(42)
    n = 768
    data = {
        'pregnancies': np.random.poisson(3.8, n).clip(0, 17),
        'glucose': np.random.normal(120.9, 31.9, n).clip(0, 199).astype(int),
        'bloodpressure': np.random.normal(69.1, 19.4, n).clip(0, 122).astype(int),
        'skinthickness': np.random.normal(20.5, 15.9, n).clip(0, 99).astype(int),
        'insulin': np.random.exponential(79.8, n).clip(0, 846).astype(int),
        'bmi': np.random.normal(31.9, 7.9, n).clip(0, 67.1).round(1),
        'diabetespedigree': np.random.exponential(0.47, n).clip(0.08, 2.42).round(3),
        'age': np.random.gamma(5, 6.3, n).clip(21, 81).astype(int),
    }
    df = pd.DataFrame(data)
    risk = (
        df['pregnancies'] * 0.15 + (df['glucose'] - 120) * 0.04 +
        (df['bmi'] - 32) * 0.08 + df['diabetespedigree'] * 0.8 +
        (df['age'] - 33) * 0.03 + (df['insulin'] - 80) * 0.002
    )
    df['target'] = (risk > np.percentile(risk, 65)).astype(int)
    return df, list(data.keys())


# ============================================================
# MODEL TRAINING
# ============================================================

def train_all_models(datasets):
    """Train all models on all datasets."""
    models = {}
    scalers = {}

    print("\n" + "="*60)
    print("TRAINING MODELS...")
    print("="*60)

    for disease_name, (df, features) in datasets.items():
        X = df[features].values
        y = df['target'].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        scalers[disease_name] = scaler

        models[disease_name] = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
            'Random Forest': RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
        }

        for name, model in models[disease_name].items():
            if name in ['SVM', 'Logistic Regression']:
                model.fit(X_scaled, y)
            else:
                model.fit(X, y)

        print(f"  [OK] {disease_name}: {len(features)} features, {len(y)} samples")

    print("\nAll models trained successfully!")
    return models, scalers


# ============================================================
# CLI INPUT HELPERS
# ============================================================

def get_float_input(prompt, default=None):
    """Get float input from user with optional default."""
    while True:
        try:
            val = input(prompt).strip()
            if val == "" and default is not None:
                return default
            return float(val)
        except ValueError:
            print("    Please enter a valid number.")


def get_int_input(prompt, default=None):
    """Get integer input from user with optional default."""
    while True:
        try:
            val = input(prompt).strip()
            if val == "" and default is not None:
                return default
            return int(float(val))
        except ValueError:
            print("    Please enter a valid integer.")


def get_choice_input(prompt, choices, default=None):
    """Get choice from predefined options."""
    while True:
        val = input(prompt).strip()
        if val == "" and default is not None:
            return default
        if val in choices:
            return int(val) if val.isdigit() else val
        print(f"    Please enter one of: {', '.join(choices)}")


# ============================================================
# PATIENT DATA COLLECTION
# ============================================================

def collect_heart_disease_data():
    """Collect Heart Disease patient data via CLI."""
    print("\n" + "-"*60)
    print("HEART DISEASE - Patient Data Entry")
    print("-"*60)
    print("Enter the following measurements:\n")

    patient = {}
    patient['age'] = get_int_input("  Age (years) [29-77]: ")
    patient['sex'] = get_choice_input("  Sex (0=Female, 1=Male): ", ['0', '1'])
    print("  Chest Pain Type:")
    print("    1 = Typical Angina (classic heart-related chest pain)")
    print("    2 = Atypical Angina (not heart-related)")
    print("    3 = Non-anginal Pain (musculoskeletal pain)")
    print("    4 = Asymptomatic (no chest pain)")
    patient['cp'] = get_choice_input("  CP Type [1-4]: ", ['1', '2', '3', '4'])
    patient['trestbps'] = get_int_input("  Resting Blood Pressure (mm Hg) [94-200]: ")
    patient['chol'] = get_int_input("  Serum Cholesterol (mg/dl) [126-564]: ")
    patient['fbs'] = get_choice_input("  Fasting Blood Sugar > 120 mg/dl (0=No, 1=Yes): ", ['0', '1'])
    print("  Resting ECG Results:")
    print("    0 = Normal")
    print("    1 = ST-T Wave Abnormality")
    print("    2 = Left Ventricular Hypertrophy")
    patient['restecg'] = get_choice_input("  RestECG [0-2]: ", ['0', '1', '2'])
    patient['thalach'] = get_int_input("  Max Heart Rate Achieved [71-202]: ")
    patient['exang'] = get_choice_input("  Exercise Induced Angina (0=No, 1=Yes): ", ['0', '1'])
    patient['oldpeak'] = get_float_input("  ST Depression by Exercise [0.0-6.2]: ")
    print("  Slope of Peak Exercise ST Segment:")
    print("    1 = Upsloping")
    print("    2 = Flat")
    print("    3 = Downsloping")
    patient['slope'] = get_choice_input("  Slope [1-3]: ", ['1', '2', '3'])
    patient['ca'] = get_choice_input("  Major Vessels Colored by Fluoroscopy [0-3]: ", ['0', '1', '2', '3'])
    print("  Thalassemia (blood disorder affecting oxygen transport):")
    print("    3 = Normal")
    print("    6 = Fixed Defect (no blood flow in some part of heart)")
    print("    7 = Reversible Defect (blood flow observed but not normal)")
    patient['thal'] = get_choice_input("  Thal [3, 6, 7]: ", ['3', '6', '7'])

    return patient


def collect_breast_cancer_data():
    """Collect Breast Cancer patient data via CLI."""
    print("\n" + "-"*60)
    print("BREAST CANCER - Patient Data Entry")
    print("-"*60)
    print("Enter cell nucleus measurements (from biopsy image analysis):\n")
    print("NOTE: These are computed from digitized images of fine needle")
    print("aspirates (FNA) of breast mass tissue.\n")

    patient = {}

    print("  --- MEAN VALUES (average across all nuclei in image) ---")
    patient['mean radius'] = get_float_input("  Mean Radius (distance from center to perimeter) [6-30]: ")
    patient['mean texture'] = get_float_input("  Mean Texture (gray-scale std deviation) [9-40]: ")
    patient['mean perimeter'] = get_float_input("  Mean Perimeter (tumor size) [43-190]: ")
    patient['mean area'] = get_float_input("  Mean Area [143-2500]: ")
    patient['mean smoothness'] = get_float_input("  Mean Smoothness (local radius variation) [0.05-0.16]: ")
    patient['mean compactness'] = get_float_input("  Mean Compactness (perimeter^2/area - 1.0) [0.02-0.35]: ")
    patient['mean concavity'] = get_float_input("  Mean Concavity (severity of concave contours) [0.02-0.43]: ")
    patient['mean concave points'] = get_float_input("  Mean Concave Points (# of concave portions) [0.01-0.20]: ")
    patient['mean symmetry'] = get_float_input("  Mean Symmetry [0.1-0.30]: ")
    patient['mean fractal dimension'] = get_float_input("  Mean Fractal Dimension (coastline approximation) [0.05-0.10]: ")

    print("\n  --- STANDARD ERROR VALUES ---")
    patient['radius error'] = get_float_input("  Radius SE [0.1-2.9]: ")
    patient['texture error'] = get_float_input("  Texture SE [0.4-4.9]: ")
    patient['perimeter error'] = get_float_input("  Perimeter SE [0.8-22]: ")
    patient['area error'] = get_float_input("  Area SE [6-543]: ")
    patient['smoothness error'] = get_float_input("  Smoothness SE [0.002-0.03]: ")
    patient['compactness error'] = get_float_input("  Compactness SE [0.002-0.14]: ")
    patient['concavity error'] = get_float_input("  Concavity SE [0.003-0.40]: ")
    patient['concave points error'] = get_float_input("  Concave Points SE [0.001-0.05]: ")
    patient['symmetry error'] = get_float_input("  Symmetry SE [0.008-0.08]: ")
    patient['fractal dimension error'] = get_float_input("  Fractal Dimension SE [0.001-0.03]: ")

    print("\n  --- WORST (LARGEST) VALUES ---")
    patient['worst radius'] = get_float_input("  Worst Radius [7-37]: ")
    patient['worst texture'] = get_float_input("  Worst Texture [12-50]: ")
    patient['worst perimeter'] = get_float_input("  Worst Perimeter [50-250]: ")
    patient['worst area'] = get_float_input("  Worst Area [185-4200]: ")
    patient['worst smoothness'] = get_float_input("  Worst Smoothness [0.07-0.22]: ")
    patient['worst compactness'] = get_float_input("  Worst Compactness [0.03-1.06]: ")
    patient['worst concavity'] = get_float_input("  Worst Concavity [0.03-1.25]: ")
    patient['worst concave points'] = get_float_input("  Worst Concave Points [0.01-0.29]: ")
    patient['worst symmetry'] = get_float_input("  Worst Symmetry [0.13-0.66]: ")
    patient['worst fractal dimension'] = get_float_input("  Worst Fractal Dimension [0.06-0.21]: ")

    return patient


def collect_diabetes_data():
    """Collect Diabetes patient data via CLI."""
    print("\n" + "-"*60)
    print("DIABETES - Patient Data Entry")
    print("-"*60)
    print("Enter the following measurements (from oral glucose tolerance test):\n")

    patient = {}
    patient['pregnancies'] = get_int_input("  Number of Pregnancies [0-17]: ")
    patient['glucose'] = get_int_input("  Plasma Glucose 2-Hour OGTT (mg/dl) [0-199]: ")
    patient['bloodpressure'] = get_int_input("  Diastolic Blood Pressure (mm Hg) [0-122]: ")
    patient['skinthickness'] = get_int_input("  Triceps Skin Fold Thickness (mm) [0-99]: ")
    patient['insulin'] = get_int_input("  2-Hour Serum Insulin (mu U/ml) [0-846]: ")
    patient['bmi'] = get_float_input("  Body Mass Index (kg/m^2) [0-67]: ")
    patient['diabetespedigree'] = get_float_input("  Diabetes Pedigree Function (family history score) [0.08-2.42]: ")
    patient['age'] = get_int_input("  Age (years) [21-81]: ")

    return patient


# ============================================================
# PREDICTION ENGINE
# ============================================================

def predict_single(disease_name, patient_data, models, scalers, datasets, algorithm='Logistic Regression'):
    """Predict for a single disease."""
    df, features = datasets[disease_name]

    values = np.array([[patient_data[f] for f in features]])
    model = models[disease_name][algorithm]

    if algorithm in ['SVM', 'Logistic Regression']:
        values = scalers[disease_name].transform(values)

    pred = model.predict(values)[0]
    prob = model.predict_proba(values)[0]

    risk = "LOW" if prob[1] < 0.3 else ("MODERATE" if prob[1] < 0.6 else ("HIGH" if prob[1] < 0.8 else "VERY HIGH"))

    return {
        'disease': disease_name,
        'algorithm': algorithm,
        'prediction': 'Disease Detected' if pred == 1 else 'No Disease',
        'probability_disease': prob[1],
        'probability_no_disease': prob[0],
        'confidence': prob[pred],
        'risk_level': risk
    }


def predict_all(patient_data_dict, models, scalers, datasets, algorithm='Logistic Regression'):
    """Predict all diseases for a patient."""
    results = []
    for disease, data in patient_data_dict.items():
        result = predict_single(disease, data, models, scalers, datasets, algorithm)
        results.append(result)
    return results


def display_results(results):
    """Display prediction results in a formatted table."""
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"{'Disease':<20} {'Prediction':<18} {'Probability':<12} {'Risk Level':<12} {'Confidence':<10}")
    print("-"*60)

    for r in results:
        print(f"{r['disease']:<20} {r['prediction']:<18} {r['probability_disease']:<12.2%} {r['risk_level']:<12} {r['confidence']:<10.2%}")

    print("="*60)

    # Summary
    detected = [r for r in results if r['prediction'] == 'Disease Detected']
    if detected:
        print(f"\n⚠️  ALERT: {len(detected)} disease(s) flagged for further screening:")
        for d in detected:
            print(f"   - {d['disease']}: {d['risk_level']} risk ({d['probability_disease']:.1%})")
    else:
        print("\n✅ No diseases detected. All clear.")

    print("\n" + "!"*60)
    print("DISCLAIMER: This is an educational ML demonstration.")
    print("NOT for real medical diagnosis. Consult a doctor.")
    print("!"*60)


# ============================================================
# MAIN INTERACTIVE LOOP
# ============================================================

def main():
    """Main interactive CLI program."""
    print("\n" + "="*70)
    print("  MEDICAL DISEASE PREDICTION SYSTEM")
    print("  Classification-based Disease Screening")
    print("="*70)
    print("\nDatasets: Breast Cancer | Heart Disease | Diabetes")
    print("Algorithms: SVM | Logistic Regression | Random Forest | Gradient Boosting")

    # Load data and train models
    datasets = {
        'Breast Cancer': load_breast_cancer_data(),
        'Heart Disease': load_heart_disease_data(),
        'Diabetes': load_diabetes_data()
    }
    models, scalers = train_all_models(datasets)

    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("1. Predict Heart Disease")
        print("2. Predict Breast Cancer")
        print("3. Predict Diabetes")
        print("4. Predict ALL Diseases (Full Screening)")
        print("5. Change Algorithm")
        print("6. Exit")
        print("-"*60)

        choice = input("Select option [1-6]: ").strip()

        if choice == '1':
            patient = collect_heart_disease_data()
            result = predict_single('Heart Disease', patient, models, scalers, datasets)
            display_results([result])

        elif choice == '2':
            patient = collect_breast_cancer_data()
            result = predict_single('Breast Cancer', patient, models, scalers, datasets)
            display_results([result])

        elif choice == '3':
            patient = collect_diabetes_data()
            result = predict_single('Diabetes', patient, models, scalers, datasets)
            display_results([result])

        elif choice == '4':
            print("\n" + "="*60)
            print("FULL MEDICAL SCREENING - All Diseases")
            print("="*60)
            print("You will be prompted for data for each disease.\n")

            all_patients = {
                'Heart Disease': collect_heart_disease_data(),
                'Breast Cancer': collect_breast_cancer_data(),
                'Diabetes': collect_diabetes_data()
            }

            results = predict_all(all_patients, models, scalers, datasets)
            display_results(results)

        elif choice == '5':
            print("\nSelect algorithm:")
            print("  1. Logistic Regression (default)")
            print("  2. SVM")
            print("  3. Random Forest")
            print("  4. Gradient Boosting")
            algo_choice = input("Select [1-4]: ").strip()

            algo_map = {'1': 'Logistic Regression', '2': 'SVM', '3': 'Random Forest', '4': 'Gradient Boosting'}
            if algo_choice in algo_map:
                global DEFAULT_ALGORITHM
                DEFAULT_ALGORITHM = algo_map[algo_choice]
                print(f"\nAlgorithm changed to: {DEFAULT_ALGORITHM}")
            else:
                print("Invalid choice. Keeping current algorithm.")

        elif choice == '6':
            print("\nExiting. Stay healthy!")
            break
        else:
            print("Invalid option. Please select 1-6.")


# Default algorithm
DEFAULT_ALGORITHM = 'Logistic Regression'


if __name__ == "__main__":
    main()