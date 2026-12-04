# SmartHealth Triage
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-green.svg)](https://github.com/slundberg/shap)
[![License](https://img.shields.io/badge/License-Academic_Research-purple.svg)]()

**Explainable Symptom-Based Health Issue Prediction and Risk Stratification System**

SmartHealth Triage is an academic MCA Data Science project that explores how machine learning, explainable AI, and rule-based safety checks can be combined in a symptom-assessment application.

The system predicts possible health conditions from user-reported symptoms, checks for predefined emergency warning signs, and provides explanations of model predictions using SHAP.

> **Important:** This is an educational prototype, not a clinically validated medical diagnostic system. Its predictions and urgency assessments must not replace professional medical advice.

---

## Project Overview

Traditional machine learning classifiers focus mainly on predicting a target class from input features. In symptom-assessment applications, however, predicting a possible condition is only one part of the problem. Emergency warning signs and the urgency of seeking medical attention also need consideration.

SmartHealth Triage explores this problem through three main components:

1. **Machine Learning Prediction:** Uses a trained classification model to identify and rank up to three possible health conditions based on reported symptoms.
2. **Rule-Based Safety Layer:** Checks configured emergency red flags and can override the normal urgency assessment when a recognised warning sign is detected.
3. **Explainable AI:** Uses SHAP to show which symptom features contributed to the model prediction.

The project uses an artificially generated symptom-and-disease dataset. Its results should not be interpreted as evidence of clinical accuracy or real-world medical effectiveness.

---

## Key Features

- Symptom selection using a vocabulary of 178 model features.
- Top-3 possible health-condition predictions.
- Rule-based emergency red-flag detection.
- Separate safety override mechanism.
- Four urgency categories: LOW, MODERATE, HIGH, and EMERGENCY.
- SHAP-based explanations of model predictions.
- Interactive Streamlit dashboard.
- Modular Python implementation.

---

## System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[Symptom Processing]
    B --> C[Machine Learning Model]
    C --> D[Top-3 Possible Conditions]
    A --> E[Rule-Based Safety Layer]
    E --> F{Emergency Red Flag Detected?}
    F -->|Yes| G[Emergency Override]
    F -->|No| H[Condition-Based Urgency]
    D --> I[SHAP Explanation]
    G --> J[Assessment Results]
    H --> J
    I --> J
    J --> K[Streamlit Dashboard]
```

### Main Components

| Component | Responsibility |
|---|---|
| Input Processing | Converts reported symptoms into model features. |
| ML Inference | Generates possible-condition predictions. |
| Safety Layer | Checks predefined emergency warning signs. |
| Urgency Assessment | Determines the displayed urgency category. |
| SHAP Explainability | Explains feature contributions to model predictions. |
| Streamlit Interface | Displays inputs, predictions, alerts, and explanations. |

---

## Empirical Model Benchmarking & Selection

Seven algorithms spanning linear models, tree ensembles, modern gradient-boosted decision trees, and deep neural networks were evaluated on the stratified split (**37,796 training records / 9,450 test records**, **178 binary symptom features**, **40 clinical classes**):

| Model | Paradigm | Top-1 Accuracy | Top-3 Accuracy | Macro F1-Score | Train Time | `TreeSHAP` Support | SHAP Latency | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **CatBoost** | Oblivious Tree Boosting | **94.07%** | **99.80%** | **94.13%** | 40.25s | Yes | **0.0272s** | **Selected** |
| **MLP Classifier** | Neural Network (DL Baseline) | 94.31% | 99.88% | 94.40% | 15.06s | No | N/A | Evaluated |
| **Logistic Regression** | Linear Baseline | 94.06% | 99.78% | 94.13% | 21.68s | No | N/A | Evaluated |
| **Gradient Boosting** | Histogram Boosting | 93.48% | 99.76% | 93.61% | 64.94s | Yes | 0.0822s | Evaluated |
| **LightGBM** | Leaf-Wise Boosting | 93.27% | 99.72% | 93.39% | 12.35s | Yes | 0.1250s | Evaluated |
| **XGBoost** | Extreme Gradient Boosting | 93.07% | 99.75% | 93.20% | 19.05s | Yes | 0.0256s | Evaluated |
| **Random Forest** | Bagging Tree Ensemble | 91.42% | 96.84% | 91.75% | 1.01s | Yes | 0.0653s | Evaluated |

**Why `CatBoostClassifier` Was Selected:** CatBoost achieved the highest accuracy among all `TreeSHAP`-compatible models (**94.07%** Top-1, **99.80%** Top-3, **94.13%** Macro F1), outperforming Random Forest (**+2.65%** Top-1) and XGBoost (**+1.00%** Top-1) while computing exact local symptom attributions in **27.2 ms (`0.0272s`)** via `shap.TreeExplainer`. `MLPClassifier` and `LogisticRegression` lack `TreeSHAP` support and were retained strictly as non-tree comparison baselines.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical operations |
| CatBoost | Selected oblivious-tree production classifier (`CatBoostClassifier`) |
| XGBoost | Extreme gradient boosting benchmark (`XGBClassifier`) |
| LightGBM | Leaf-wise gradient boosting benchmark (`LGBMClassifier`) |
| Scikit-learn | Baseline models (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `MLPClassifier`) and evaluation |
| SHAP | Explainable AI (`TreeExplainer` / `TreeSHAP`) |
| Streamlit | Multi-page interactive web application |
| Altair | Interactive data and SHAP visualisation |
| Joblib | Model loading and storage |
| PyArrow | Parquet dataset support |

---

## Repository Structure

```text
SmartHealthTriage/
│
├── app/
│   ├── app.py
│   ├── ui_utils.py
│   ├── main.py
│   └── pages/
│       ├── 1_Patient_Intake.py
│       ├── 2_Triage_Results.py
│       └── 3_Visualizations.py
│
├── src/
│   ├── __init__.py
│   ├── inference.py
│   ├── safety_layer.py
│   └── explainability.py
│
├── models/
│   ├── best_model.joblib
│   ├── catboost_model.joblib
│   ├── random_forest_model.joblib
│   ├── label_encoder.joblib
│   ├── benchmark_results.json
│   └── shap_test_patient.png
│
├── datasets/
│   ├── symptom_features.txt
│   ├── X_train.parquet
│   ├── X_test.parquet
│   ├── y_train.parquet
│   └── y_test.parquet
│
├── notebooks/
│   ├── 01_dataset_inspection.py
│   ├── 02_data_preprocessing.py
│   ├── 03_model_training.py
│   ├── 04_test_shap.py
│   └── 05_test_safety_layer.py
│
├── main.py
├── requirements.txt
├── run_app.bat
├── README.md
└── REPORT.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/niranjanhm21/SmartHealthTriage.git
cd SmartHealthTriage
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app/app.py
```

Open the local application address shown in the terminal, normally:

```text
http://localhost:8501
```

---

## Safety and Limitations

SmartHealth Triage uses predefined rules to identify selected emergency warning signs. A recognised warning sign can override the normal model-based urgency assessment.

However, the safety layer has important limitations:

- It only checks the warning signs implemented in its rules.
- It cannot guarantee detection of every emergency.
- Unrecognised or unsupported input may not be interpreted correctly.
- The model is trained using artificially generated data.
- Model scores are not medically calibrated probabilities.
- SHAP explanations describe model behaviour, not medical correctness.
- The system has not undergone clinical validation.

The application is intended for academic demonstration and research into explainable symptom assessment.

**Medical Disclaimer:** SmartHealth Triage does not provide confirmed diagnoses, prescribe medication, or replace a qualified healthcare professional. If you experience a possible medical emergency, seek immediate professional help through local emergency services. In India, call **112**.

---

## Future Enhancements

- Adaptive follow-up questions based on reported symptoms.
- Improved dataset quality and independent evaluation.
- More comprehensive red-flag testing.
- Evaluation of under-triage and over-triage.
- Model calibration and uncertainty assessment.
- Additional input features where suitable data is available.
- Improved SHAP visualisations.
- Cloud deployment for academic demonstration.

---

## Academic Purpose

This project was developed as an MCA Data Science academic project to explore the integration of:

- Supervised machine learning.
- Symptom-based condition prediction.
- Rule-based safety mechanisms.
- Explainable artificial intelligence.
- Interactive application development.

The project focuses on demonstrating the technical architecture and evaluation challenges of symptom-assessment systems, rather than claiming clinical effectiveness.

---

## Author

**Niranjan H M**

MCA Student | Data Science

GitHub: [niranjanhm21](https://github.com/niranjanhm21)
