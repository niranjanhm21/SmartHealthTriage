import faulthandler
import gc
import json
import os
import re
import time
from datetime import datetime

faulthandler.enable()

import joblib
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

print("=" * 84, flush=True)
print("     PHASE 4: 7-MODEL TRAINING & COMPARATIVE CLINICAL BENCHMARK", flush=True)
print("=" * 84, flush=True)

# 1. Load Existing Processed Parquet Data (DO NOT alter train/test split)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

X_train = pd.read_parquet(os.path.join(DATASET_DIR, "X_train.parquet"))
X_test = pd.read_parquet(os.path.join(DATASET_DIR, "X_test.parquet"))
y_train_df = pd.read_parquet(os.path.join(DATASET_DIR, "y_train.parquet"))
y_test_df = pd.read_parquet(os.path.join(DATASET_DIR, "y_test.parquet"))

target_col = y_train_df.columns[0]
y_train_raw = y_train_df[target_col].values
y_test_raw = y_test_df[target_col].values

# 2. Encode Labels to Integers (0 to 39)
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train_raw)
y_test = label_encoder.transform(y_test_raw)
all_labels = np.arange(len(label_encoder.classes_))

# Save Label Encoder for Streamlit app
joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))

# 3. Define All 7 Candidate Models
model_specs = [
    {
        "name": "Logistic Regression",
        "category": "Linear Baseline",
        "treeshap_compatible": False,
        "use_numpy": False,
        "estimator": LogisticRegression(max_iter=1000, tol=1e-3, random_state=42),
    },
    {
        "name": "Random Forest",
        "category": "Bagging Tree Ensemble",
        "treeshap_compatible": True,
        "use_numpy": False,
        "estimator": RandomForestClassifier(
            n_estimators=100, max_depth=20, n_jobs=-1, random_state=42
        ),
    },
    {
        "name": "Gradient Boosting",
        "category": "Histogram Boosting",
        "treeshap_compatible": True,
        "use_numpy": False,
        "estimator": HistGradientBoostingClassifier(
            max_iter=100, max_depth=10, random_state=42
        ),
    },
    {
        "name": "XGBoost",
        "category": "Extreme Gradient Boosting",
        "treeshap_compatible": True,
        "use_numpy": False,
        "estimator": XGBClassifier(
            eval_metric="mlogloss", n_jobs=-1, random_state=42
        ),
    },
    {
        "name": "LightGBM",
        "category": "Leaf-Wise Boosting",
        "treeshap_compatible": True,
        "use_numpy": True,  # Avoids LightGBM JSON special-char error on raw symptom strings
        "estimator": LGBMClassifier(verbose=-1, n_jobs=-1, random_state=42),
    },
    {
        "name": "CatBoost",
        "category": "Oblivious Tree Boosting",
        "treeshap_compatible": True,
        "use_numpy": False,
        "estimator": CatBoostClassifier(
            iterations=300,
            learning_rate=0.1,
            thread_count=-1,
            verbose=100,
            random_state=42,
        ),
    },
    {
        "name": "MLP Classifier",
        "category": "Neural Network (DL Baseline)",
        "treeshap_compatible": False,
        "use_numpy": False,
        "estimator": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=30,
            early_stopping=True,
            random_state=42,
        ),
    },
]

results = []
X_train_np = X_train.to_numpy()
X_test_np = X_test.to_numpy()
sample_patient = X_test.iloc[[0]]

best_key = None
best_record = None
best_estimator = None
rf_estimator = None

# 4. Train, Evaluate, and Benchmark TreeSHAP Latency
for spec in model_specs:
    name = spec["name"]
    clf = spec["estimator"]
    treeshap_ok = spec["treeshap_compatible"]
    X_tr = X_train_np if spec["use_numpy"] else X_train
    X_te = X_test_np if spec["use_numpy"] else X_test

    print(f"\n[Training] {name} ({spec['category']})...", flush=True)
    start_time = time.time()
    clf.fit(X_tr, y_train)
    train_duration = time.time() - start_time
    print(f"Completed {name} in {train_duration:.2f}s", flush=True)

    # Predict probabilities & class predictions
    print(f"  [Evaluating] {name} on test set...", flush=True)
    probs = clf.predict_proba(X_te)
    preds = np.ravel(np.argmax(probs, axis=1))

    top1 = accuracy_score(y_test, preds)
    top3 = top_k_accuracy_score(y_test, probs, k=3, labels=all_labels)
    f1 = f1_score(y_test, preds, average="macro")

    # Measure single-patient TreeSHAP latency if compatible
    treeshap_latency = None
    if treeshap_ok:
        print(f"  [TreeSHAP] Verifying TreeExplainer for {name}...", flush=True)
        try:
            explainer = shap.TreeExplainer(clf)
            shap_start = time.time()
            _ = explainer.shap_values(sample_patient.values)
            treeshap_latency = round(time.time() - shap_start, 4)
            del explainer
        except Exception as exc:
            print(f"  [Warning] TreeExplainer check failed for {name}: {exc}", flush=True)
            treeshap_ok = False

    record = {
        "model": name,
        "category": spec["category"],
        "top1_accuracy": round(float(top1 * 100), 2),
        "top3_accuracy": round(float(top3 * 100), 2),
        "macro_f1": round(float(f1 * 100), 2),
        "training_time_sec": round(float(train_duration), 2),
        "treeshap_latency_sec": treeshap_latency,
        "treeshap_compatible": treeshap_ok,
        "is_selected": False,
    }
    results.append(record)

    print(
        f"  -> Top-1: {record['top1_accuracy']:.2f}% | "
        f"Top-3: {record['top3_accuracy']:.2f}% | "
        f"Macro F1: {record['macro_f1']:.2f}% | "
        f"Train: {record['training_time_sec']:.2f}s | "
        f"TreeSHAP: {treeshap_ok}"
        + (f" ({treeshap_latency:.4f}s)" if treeshap_latency is not None else ""),
        flush=True,
    )

    if name == "Random Forest":
        rf_estimator = clf

    if treeshap_ok:
        cand_key = (
            record["top3_accuracy"],
            record["top1_accuracy"],
            record["macro_f1"],
            -(record["treeshap_latency_sec"] if record["treeshap_latency_sec"] is not None else 999.0),
            -record["training_time_sec"],
        )
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_record = record
            best_estimator = clf

    # Free memory from non-retained models
    if clf is not best_estimator and clf is not rf_estimator:
        del clf
    gc.collect()

# 5. Mark Winner & Save Model Artifacts
best_record["is_selected"] = True
winner_name = best_record["model"]

best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_estimator, best_model_path)

safe_slug = re.sub(r"[^a-z0-9]+", "_", winner_name.lower()).strip("_")
winner_backup_path = os.path.join(MODELS_DIR, f"{safe_slug}_model.joblib")
joblib.dump(best_estimator, winner_backup_path)

if rf_estimator is not None:
    joblib.dump(rf_estimator, os.path.join(MODELS_DIR, "random_forest_model.joblib"))

# 6. Save Structured Benchmark Results JSON
benchmark_payload = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dataset": {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "n_classes": int(len(label_encoder.classes_)),
    },
    "selected_model": winner_name,
    "selection_criteria": (
        "Selected strictly from TreeSHAP-compatible tree ensembles by prioritizing "
        "Top-3 Differential Accuracy, Top-1 Accuracy, Macro F1-Score, and real-time SHAP/training efficiency."
    ),
    "models": results,
}

benchmark_json_path = os.path.join(MODELS_DIR, "benchmark_results.json")
with open(benchmark_json_path, "w", encoding="utf-8") as f:
    json.dump(benchmark_payload, f, indent=2)

# 7. Print Formatted 7-Model Benchmark Table
table_df = pd.DataFrame(
    [
        {
            "Model": r["model"],
            "Category": r["category"],
            "Top-1 (%)": f"{r['top1_accuracy']:.2f}%",
            "Top-3 (%)": f"{r['top3_accuracy']:.2f}%",
            "Macro F1 (%)": f"{r['macro_f1']:.2f}%",
            "Train (s)": f"{r['training_time_sec']:.2f}s",
            "TreeSHAP": "Yes" if r["treeshap_compatible"] else "No",
            "SHAP (s)": f"{r['treeshap_latency_sec']:.4f}s" if r["treeshap_latency_sec"] is not None else "N/A",
            "Status": "SELECTED" if r["is_selected"] else "Evaluated",
        }
        for r in results
    ]
)

print("\n" + "=" * 84, flush=True)
print("                      7-MODEL BENCHMARK EVALUATION RESULTS", flush=True)
print("=" * 84, flush=True)
print(table_df.to_string(index=False), flush=True)
print("=" * 84, flush=True)
print(
    f"\n[Winner Selected] {winner_name} "
    f"(Top-1: {best_record['top1_accuracy']:.2f}%, "
    f"Top-3: {best_record['top3_accuracy']:.2f}%, "
    f"Macro F1: {best_record['macro_f1']:.2f}%)",
    flush=True,
)
print(f"[Saved Artifacts] {best_model_path}", flush=True)
print(f"                  {winner_backup_path}", flush=True)
print(f"                  {benchmark_json_path}", flush=True)
print("=" * 84 + "\n", flush=True)
