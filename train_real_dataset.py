
from pathlib import Path

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_approval_dataset.csv"
TRACKING_DB = ROOT / "mlflow.db"

RANDOM_STATE = 42

mlflow.set_tracking_uri(
    f"sqlite:///{TRACKING_DB.as_posix()}"
)

mlflow.set_experiment("loan-approval-real-dataset")



print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)


df.columns = df.columns.str.strip()


df = df.drop(columns=["loan_id"])


categorical_features = [
    "education",
    "self_employed"
]

for column in categorical_features:
    df[column] = df[column].astype(str).str.strip()


df["loan_status"] = df["loan_status"].astype(str).str.strip()


df["loan_status"] = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

if df["loan_status"].isna().any():
    raise ValueError("Unexpected loan_status values found.")

df["residential_assets_value"] = (
    df["residential_assets_value"].replace(-100000, np.nan)
)

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)



X = df.drop(columns=["loan_status"])
y = df["loan_status"]

numeric_features = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]

categorical_features = [
    "education",
    "self_employed"
]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))



numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)



models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}



results = []

print("\nStarting model comparison...")

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    with mlflow.start_run(run_name=model_name):

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("feature_count", X.shape[1])

        
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc
        })

        
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            serialization_format="cloudpickle"
        )

        mlflow.log_text(
            classification_report(
                y_test,
                predictions,
                target_names=["Rejected", "Approved"],
                zero_division=0
            ),
            "classification_report.txt"
        )

        run_id = mlflow.active_run().info.run_id

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "run_id": run_id
        })

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=["Rejected", "Approved"],
                zero_division=0
            )
        )

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))



results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

print("\n===================================")
print("       MODEL COMPARISON")
print("===================================")

print(
    results_df[
        ["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ].to_string(index=False)
)




best_model = results_df.iloc[0]

print("\n===================================")
print("          BEST MODEL")
print("===================================")

print("Model:", best_model["model"])
print("ROC-AUC:", round(best_model["roc_auc"], 4))
print("Run ID:", best_model["run_id"])

print("\nMLflow experiment: loan-approval-real-dataset")
print("Tracking database:", TRACKING_DB)
print("\nTraining and evaluation completed successfully.")
