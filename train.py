
# Random Forest classifier
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from mlflow.models import infer_signature

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_approval.csv"
TRACKING_DIR = ROOT / "mlruns"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset missing. Run: python generate_data.py")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["approved"])
    y = df["approved"]

    numeric_features = [
        "income", "credit_score", "loan_amount", "employment_years",
        "debt_to_income", "existing_loans", "dependents"
    ]
    categorical_features = ["employment_type", "education"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    tracking_db = ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")

    mlflow.set_experiment("loan-approval-classifier")

    with mlflow.start_run(run_name="random-forest-baseline") as run:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
        }

        mlflow.log_params({
            "model_type": "RandomForestClassifier",
            "n_estimators": 150,
            "max_depth": 8,
            "test_size": 0.20,
            "random_state": 42,
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
        })
        mlflow.log_metrics(metrics)
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
        sk_model=model,
        name="loan_approval_model",
        signature=signature,
        input_example=X_train.head(3),
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree",
        ],
    )

        print("\nTraining complete.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: runs:/{run.info.run_id}/loan_approval_model")
        print("\nTest metrics:")
        for name, value in metrics.items():
            print(f"{name}: {value:.3f}")
        print("\nConfusion matrix [ [TN, FP], [FN, TP] ]:")
        print(confusion_matrix(y_test, predictions))
        print("\nOpen MLflow UI with: mlflow ui --backend-store-uri ./mlruns")

if __name__ == "__main__":
    main()
