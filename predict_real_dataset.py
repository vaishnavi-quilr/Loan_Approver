
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd


ROOT = Path(__file__).resolve().parent
TRACKING_DB = ROOT / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{TRACKING_DB.as_posix()}"
)

EXPERIMENT_NAME = "loan-approval-real-dataset"

MODEL_RUNS = {
    "1": {
        "name": "Logistic Regression",
        "run_id": None
    },
    "2": {
        "name": "Random Forest",
        "run_id": "71abd4ea0bc64d4d90b2d56eb3bda84f"
    },
    "3": {
        "name": "Gradient Boosting",
        "run_id": None
    }
}


experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise ValueError(
        f"MLflow experiment '{EXPERIMENT_NAME}' was not found."
    )

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    output_format="list"
)

for run in runs:
    model_name = run.data.params.get("model_name")
    run_id = run.info.run_id

    for model in MODEL_RUNS.values():
        if model["name"] == model_name:
            model["run_id"] = run_id



print("\n===================================")
print("       LOAN APPROVAL PREDICTOR")
print("===================================")

print("\nSelect a machine learning model:")

for key, model in MODEL_RUNS.items():
    print(f"{key}. {model['name']}")

choice = input("\nEnter your choice (1/2/3): ").strip()

if choice not in MODEL_RUNS:
    raise ValueError("Invalid model selection.")

selected_model = MODEL_RUNS[choice]

if not selected_model["run_id"]:
    raise ValueError(
        "No MLflow run found for the selected model."
    )

print(f"\nSelected model: {selected_model['name']}")


run_id = selected_model["run_id"]

model_uri = f"runs:/{run_id}/model"

print("\nLoading trained model from MLflow...")

model = mlflow.sklearn.load_model(model_uri)

print("Model loaded successfully.")



print("\n===================================")
print("       APPLICANT INFORMATION")
print("===================================")

applicant = {
    "no_of_dependents": int(
        input("Number of dependents: ")
    ),

    "education": input(
        "Education (Graduate / Not Graduate): "
    ).strip(),

    "self_employed": input(
        "Self-employed (Yes / No): "
    ).strip(),

    "income_annum": float(
        input("Annual income: ")
    ),

    "loan_amount": float(
        input("Loan amount: ")
    ),

    "loan_term": float(
        input("Loan term (years): ")
    ),

    "cibil_score": float(
        input("CIBIL score: ")
    ),

    "residential_assets_value": float(
        input("Residential assets value: ")
    ),

    "commercial_assets_value": float(
        input("Commercial assets value: ")
    ),

    "luxury_assets_value": float(
        input("Luxury assets value: ")
    ),

    "bank_asset_value": float(
        input("Bank asset value: ")
    )
}



input_df = pd.DataFrame([applicant])

input_df = input_df[
    [
        "no_of_dependents",
        "education",
        "self_employed",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value"
    ]
]



prediction = model.predict(input_df)[0]

probabilities = model.predict_proba(input_df)[0]

approved_probability = probabilities[1]
rejected_probability = probabilities[0]



print("\n===================================")
print("          PREDICTION RESULT")
print("===================================")

print("Model used:", selected_model["name"])

if prediction == 1:
    print("Predicted result: APPROVED")
else:
    print("Predicted result: REJECTED")

print(
    f"Approval probability: "
    f"{approved_probability * 100:.2f}%"
)

print(
    f"Rejection probability: "
    f"{rejected_probability * 100:.2f}%"
)

print("\nPrediction completed.")
