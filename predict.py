from pathlib import Path
import argparse
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Predict a fictional loan application outcome.")
    parser.add_argument("--model-uri", help="Optional MLflow model URI. Defaults to latest run.")
    parser.add_argument("--income", type=float, default=65000)
    parser.add_argument("--credit-score", type=float, default=720)
    parser.add_argument("--loan-amount", type=float, default=90000)
    parser.add_argument("--employment-years", type=float, default=5)
    parser.add_argument("--debt-to-income", type=float, default=0.28)
    parser.add_argument("--existing-loans", type=float, default=1)
    parser.add_argument("--dependents", type=float, default=1)
    parser.add_argument("--employment-type", choices=["salaried", "self_employed"], default="salaried")
    parser.add_argument("--education", choices=["undergraduate", "graduate", "postgraduate"], default="graduate")
    args = parser.parse_args()

    tracking_db = ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    model_uri = args.model_uri

    if not model_uri:
        client = MlflowClient()
        experiment = client.get_experiment_by_name("loan-approval-classifier")
        if experiment is None:
            raise RuntimeError("No trained experiment found. Run: python train.py")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise RuntimeError("No training runs found. Run: python train.py")
        model_uri = f"runs:/{runs[0].info.run_id}/loan_approval_model"

    model = mlflow.pyfunc.load_model(model_uri)
    application = pd.DataFrame([{
        "income": args.income,
        "credit_score": args.credit_score,
        "loan_amount": args.loan_amount,
        "employment_years": args.employment_years,
        "debt_to_income": args.debt_to_income,
        "existing_loans": args.existing_loans,
        "dependents": args.dependents,
        "employment_type": args.employment_type,
        "education": args.education,
    }])

    prediction = int(model.predict(application)[0])
    print(f"\nPredicted result: {'APPROVED' if prediction == 1 else 'REJECTED'}")
    print(f"Model used: {model_uri}")
    print("\nNote: This is a synthetic educational example, not a real credit decision.")

if __name__ == "__main__":
    main()
