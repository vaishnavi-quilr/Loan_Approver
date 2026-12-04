# Local Loan Approval Classifier with MLflow

A small traditional-ML exercise using a Random Forest classifier, Scikit-learn, Pandas and MLflow. Everything runs locally.

> Educational demonstration only. The dataset is synthetic and the model must not be used for real lending, eligibility decisions, or financial advice.

## 1. Requirements

- Python 3.10–3.12 recommended
- Windows PowerShell (commands below), macOS or Linux
- Internet only for the initial Python package installation

## 2. Set up (Windows PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

## 3. Generate sample data and train

```powershell
python generate_data.py
python train.py
```

Training creates a local `mlruns` folder. MLflow records the model, parameters and evaluation metrics there. The training script prints a run ID, model URI, accuracy, precision, recall and F1 score.

## 4. Make a prediction

```powershell
python predict.py
```

The defaults describe one fictional applicant. You can change the input values:

```powershell
python predict.py --income 80000 --credit-score 760 --loan-amount 100000 --employment-years 6 --debt-to-income 0.25 --existing-loans 0 --dependents 1 --employment-type salaried --education postgraduate
```

The prediction script automatically loads the latest model logged in this local MLflow experiment.

## 5. View MLflow runs

Keep the virtual environment activated, then run:

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Open http://127.0.0.1:5000 in your browser. Select the `loan-approval-classifier` experiment to compare runs, parameters, metrics and model artifacts.

Stop the UI with `Ctrl+C`.

## 6. Train again to create another run

Change model parameters in `train.py` (for example `n_estimators=250`) and run:

```powershell
python train.py
```

MLflow will create another run in the same experiment, allowing you to compare results.

## Project structure

```text
loan_approval_mlflow/
├── data/
│   └── loan_approval.csv
├── generate_data.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

The `mlruns/` folder is created after training and stores MLflow's local tracking data and model artifacts.
