# Loan Approval Prediction Using Machine Learning

Advanced academic project using Python, scikit-learn, and Streamlit.

## 1. Dataset

Download the Loan Prediction Problem dataset from Kaggle:

https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

Place the training file here:

`data/train_u6lujuX_CVtuZ9i.csv`

The training CSV should include the target column `Loan_Status` with values `Y` and `N`.
Do not rename the columns. The app and training code use the standard Kaggle column names.

## 2. Setup in VS Code (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If script activation is blocked for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Run EDA

```powershell
python -m src.eda
```

Charts are saved under `reports/figures/`.

## 4. Train and evaluate models

```powershell
python -m src.train
```

This compares six classifiers using stratified cross-validation, tunes Random Forest
using GridSearchCV, evaluates the tuned model on a held-out test split, and saves:

- `artifacts/loan_approval_model.joblib`
- `artifacts/metrics.json`
- `artifacts/model_comparison.csv`
- `reports/classification_report.txt`
- `reports/figures/confusion_matrix.png`
- `reports/figures/roc_curve.png`

The test set is held out from model selection and hyperparameter tuning.

## 5. Launch Streamlit

```powershell
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## 6. Project structure

```text
Loan-Approval-Prediction/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── train_u6lujuX_CVtuZ9i.csv
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── eda.py
│   └── train.py
├── artifacts/
└── reports/
    └── figures/
```

## Important academic and ethical note

This dataset is a small historical educational dataset. Its patterns may reflect
historical lending practices and bias. The model output is not a real bank decision,
does not establish creditworthiness, and must not be used to approve or reject actual
loan applicants. Evaluate subgroup performance and fairness before any real-world
application. The displayed probability is not necessarily calibrated.
