"""Train, compare, tune and evaluate loan approval classifiers."""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_validate
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.features import prepare_features, TARGET

warnings.filterwarnings("ignore")

DATA_PATH = Path("data/train_u6lujuX_CVtuZ9i.csv")
ARTIFACT_DIR = Path("artifacts")
REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put the Kaggle training CSV there."
        )

    ARTIFACT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    if TARGET not in raw.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")

    y = raw[TARGET].map({"Y": 1, "N": 0})
    valid = y.notna()
    raw = raw.loc[valid].copy()
    y = y.loc[valid].astype(int)

    # Loan_ID is an identifier, not a predictive applicant characteristic.
    raw = raw.drop(columns=["Loan_ID"], errors="ignore")
    X = prepare_features(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    rows = []
    fitted_pipelines = {}

    print("Comparing candidate models with 5-fold stratified CV...")
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", estimator)
        ])
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=-1
        )
        rows.append({
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV F1": scores["test_f1"].mean(),
            "CV ROC-AUC": scores["test_roc_auc"].mean()
        })
        fitted_pipelines[name] = pipeline
        print(f"{name}: CV F1={scores['test_f1'].mean():.3f}, "
              f"ROC-AUC={scores['test_roc_auc'].mean():.3f}")

    comparison = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nCross-validation comparison:\n", comparison.to_string(index=False))

    # Tune Random Forest. The untouched test set is not used for tuning.
    rf_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", RandomForestClassifier(
            class_weight="balanced", random_state=42
        ))
    ])
    param_grid = {
        "classifier__n_estimators": [150, 300],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }
    search = GridSearchCV(
        rf_pipeline, param_grid, cv=cv, scoring="roc_auc",
        n_jobs=-1, refit=True
    )
    print("\nTuning Random Forest with GridSearchCV...")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print("Best parameters:", search.best_params_)
    print("Best CV ROC-AUC:", round(search.best_score_, 4))

    # Final evaluation is performed once on the held-out test split.
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "best_cv_roc_auc": float(search.best_score_),
        "best_parameters": search.best_params_,
        "test_rows": int(len(y_test))
    }

    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(best_model, ARTIFACT_DIR / "loan_approval_model.joblib")
    comparison.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)

    report = classification_report(
        y_test, y_pred, target_names=["Rejected", "Approved"], zero_division=0
    )
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print("\nFinal held-out test metrics:")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n", report)

    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, y_pred),
        display_labels=["Rejected", "Approved"]
    ).plot(cmap="Blues")
    plt.title("Random Forest – Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("Random Forest – Test ROC Curve")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=160)
    plt.close()

    print("\nSaved model to artifacts/loan_approval_model.joblib")
    print("Saved metrics, comparison table and evaluation charts.")


if __name__ == "__main__":
    main()
