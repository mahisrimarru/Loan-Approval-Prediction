"""Exploratory data analysis and chart export."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.features import TARGET

sns.set_theme(style="whitegrid")


def run_eda(csv_path: str, output_dir: str = "reports/figures") -> None:
    data = pd.read_csv(csv_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Shape:", data.shape)
    print("\nColumns:\n", data.dtypes)
    print("\nMissing values:\n", data.isna().sum())
    print("\nTarget distribution:\n", data[TARGET].value_counts(dropna=False))

    if TARGET in data.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=data, x=TARGET)
        plt.title("Loan approval class distribution")
        plt.tight_layout()
        plt.savefig(out / "target_distribution.png", dpi=160)
        plt.close()

    if "ApplicantIncome" in data.columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(data["ApplicantIncome"].dropna(), kde=True)
        plt.title("Applicant income distribution")
        plt.tight_layout()
        plt.savefig(out / "applicant_income.png", dpi=160)
        plt.close()

    if {"Education", TARGET}.issubset(data.columns):
        plt.figure(figsize=(7, 4))
        sns.countplot(data=data, x="Education", hue=TARGET)
        plt.title("Education vs loan status")
        plt.tight_layout()
        plt.savefig(out / "education_vs_status.png", dpi=160)
        plt.close()

    if {"Credit_History", TARGET}.issubset(data.columns):
        plt.figure(figsize=(7, 4))
        sns.countplot(data=data, x="Credit_History", hue=TARGET)
        plt.title("Credit history vs loan status")
        plt.tight_layout()
        plt.savefig(out / "credit_history_vs_status.png", dpi=160)
        plt.close()

    numeric = data.select_dtypes(include="number")
    if not numeric.empty:
        plt.figure(figsize=(9, 6))
        sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Numerical feature correlation")
        plt.tight_layout()
        plt.savefig(out / "correlation_heatmap.png", dpi=160)
        plt.close()

    print(f"\nEDA charts saved to: {out.resolve()}")
