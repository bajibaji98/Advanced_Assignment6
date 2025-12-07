"""
main.py
Runs the complete workflow for the Pima Indians Diabetes Dataset.

Usage:
    python src/main.py --data-path data/raw/pima.csv --out figures/
"""

import argparse
import joblib
from data_load import load_pima
from model_train import train_and_persist
from interpret import model_feature_importance, permutation_importance_plot, pdp_and_ice
from evaluate import evaluate_and_save


def run(data_path, out_dir):
    # Load dataset
    X, y = load_pima(data_path)
    numeric_cols = list(X.columns)

    # Train + persist
    model_path = train_and_persist(X, y, numeric_cols, out_path="models/model.joblib")

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    X_test = artifact["X_test"]
    y_test = artifact["y_test"]

    # Interpretability outputs
    model_feature_importance(
        pipeline, numeric_cols, f"{out_dir}/feature_importance_model.png"
    )

    permutation_importance_plot(
        pipeline, X_test, y_test, numeric_cols, f"{out_dir}/feature_importance_perm.png"
    )

    pdp_and_ice(
        pipeline, X_test,
        features=["Glucose", "BMI"],   # clinically meaningful
        out_png_prefix=f"{out_dir}/pdp"
    )

    # Evaluate
    metrics = evaluate_and_save(
        pipeline, X_test, y_test, out_csv=f"{out_dir}/test_predictions.csv"
    )

    print("Evaluation metrics:", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/raw/pima.csv")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    run(args.data_path, args.out)
