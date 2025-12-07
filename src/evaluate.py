"""
evaluate.py
Compute accuracy, precision, recall, F1, ROC-AUC and save predictions.
"""

import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def evaluate_and_save(pipeline, X_test, y_test, out_csv=None):
    """Run evaluation metrics and save predictions."""
    y_pred = pipeline.predict(X_test)

    # Probability predictions (if supported)
    if hasattr(pipeline.named_steps["clf"], "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0)
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_test, y_prob)
        except Exception:
            metrics["roc_auc"] = None

    # Save predictions
    if out_csv:
        df = X_test.copy()
        df["y_true"] = y_test.values
        df["y_pred"] = y_pred
        if y_prob is not None:
            df["y_prob"] = y_prob

        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)

    return metrics
