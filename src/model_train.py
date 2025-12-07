"""
model_train.py
Preprocesses numeric features and trains HistGradientBoostingClassifier using a Pipeline.
"""

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier


def build_pipeline(numeric_cols):
    """Build preprocessing + model pipeline."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    preproc = ColumnTransformer([
        ("num", num_pipe, numeric_cols)
    ])

    clf = HistGradientBoostingClassifier(random_state=42)

    pipe = Pipeline([
        ("preproc", preproc),
        ("clf", clf)
    ])

    return pipe


def train_and_persist(X, y, numeric_cols, out_path="models/model.joblib"):
    """Train the model and save pipeline + test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipe = build_pipeline(numeric_cols)
    pipe.fit(X_train, y_train)

    joblib.dump({
        "pipeline": pipe,
        "X_test": X_test,
        "y_test": y_test
    }, out_path)

    return out_path
