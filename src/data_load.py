"""
data_load.py
Loads the Kaggle Pima Indians Diabetes Dataset.

Expected CSV columns:
['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin',
 'BMI','DiabetesPedigreeFunction','Age','Outcome']
"""

import os
import pandas as pd


def load_pima(path):
    """Load the Pima dataset from CSV and return X, y."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download from Kaggle and save as data/raw/pima.csv"
        )

    df = pd.read_csv(path)

    # Separate features and target
    y = df["Outcome"]
    X = df.drop(columns=["Outcome"])

    return X, y
