"""Run a separate DNN experiment without overwriting existing models."""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    matthews_corrcoef
)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "exl.csv"

OUTPUT = BASE / "comparison_runs" / "dnn_experiment_20261127"

FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges"
]


def main():

    # Never overwrite an existing experiment.
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    if not OUTPUT.is_dir():
        raise FileNotFoundError(
            f"Experiment folder does not exist: {OUTPUT}"
        )

    if any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Output folder is not empty: {OUTPUT}"
        )

    tf.keras.utils.set_random_seed(42)

    df = pd.read_csv(DATA_PATH)

    required = set(["customerID", "Churn"] + FEATURES)
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Invalid churn labels")

    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    y = (df["Churn"] == "Yes").astype(int)

    # Same held-out test split as the existing comparison reports.
    development, test = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        stratify=y,
        random_state=20261008
    )

    train, validation = train_test_split(
        development,
        test_size=0.1875,
        stratify=y.iloc[development],
        random_state=42
    )

    numeric = [
        "SeniorCitizen", "tenure",
        "MonthlyCharges", "TotalCharges"
    ]

    categorical = [
        feature for feature in FEATURES
        if feature not in numeric
    ]

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            numeric
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical
        )
    ])

    x_train = preprocessor.fit_transform(
        df.iloc[train][FEATURES]
    ).astype("float32")

    x_validation = preprocessor.transform(
        df.iloc[validation][FEATURES]
    ).astype("float32")

    x_test = preprocessor.transform(
        df.iloc[test][FEATURES]
    ).astype("float32")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=y.iloc[train]
    )

    history = model.fit(
        x_train,
        y.iloc[train].to_numpy(),
        validation_data=(
            x_validation,
            y.iloc[validation].to_numpy()
        ),
        epochs=50,
        batch_size=32,
        class_weight={
            0: float(weights[0]),
            1: float(weights[1])
        },
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=7,
                restore_best_weights=True
            )
        ],
        verbose=2
    )

    probabilities = model.predict(x_test, verbose=0).ravel()
    actual = y.iloc[test].to_numpy()
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(
            precision_score(actual, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(actual, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "mcc": float(matthews_corrcoef(actual, predictions))
    }

    matrix = confusion_matrix(actual, predictions).tolist()

    assert np.isclose(
        metrics["accuracy"],
        np.mean(actual == predictions)
    )

    # Save all artifacts only inside the new experiment folder.
    model.save(OUTPUT / "dnn_model.keras")
    joblib.dump(preprocessor, OUTPUT / "preprocessor.joblib")

    rng = np.random.default_rng(42)
    background_indices = rng.choice(
        len(x_train),
        min(30, len(x_train)),
        replace=False
    )

    np.save(
        OUTPUT / "background.npy",
        x_train[background_indices]
    )

    pd.DataFrame(history.history).to_csv(
        OUTPUT / "training_history.csv",
        index=False
    )

    pd.DataFrame({
        "actual": actual,
        "probability": probabilities,
        "predicted": predictions
    }).to_csv(
        OUTPUT / "test_predictions.csv",
        index=False
    )

    metadata = {
        "features": FEATURES,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "dataset_rows": len(df),
        "test_random_state": 20261008,
        "train_validation_random_state": 42,
        "prediction_threshold": 0.5
    }

    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    report = {
        "model": "DNN + Dropout + Class Weighting",
        "metrics": metrics,
        "confusion_matrix": matrix,
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test)
        },
        "prediction_threshold": 0.5,
        "dataset_rows": len(df),
        "missing_total_charges": int(
            df["TotalCharges"].isna().sum()
        ),
        "dataset_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest(),
        "evaluation_note": (
            "Same stratified test split as existing comparison "
            "experiments. This test set was previously inspected "
            "during model comparison; it is not an independent "
            "untouched final evaluation."
        )
    }

    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nDNN EXPERIMENT COMPLETED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
