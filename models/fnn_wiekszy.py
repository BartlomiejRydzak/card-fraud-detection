from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from scikeras.wrappers import KerasClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

MODEL_DIR = Path(__file__).resolve().parent
DATASET_PATH = MODEL_DIR.parent / "creditcard.csv"
OUTPUT_PATH = MODEL_DIR / "wyniki_fnn_wiekszy.xlsx"

RANDOM_STATE = 0
TEST_SIZE = 0.25
FEATURE_COUNTS = (10, 15, 30)
THRESHOLD = 0.8
N_SPLITS = 10
EPOCHS = 30
BATCH_SIZE = 256


def build_fnn_wiekszy(meta):
    input_dim = meta["n_features_in_"]
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


def make_pipeline(k):
    classifier = KerasClassifier(
        model=build_fnn_wiekszy,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        random_state=RANDOM_STATE
    )
    return Pipeline([
        ("minmax", MinMaxScaler()),
        ("select", SelectKBest(score_func=chi2, k=k)),
        ("standard", StandardScaler()),
        ("fnn_wiekszy", classifier)
    ])


def calculate_metrics(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_proba),
        "PR_AUC": average_precision_score(y_true, y_proba),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }


def main():
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    dataset = pd.read_csv(DATASET_PATH)
    X = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1].astype(int)
    feature_names = X.columns

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    feature_counts = sorted(set(k for k in FEATURE_COUNTS if 1 <= k <= X_train.shape[1]))
    if not feature_counts:
        raise ValueError("FEATURE_COUNTS nie zawiera prawidlowej liczby cech.")

    results = []
    for k in feature_counts:
        print(f"\nFNN WIEKSZY | liczba wybieranych cech: {k}")
        pipeline = make_pipeline(k)
        cv_proba = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        cv_metrics = calculate_metrics(y_train, cv_proba, THRESHOLD)

        pipeline.fit(X_train, y_train)
        test_proba = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = calculate_metrics(y_test, test_proba, THRESHOLD)
        selector = pipeline.named_steps["select"]
        selected_features = feature_names[selector.get_support()].tolist()

        for evaluation, metrics in (("Cross-validation OOF", cv_metrics), ("Test", test_metrics)):
            results.append({
                "Model": "FNN_Wiekszy",
                "Evaluation": evaluation,
                "k": k,
                "Selected_features": ", ".join(selected_features),
                **metrics
            })
        print("Wyniki testowe:", test_metrics)

    results_df = pd.DataFrame(results)
    results_df.to_excel(OUTPUT_PATH, index=False)
    print(f"Wyniki zapisano do: {OUTPUT_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
