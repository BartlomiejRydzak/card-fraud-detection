
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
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
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

RANDOM_STATE = 0
TEST_SIZE = 0.25
N_SPLITS = 5

FEATURE_COUNTS = (10, 15, 30)

BOTTLENECK_SIZE = 16
EPOCHS = 30
BATCH_SIZE = 512
THRESHOLD_PERCENTILE = 99.5
MODEL_DIR = Path(__file__).resolve().parent
DATASET_PATH = MODEL_DIR.parent / "creditcard.csv"
OUTPUT_PATH = MODEL_DIR / "wyniki_autoencoder_wiekszy.xlsx"

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)

dataset = pd.read_csv(DATASET_PATH)

X = dataset.iloc[:, :-1].astype("float32")
y = dataset.iloc[:, -1].astype(int)

feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Liczba cech:", X.shape[1])
print("Transakcje treningowe:", len(X_train))
print("Transakcje testowe:", len(X_test))
print("Oszustwa w zbiorze treningowym:", int(y_train.sum()))
print("Oszustwa w zbiorze testowym:", int(y_test.sum()))


def build_autoencoder(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(BOTTLENECK_SIZE, activation="relu"),
        Dense(32, activation="relu"),
        Dense(64, activation="relu"),
        Dense(128, activation="relu"),
        Dense(input_dim, activation="linear")
    ])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


def reconstruction_errors(model, X_scaled):
    reconstructed = model.predict(
        X_scaled,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    return np.mean(
        np.square(X_scaled - reconstructed),
        axis=1
    )


def fit_autoencoder_and_threshold(
    X_fit,
    X_threshold,
    feature_scaler,
    selector,
    k
):
    X_fit_minmax = feature_scaler.transform(X_fit)
    X_threshold_minmax = feature_scaler.transform(X_threshold)

    X_fit_selected = selector.transform(X_fit_minmax)
    X_threshold_selected = selector.transform(X_threshold_minmax)

    scaler = StandardScaler()

    X_fit_scaled = scaler.fit_transform(
        X_fit_selected
    ).astype("float32")

    X_threshold_scaled = scaler.transform(
        X_threshold_selected
    ).astype("float32")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = build_autoencoder(X_fit_scaled.shape[1])

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    model.fit(
        X_fit_scaled,
        X_fit_scaled,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stopping],
        shuffle=True,
        verbose=0
    )

    threshold_errors = reconstruction_errors(
        model,
        X_threshold_scaled
    )

    threshold = np.percentile(
        threshold_errors,
        THRESHOLD_PERCENTILE
    )

    return model, scaler, threshold


def calculate_metrics(y_true, anomaly_scores, threshold):
    y_pred = (anomaly_scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_true, anomaly_scores),
        "PR AUC": average_precision_score(
            y_true, anomaly_scores
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


def select_features(X_fit_all, y_fit_all, k):
    feature_scaler = MinMaxScaler()
    X_minmax = feature_scaler.fit_transform(X_fit_all)

    selector = SelectKBest(
        score_func=chi2,
        k=k
    )
    selector.fit(X_minmax, y_fit_all)

    selected_names = np.array(feature_names)[
        selector.get_support()
    ].tolist()

    return feature_scaler, selector, selected_names


cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

all_rows = []

for k in FEATURE_COUNTS:
    print(f"\n{'=' * 50}")
    print(f"Autoencoder â€” liczba cech: {k}")
    print(f"{'=' * 50}")

    oof_scores = np.zeros(len(X_train), dtype=float)
    oof_predictions = np.zeros(len(X_train), dtype=int)
    fold_thresholds = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1
    ):
        print(f"Walidacja: fold {fold}/{N_SPLITS}")

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        feature_scaler, selector, _ = select_features(
            X_fold_train,
            y_fold_train,
            k
        )

        normal_fold = X_fold_train.loc[y_fold_train == 0]

        X_fit, X_threshold = train_test_split(
            normal_fold,
            test_size=0.20,
            random_state=RANDOM_STATE + fold
        )

        model, scaler, threshold = fit_autoencoder_and_threshold(
            X_fit,
            X_threshold,
            feature_scaler,
            selector,
            k
        )

        X_val_minmax = feature_scaler.transform(X_fold_val)
        X_val_selected = selector.transform(X_val_minmax)
        X_val_scaled = scaler.transform(
            X_val_selected
        ).astype("float32")

        scores = reconstruction_errors(model, X_val_scaled)

        oof_scores[val_idx] = scores
        oof_predictions[val_idx] = (
            scores > threshold
        ).astype(int)

        fold_thresholds.append(threshold)

        print(
            f"  PrĂłg: {threshold:.6f} | "
            f"Oszustwa w foldzie: {int(y_fold_val.sum())}"
        )

    cv_threshold = float(np.median(fold_thresholds))

    cv_metrics = calculate_metrics(
        y_train,
        oof_scores,
        cv_threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        oof_predictions,
        labels=[0, 1]
    ).ravel()

    cv_metrics.update({
        "Accuracy": accuracy_score(y_train, oof_predictions),
        "Precision": precision_score(
            y_train, oof_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_train, oof_predictions, zero_division=0
        ),
        "F1": f1_score(
            y_train, oof_predictions, zero_division=0
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })

    final_feature_scaler, final_selector, selected_names = (
        select_features(X_train, y_train, k)
    )

    cv_row = {
        "Model": "Autoencoder_Wiekszy",
        "Evaluation": "Cross-validation OOF",
        "Features": k,
        "Selected_features": ", ".join(selected_names),
        **cv_metrics
    }
    all_rows.append(cv_row)

    normal_train = X_train.loc[y_train == 0]

    X_fit_final, X_threshold_final = train_test_split(
        normal_train,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    final_model, final_scaler, final_threshold = (
        fit_autoencoder_and_threshold(
            X_fit_final,
            X_threshold_final,
            final_feature_scaler,
            final_selector,
            k
        )
    )

    X_test_minmax = final_feature_scaler.transform(X_test)
    X_test_selected = final_selector.transform(X_test_minmax)
    X_test_scaled = final_scaler.transform(
        X_test_selected
    ).astype("float32")

    test_scores = reconstruction_errors(
        final_model,
        X_test_scaled
    )

    test_metrics = calculate_metrics(
        y_test,
        test_scores,
        final_threshold
    )

    test_row = {
        "Model": "Autoencoder_Wiekszy",
        "Evaluation": "Test",
        "Features": k,
        "Selected_features": ", ".join(selected_names),
        **test_metrics
    }
    all_rows.append(test_row)

    print("\nWyniki OOF:")
    print(pd.Series(cv_row).to_string())

    print("\nWyniki testowe:")
    print(pd.Series(test_row).to_string())


column_order = [
    "Model",
    "Evaluation",
    "Features",
    "Selected_features",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC AUC",
    "PR AUC",
    "TN",
    "FP",
    "FN",
    "TP"
]

results = pd.DataFrame(all_rows)
results = results[column_order]

results.to_excel(
    OUTPUT_PATH,
    index=False
)

print("\nWyniki koĹ„cowe:")
print(results.to_string(index=False))
print("\nZapisano wyniki do wyniki_autoencoder_wiekszy.xlsx")

