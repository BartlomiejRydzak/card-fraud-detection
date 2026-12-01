import pandas as pd
from pathlib import Path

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

DATASET_PATH = "../creditcard.csv"
MODEL_DIR = Path(__file__).resolve().parent
DATASET_PATH = MODEL_DIR.parent / "creditcard.csv"
OUTPUT_PATH = MODEL_DIR / "wyniki_cnn1d_wiekszy.xlsx"

RANDOM_STATE = 0
TEST_SIZE = 0.25

FEATURE_COUNTS = (10, 15, 30)
THRESHOLD = 0.8

N_SPLITS = 10
EPOCHS = 30
BATCH_SIZE = 256


# ============================================================
# 2. BUDOWA MODELU 1D-CNN
# ============================================================

def build_cnn_wiekszy(meta):
    input_dim = meta["n_features_in_"]

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(input_dim,)),

        tf.keras.layers.Reshape((input_dim, 1)),

        tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.Conv1D(
            filters=256,
            kernel_size=3,
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.GlobalMaxPooling1D(),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy"
    )

    return model

def make_pipeline(k):

    cnn = KerasClassifier(
        model=build_cnn_wiekszy,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("minmax", MinMaxScaler()),

        ("select", SelectKBest(
            score_func=chi2,
            k=k
        )),

        ("standard", StandardScaler()),

        ("cnn_wiekszy", cnn)
    ])

    return pipeline

def calculate_metrics(y_true, y_proba, threshold):

    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": threshold,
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
        "ROC_AUC": roc_auc_score(y_true, y_proba),
        "PR_AUC": average_precision_score(y_true, y_proba),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

def main():

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    print("Wczytywanie danych...")

    dataset = pd.read_csv(DATASET_PATH)

    X = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1].astype(int)

    feature_names = X.columns

    print(f"Liczba obserwacji: {len(dataset)}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Liczba oszustw: {(y == 1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    feature_counts = sorted(set(
        k for k in FEATURE_COUNTS
        if 1 <= k <= X_train.shape[1]
    ))

    if not feature_counts:
        raise ValueError(
            "Nie podano prawidĹ‚owej liczby cech."
        )

    results = []

    for k in feature_counts:

        print("\n" + "=" * 60)
        print(f"1D-CNN WIEKSZY | liczba wybieranych cech: {k}")
        print("=" * 60)

        pipeline = make_pipeline(k)

        print("Uruchamianie cross_val_predict...")

        cv_proba = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        cv_metrics = calculate_metrics(
            y_true=y_train,
            y_proba=cv_proba,
            threshold=THRESHOLD
        )

        print("Trenowanie koĹ„cowego modelu...")

        pipeline.fit(X_train, y_train)

        test_proba = pipeline.predict_proba(X_test)[:, 1]

        test_metrics = calculate_metrics(
            y_true=y_test,
            y_proba=test_proba,
            threshold=THRESHOLD
        )

        selector = pipeline.named_steps["select"]

        selected_features = feature_names[
            selector.get_support()
        ].tolist()

        results.append({
            "Model": "1D-CNN_Wiekszy",
            "Evaluation": "Cross-validation OOF",
            "k": k,
            "Selected_features": ", ".join(selected_features),
            **cv_metrics
        })

        results.append({
            "Model": "1D-CNN_Wiekszy",
            "Evaluation": "Test",
            "k": k,
            "Selected_features": ", ".join(selected_features),
            **test_metrics
        })

        print("\nWyniki walidacji krzyĹĽowej:")
        for name, value in cv_metrics.items():
            print(f"{name}: {value}")

        print("\nWyniki na zbiorze testowym:")
        for name, value in test_metrics.items():
            print(f"{name}: {value}")

    results_df = pd.DataFrame(results)

    results_df.to_excel(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("ZAKOĹCZONO EKSPERYMENTY")
    print(f"Wyniki zapisano do: {OUTPUT_PATH}")
    print("=" * 60)

    print(results_df[
        [
            "Model",
            "Evaluation",
            "k",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC",
            "PR_AUC"
        ]
    ].to_string(index=False))

if __name__ == "__main__":
    main()

