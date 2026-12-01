"""Autoenkoder do wykrywania oszustw (uczenie wylacznie na transakcjach prawidlowych).

Zastepuje dwa wczesniejsze skrypty (podstawowy i wiekszy); wariant wybiera sie
argumentem --variant. Zmiany wzgledem poprzednich wersji (review):
  * Wiekszy autoenkoder mial waskie gardlo 16 przy 10 i 15 cechach wejsciowych,
    czyli brak kompresji (przestrzen ukryta >= wejscie) - siec mogla uczyc sie
    odwzorowania tozsamosciowego i odtwarzac rowniez oszustwa. Teraz waskie
    gardlo jest wspolne (domyslnie 8) i zawsze mniejsze niz liczba cech.
  * ROC-AUC / PR-AUC dla CV liczone per fold (srednia i odchylenie); AUC z
    polaczonych wynikow OOF miesza skale bledu rekonstrukcji z roznych modeli.
  * Schemat wynikow zgodny z imbalanced_comparison.py (ROC_AUC, PR_AUC,
    Cost_5/10/20) - latwiejsze laczenie wynikow.
  * Sciezka do danych niezalezna od katalogu roboczego; naprawione znaki
    (mojibake) w komunikatach; parametry przez argumenty; metadane do JSON.
  * Prog (percentyl bledu rekonstrukcji) mozna zmieniac: --percentile.

Uruchomienie: python models/autoencoder.py --variant podstawowy|wiekszy
"""

from pathlib import Path
import argparse
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input

RANDOM_STATE = 0
TEST_SIZE = 0.25
N_SPLITS = 5
FEATURE_COUNTS = (10, 15, 30)
EPOCHS = 30
BATCH_SIZE = 512

MODEL_DIR = Path(__file__).resolve().parent
DATASET_PATH = MODEL_DIR.parent / "creditcard.csv"

# Szerokosci warstw ukrytych enkodera (dekoder jest lustrzany).
VARIANTS = {
    "podstawowy": {"name": "Autoencoder", "hidden": (16,)},
    "wiekszy": {"name": "Autoencoder_Wiekszy", "hidden": (128, 64, 32)},
}


def build_autoencoder(input_dim, hidden, bottleneck):
    if bottleneck >= input_dim:
        raise ValueError(
            f"Waskie gardlo ({bottleneck}) musi byc mniejsze niz liczba cech ({input_dim})."
        )
    layers = [Input(shape=(input_dim,))]
    layers += [Dense(width, activation="relu") for width in hidden]
    layers.append(Dense(bottleneck, activation="relu"))
    layers += [Dense(width, activation="relu") for width in reversed(hidden)]
    layers.append(Dense(input_dim, activation="linear"))
    model = Sequential(layers)
    model.compile(optimizer="adam", loss="mse")
    return model


def reconstruction_errors(model, X_scaled):
    reconstructed = model.predict(X_scaled, batch_size=BATCH_SIZE, verbose=0)
    return np.mean(np.square(X_scaled - reconstructed), axis=1)


def select_features(X_fit_all, y_fit_all, k, feature_names):
    feature_scaler = MinMaxScaler()
    X_minmax = feature_scaler.fit_transform(X_fit_all)
    selector = SelectKBest(score_func=chi2, k=k)
    selector.fit(X_minmax, y_fit_all)
    selected_names = np.array(feature_names)[selector.get_support()].tolist()
    return feature_scaler, selector, selected_names


def fit_autoencoder_and_threshold(X_fit, X_threshold, feature_scaler, selector,
                                  hidden, bottleneck, percentile):
    X_fit_selected = selector.transform(feature_scaler.transform(X_fit))
    X_threshold_selected = selector.transform(feature_scaler.transform(X_threshold))

    scaler = StandardScaler()
    X_fit_scaled = scaler.fit_transform(X_fit_selected).astype("float32")
    X_threshold_scaled = scaler.transform(X_threshold_selected).astype("float32")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = build_autoencoder(X_fit_scaled.shape[1], hidden, bottleneck)

    model.fit(
        X_fit_scaled, X_fit_scaled,
        epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=4,
                                 restore_best_weights=True)],
        shuffle=True, verbose=0,
    )
    threshold = np.percentile(
        reconstruction_errors(model, X_threshold_scaled), percentile
    )
    return model, scaler, threshold


def confusion_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Cost_5": int(fp + 5 * fn),
        "Cost_10": int(fp + 10 * fn),
        "Cost_20": int(fp + 20 * fn),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def calculate_metrics(y_true, scores, threshold):
    y_pred = (scores > threshold).astype(int)
    return {
        "Threshold": float(threshold),
        **confusion_metrics(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "PR_AUC": average_precision_score(y_true, scores),
    }


def main(variant, percentile, bottleneck, feature_counts):
    cfg = VARIANTS[variant]
    model_name, hidden = cfg["name"], cfg["hidden"]
    output_path = MODEL_DIR / f"wyniki_autoencoder_{variant}.xlsx"

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    dataset = pd.read_csv(DATASET_PATH)
    X = dataset.iloc[:, :-1].astype("float32")
    y = dataset.iloc[:, -1].astype(int)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("Liczba cech:", X.shape[1])
    print("Transakcje treningowe:", len(X_train), "| testowe:", len(X_test))
    print("Oszustwa w zbiorze treningowym:", int(y_train.sum()),
          "| testowym:", int(y_test.sum()))

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    all_rows = []

    for k in feature_counts:
        if not 1 <= k <= X.shape[1]:
            continue
        if bottleneck >= k:
            print(f"Pomijam k={k}: waskie gardlo {bottleneck} >= liczba cech.")
            continue
        print(f"\n{'=' * 50}\n{model_name} - liczba cech: {k}\n{'=' * 50}")

        oof_scores = np.zeros(len(X_train), dtype=float)
        oof_predictions = np.zeros(len(X_train), dtype=int)
        fold_thresholds, fold_roc, fold_pr = [], [], []

        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
            print(f"Walidacja: fold {fold}/{N_SPLITS}")
            X_fold_train, y_fold_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_fold_val, y_fold_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

            feature_scaler, selector, _ = select_features(
                X_fold_train, y_fold_train, k, feature_names
            )
            normal_fold = X_fold_train.loc[y_fold_train == 0]
            X_fit, X_threshold = train_test_split(
                normal_fold, test_size=0.20, random_state=RANDOM_STATE + fold
            )
            model, scaler, threshold = fit_autoencoder_and_threshold(
                X_fit, X_threshold, feature_scaler, selector,
                hidden, bottleneck, percentile,
            )

            X_val_scaled = scaler.transform(
                selector.transform(feature_scaler.transform(X_fold_val))
            ).astype("float32")
            scores = reconstruction_errors(model, X_val_scaled)

            oof_scores[val_idx] = scores
            oof_predictions[val_idx] = (scores > threshold).astype(int)
            fold_thresholds.append(threshold)
            fold_roc.append(roc_auc_score(y_fold_val, scores))
            fold_pr.append(average_precision_score(y_fold_val, scores))
            print(f"  Próg: {threshold:.6f} | Oszustwa w foldzie: {int(y_fold_val.sum())}")

        # Macierz pomylek z predykcji OOF (prog kazdego foldu). Kolumna Threshold
        # to mediana progow foldow - tylko informacyjnie; AUC z polaczonych
        # wynikow OOF zachowane dla zgodnosci, a wiarygodne sa kolumny *_foldmean.
        cv_metrics = {
            "Threshold": float(np.median(fold_thresholds)),
            **confusion_metrics(y_train, oof_predictions),
            "ROC_AUC": roc_auc_score(y_train, oof_scores),
            "PR_AUC": average_precision_score(y_train, oof_scores),
            "ROC_AUC_foldmean": float(np.mean(fold_roc)),
            "ROC_AUC_foldstd": float(np.std(fold_roc, ddof=1)),
            "PR_AUC_foldmean": float(np.mean(fold_pr)),
            "PR_AUC_foldstd": float(np.std(fold_pr, ddof=1)),
        }

        final_feature_scaler, final_selector, selected_names = select_features(
            X_train, y_train, k, feature_names
        )
        all_rows.append({"Model": model_name, "Evaluation": "Cross-validation OOF",
                         "Features": k, "Selected_features": ", ".join(selected_names),
                         **cv_metrics})

        normal_train = X_train.loc[y_train == 0]
        X_fit_final, X_threshold_final = train_test_split(
            normal_train, test_size=0.20, random_state=RANDOM_STATE
        )
        final_model, final_scaler, final_threshold = fit_autoencoder_and_threshold(
            X_fit_final, X_threshold_final, final_feature_scaler, final_selector,
            hidden, bottleneck, percentile,
        )
        X_test_scaled = final_scaler.transform(
            final_selector.transform(final_feature_scaler.transform(X_test))
        ).astype("float32")
        test_scores = reconstruction_errors(final_model, X_test_scaled)
        all_rows.append({"Model": model_name, "Evaluation": "Test",
                         "Features": k, "Selected_features": ", ".join(selected_names),
                         **calculate_metrics(y_test, test_scores, final_threshold)})

        print(pd.DataFrame(all_rows[-2:]).drop(columns="Selected_features").to_string(index=False))

    column_order = [
        "Model", "Evaluation", "Features", "Selected_features", "Threshold",
        "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC",
        "Cost_5", "Cost_10", "Cost_20", "TN", "FP", "FN", "TP",
        "ROC_AUC_foldmean", "ROC_AUC_foldstd", "PR_AUC_foldmean", "PR_AUC_foldstd",
    ]
    results = pd.DataFrame(all_rows).reindex(columns=column_order)
    results.to_excel(output_path, index=False)
    (MODEL_DIR / f"wyniki_autoencoder_{variant}_meta.json").write_text(json.dumps({
        "variant": variant, "hidden": hidden, "bottleneck": bottleneck,
        "percentile": percentile, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "n_splits": N_SPLITS, "random_state": RANDOM_STATE,
        "tensorflow": tf.__version__,
    }, indent=2), encoding="utf-8")
    print(f"\nZapisano wyniki do {output_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--percentile", type=float, default=99.5,
                        help="Percentyl bledu rekonstrukcji transakcji prawidlowych jako prog.")
    parser.add_argument("--bottleneck", type=int, default=8,
                        help="Rozmiar waskiego gardla (musi byc < liczby cech).")
    parser.add_argument("--features", choices=("10", "15", "30", "all"), default="all")
    args = parser.parse_args()
    counts = FEATURE_COUNTS if args.features == "all" else (int(args.features),)
    main(args.variant, args.percentile, args.bottleneck, counts)
