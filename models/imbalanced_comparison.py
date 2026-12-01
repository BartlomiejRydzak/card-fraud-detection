"""Porownanie metod radzenia sobie z niezbalansowanymi klasami.

Resampling odbywa sie wylacznie na czesci treningowej kazdego foldu. Wyniki
zawieraja wariant bazowy, SMOTE, ADASYN oraz undersampling przed i po korekcie
prawdopodobienstwa Dal Pozzolo et al. (2015).

Zmiany wzgledem poprzedniej wersji (review):
  * Modele dotychczasowe (LogisticRegression, RandomForest z 10 drzewami, XGBoost,
    KNN, FNN, FNN_Wiekszy, 1D-CNN, 1D-CNN_Wiekszy) sa BEZ ZMIAN - wyniki mozna
    porownywac z poprzednimi. Dodano nowe warianty:
      - klasyczne "_Wiekszy": LogisticRegression_Wiekszy (cechy wielomianowe
        stopnia 2), RandomForest_Wiekszy (500 drzew - 10 drzew daje tylko 11
        wartosci prawdopodobienstwa, zgrubne AUC i prog 0,8 = "8 z 10 drzew"),
        XGBoost_Wiekszy (600 drzew, glebokosc 8, learning rate 0,05, subsampling),
        KNN_Wiekszy (k = 25, wagi odleglosciowe);
      - sieci "_ES_Wagi" (FNN_ES_Wagi, FNN_Wiekszy_ES_Wagi, 1D-CNN_ES_Wagi,
        1D-CNN_Wiekszy_ES_Wagi): early stopping (do 100 epok, monitor val PR-AUC,
        cierpliwosc 5, przywracanie najlepszych wag) oraz wagi klas.
        Walidacja do early stopping to stratyfikowane 10% czesci treningowej
        foldu wydzielone PRZED balansowaniem (keras validation_split bralby
        koniec zbioru, czyli po SMOTE same syntetyczne oszustwa).
        Wagi klas ("balanced") tylko dla wariantu "Oryginalne" - po SMOTE/ADASYN/
        undersamplingu klasy sa juz 1:1. Wagi przesuwaja prior tak jak
        undersampling (beta = w_neg / w_pos), dlatego dla tego wariantu zapisywane
        sa trzy warianty progu (surowy 0,8, skorygowany, korekta Dal Pozzolo),
        z etykieta "Oryginalne_wagi_...".
  * ROC-AUC / PR-AUC dla CV liczone takze per fold (srednia i odchylenie).
    AUC z polaczonych predykcji OOF miesza skale prawdopodobienstw z roznych
    modeli (foldow) i bywa zanizone (np. XGBoost OOF ROC-AUC 0,75).
  * Opcje --drop-duplicates i --drop-time (domyslnie wylaczone) do kontroli
    wycieku przez duplikaty transakcji i cechy Time.
  * Zapis metadanych uruchomienia (parametry, wersje pakietow) do pliku JSON.
  * Brakujace kolumny w starym checkpointcie nie przerywaja zapisu.

Uruchomienie z dowolnego katalogu: python models/imbalanced_comparison.py
Wymagane dodatkowe pakiety: imbalanced-learn, xgboost, openpyxl.
"""

from pathlib import Path
import argparse
import json
import platform

import numpy as np
import pandas as pd
import tensorflow as tf
from scikeras.wrappers import KerasClassifier

import imblearn
import sklearn
import xgboost
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "creditcard.csv"
OUTPUT_DIR = Path(__file__).resolve().parent

RANDOM_STATE = 0
TEST_SIZE = 0.25
N_SPLITS = 10
FEATURE_COUNTS = (10, 15, 30)
THRESHOLD = 0.8
SAMPLERS = ("Oryginalne", "SMOTE", "ADASYN", "Undersampling")
RF_TREES = 10            # wersja dotychczasowa (do porownan)
RF_TREES_LARGE = 500     # RandomForest_Wiekszy
IMPROVED_SUFFIX = "_ES_Wagi"
ES_MAX_EPOCHS = 100
ES_PATIENCE = 5
ES_VAL_FRACTION = 0.10
CLASSIC_BASE = ("LogisticRegression", "RandomForest", "XGBoost", "KNN")
CLASSIC_LARGE = (
    "LogisticRegression_Wiekszy", "RandomForest_Wiekszy",
    "XGBoost_Wiekszy", "KNN_Wiekszy",
)
NEURAL_BASE = ("FNN", "FNN_Wiekszy", "1D-CNN", "1D-CNN_Wiekszy")
NEURAL_ES = (
    "FNN_ES_Wagi", "FNN_Wiekszy_ES_Wagi",
    "1D-CNN_ES_Wagi", "1D-CNN_Wiekszy_ES_Wagi",
)
CLASSIC_MODELS = CLASSIC_BASE + CLASSIC_LARGE
NEURAL_MODELS = NEURAL_BASE + NEURAL_ES
# Wybor grup modeli przez --part
PARTS = {
    "classic": CLASSIC_BASE,            # dotychczasowe klasyczne
    "classic_wiekszy": CLASSIC_LARGE,   # klasyczne "_Wiekszy"
    "neural": NEURAL_BASE,              # dotychczasowe sieci
    "neural_es_wagi": NEURAL_ES,        # sieci z early stopping i wagami klas
    "all": CLASSIC_MODELS + NEURAL_MODELS,
}
FOLD_AUC_COLUMNS = ("ROC_AUC_foldmean", "ROC_AUC_foldstd",
                    "PR_AUC_foldmean", "PR_AUC_foldstd")


def make_classifier(model_name):
    """Zwraca świeżą instancję modelu dla każdego foldu."""
    if model_name in NEURAL_MODELS:
        improved = model_name.endswith(IMPROVED_SUFFIX)
        arch = model_name[:-len(IMPROVED_SUFFIX)] if improved else model_name
        extra_metrics = (
            [tf.keras.metrics.AUC(curve="PR", name="pr_auc")] if improved else []
        )
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_STATE)

        def build_fnn(meta):
            input_dim = meta["n_features_in_"]
            if arch == "FNN":
                layers = [
                    tf.keras.layers.Dense(80, activation="relu"),
                    tf.keras.layers.Dense(80, activation="relu"),
                    tf.keras.layers.Dense(20, activation="relu"),
                    tf.keras.layers.Dense(20, activation="relu"),
                ]
            else:
                layers = [
                    tf.keras.layers.Dense(256, activation="relu"),
                    tf.keras.layers.BatchNormalization(),
                    tf.keras.layers.Dropout(0.30),
                    tf.keras.layers.Dense(128, activation="relu"),
                    tf.keras.layers.BatchNormalization(),
                    tf.keras.layers.Dropout(0.25),
                    tf.keras.layers.Dense(64, activation="relu"),
                    tf.keras.layers.Dense(32, activation="relu"),
                ]
            model = tf.keras.Sequential([
                tf.keras.Input(shape=(input_dim,)),
                *layers,
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ])
            model.compile(optimizer="adam", loss="binary_crossentropy",
                          metrics=extra_metrics)
            return model

        def build_cnn(meta):
            input_dim = meta["n_features_in_"]
            if arch == "1D-CNN":
                filters = (32, 64)
                dense_widths = (32,)
                dropout = 0.0
            else:
                filters = (128, 128, 256)
                dense_widths = (128, 64)
                dropout = 0.30

            layers = [
                tf.keras.Input(shape=(input_dim,)),
                tf.keras.layers.Reshape((input_dim, 1)),
            ]
            for n_filters in filters:
                layers.append(tf.keras.layers.Conv1D(
                    filters=n_filters,
                    kernel_size=3,
                    padding="same",
                    activation="relu",
                ))
            layers.append(tf.keras.layers.GlobalMaxPooling1D())
            for index, width in enumerate(dense_widths):
                layers.append(tf.keras.layers.Dense(width, activation="relu"))
                if dropout and index == 0:
                    layers.append(tf.keras.layers.Dropout(dropout))
            layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
            model = tf.keras.Sequential(layers)
            model.compile(optimizer="adam", loss="binary_crossentropy",
                          metrics=extra_metrics)
            return model

        build_fn = build_cnn if arch.startswith("1D-CNN") else build_fnn
        if improved:
            return KerasClassifier(
                model=build_fn,
                epochs=ES_MAX_EPOCHS,
                batch_size=256,
                verbose=0,
                random_state=RANDOM_STATE,
                callbacks=[tf.keras.callbacks.EarlyStopping(
                    monitor="val_pr_auc", mode="max", patience=ES_PATIENCE,
                    restore_best_weights=True,
                )],
            )
        return KerasClassifier(
            model=build_fn,
            epochs=30,
            batch_size=256,
            verbose=0,
            random_state=RANDOM_STATE,
        )

    models = {
        "LogisticRegression": lambda: LogisticRegression(
            random_state=RANDOM_STATE, max_iter=1000
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=RF_TREES, criterion="entropy",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost": lambda: XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1,
        ),
        "KNN": lambda: KNeighborsClassifier(),
        # Wersje "wieksze" (wieksza pojemnosc modelu).
        "LogisticRegression_Wiekszy": lambda: make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LogisticRegression(random_state=RANDOM_STATE, max_iter=2000),
        ),
        "RandomForest_Wiekszy": lambda: RandomForestClassifier(
            n_estimators=RF_TREES_LARGE, criterion="entropy",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost_Wiekszy": lambda: XGBClassifier(
            n_estimators=600, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1,
        ),
        "KNN_Wiekszy": lambda: KNeighborsClassifier(
            n_neighbors=25, weights="distance", n_jobs=-1,
        ),
    }
    return models[model_name]()


def make_sampler(method):
    if method == "SMOTE":
        return SMOTE(sampling_strategy=1.0, random_state=RANDOM_STATE)
    if method == "ADASYN":
        return ADASYN(sampling_strategy=1.0, random_state=RANDOM_STATE)
    if method == "Undersampling":
        return RandomUnderSampler(
            sampling_strategy=1.0, random_state=RANDOM_STATE
        )
    return None


def correct_undersampled_probability(p_sampled, beta):
    """Korekta Dal Pozzolo: p = beta*ps / (1-ps + beta*ps).

    beta to odsetek klasy negatywnej zachowany przez undersampling,
    n_neg_po / n_neg_przed. Korekta przywraca prior populacji oryginalnej.
    """
    p_sampled = np.clip(np.asarray(p_sampled, dtype=float), 1e-12, 1 - 1e-12)
    return (beta * p_sampled) / (1.0 - p_sampled + beta * p_sampled)


def calculate_metrics(y_true, probabilities, threshold):
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    threshold_values = np.asarray(threshold, dtype=float)
    predictions = (probabilities >= threshold_values).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "Threshold": float(np.mean(threshold_values)),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(y_true, probabilities),
        "Brier": brier_score_loss(y_true, probabilities),
        "LogLoss": log_loss(y_true, probabilities, labels=[0, 1]),
        "Cost_5": int(fp + 5 * fn),
        "Cost_10": int(fp + 10 * fn),
        "Cost_20": int(fp + 20 * fn),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def prepare_fold(X_fit, y_fit, X_eval, k):
    """Fit preprocessing on the original fold, before its resampling."""
    minmax = MinMaxScaler()
    X_fit_minmax = minmax.fit_transform(X_fit)
    X_eval_minmax = minmax.transform(X_eval)

    selector = SelectKBest(score_func=chi2, k=k)
    X_fit_selected = selector.fit_transform(X_fit_minmax, y_fit)
    X_eval_selected = selector.transform(X_eval_minmax)

    scaler = StandardScaler()
    X_fit_processed = scaler.fit_transform(X_fit_selected)
    X_eval_processed = scaler.transform(X_eval_selected)
    return X_fit_processed, X_eval_processed, selector


def shift_prefix(method, model_name):
    """Prefiks etykiet dla wariantow z przesunieciem priora (korekta Dal Pozzolo).

    Undersampling zmienia prior przez usuniecie klasy negatywnej; wagi klas
    (tylko sieci *_ES_Wagi na danych oryginalnych) przesuwaja go rownowaznie.
    """
    if method == "Undersampling":
        return "Undersampling"
    if method == "Oryginalne" and model_name.endswith(IMPROVED_SUFFIX):
        return "Oryginalne_wagi"
    return None


def variant_labels(method, model_name):
    prefix = shift_prefix(method, model_name)
    if prefix is None:
        return [method]
    return [f"{prefix}_surowy_prog_0_8", f"{prefix}_surowy_prog_skorygowany",
            f"{prefix}_korekta_Dal_Pozzolo"]


def fit_predict(X_fit, y_fit, X_eval, method, model_name):
    """Resample only X_fit/y_fit, then fit and return probabilities and beta.

    Dla sieci *_ES_Wagi: walidacja do early stoppingu jest wydzielana ze
    stratyfikacja z czesci treningowej PRZED balansowaniem; wagi klas tylko
    dla danych oryginalnych (beta = w_neg / w_pos).
    """
    improved = model_name.endswith(IMPROVED_SUFFIX)
    fit_kwargs = {}
    if improved:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_fit, np.asarray(y_fit), test_size=ES_VAL_FRACTION,
            stratify=y_fit, random_state=RANDOM_STATE,
        )
        fit_kwargs["validation_data"] = (X_val, y_val)

    sampler = make_sampler(method)
    if sampler is None:
        X_resampled, y_resampled = X_fit, y_fit
        beta = 1.0
        if improved:
            y_arr = np.asarray(y_resampled)
            n = len(y_arr)
            w_pos = n / (2.0 * np.sum(y_arr == 1))
            w_neg = n / (2.0 * np.sum(y_arr == 0))
            fit_kwargs["sample_weight"] = np.where(y_arr == 1, w_pos, w_neg)
            beta = w_neg / w_pos
    else:
        X_resampled, y_resampled = sampler.fit_resample(X_fit, y_fit)
        negative_before = int(np.sum(np.asarray(y_fit) == 0))
        negative_after = int(np.sum(np.asarray(y_resampled) == 0))
        beta = negative_after / negative_before

    classifier = make_classifier(model_name)
    classifier.fit(X_resampled, y_resampled, **fit_kwargs)
    probabilities = classifier.predict_proba(X_eval)[:, 1]
    return probabilities, beta, int(len(y_resampled))


def add_result_rows(rows, y_true, probabilities, method, model_name, k,
                    evaluation, selected_features, beta, train_size):
    beta_values = np.asarray(beta, dtype=float)
    beta_summary = float(np.mean(beta_values))
    prefix = shift_prefix(method, model_name)
    if prefix:
        corrected = correct_undersampled_probability(probabilities, beta)
        # Threshold transformation from Dal Pozzolo et al. (2015): the raw
        # sampled posterior uses the threshold equivalent to THRESHOLD after
        # correcting its prior shift.
        raw_threshold = THRESHOLD / (
            beta_values * (1.0 - THRESHOLD) + THRESHOLD
        )
        variants = (
            # Uncorrected posterior at the same operational threshold. This
            # shows the classification impact of prior-probability distortion.
            (f"{prefix}_surowy_prog_0_8", probabilities, THRESHOLD),
            # This row is decision-equivalent to corrected probabilities at
            # THRESHOLD, so confusion-matrix metrics should match by design.
            (f"{prefix}_surowy_prog_skorygowany", probabilities, raw_threshold),
            (f"{prefix}_korekta_Dal_Pozzolo", corrected, THRESHOLD),
        )
    else:
        variants = ((method, probabilities, THRESHOLD),)

    for method_label, values, variant_threshold in variants:
        rows.append({
            "Model": model_name,
            "Evaluation": evaluation,
            "Features": k,
            "Sampling": method_label,
            "Selected_features": ", ".join(map(str, selected_features)),
            "Undersampling_beta": beta_summary if prefix else np.nan,
            "Resampled_train_size": train_size,
            **calculate_metrics(y_true, values, variant_threshold),
        })


def package_versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
        "tensorflow": tf.__version__,
    }


def main(part="all", selected_model=None, selected_sampling=None,
         feature_option="15", drop_duplicates=False, drop_time=False):
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Nie znaleziono zbioru danych: {DATASET_PATH}")

    dataset = pd.read_csv(DATASET_PATH)
    if drop_duplicates:
        before = len(dataset)
        dataset = dataset.drop_duplicates().reset_index(drop=True)
        print(f"Usunieto duplikaty: {before - len(dataset)} wierszy")
    X = dataset.iloc[:, :-1].astype("float32")
    y = dataset.iloc[:, -1].astype(int)
    if drop_time and "Time" in X.columns:
        X = X.drop(columns=["Time"])
    feature_names = X.columns

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    if feature_option == "all":
        requested_features = FEATURE_COUNTS
    else:
        requested_features = (int(feature_option),)
    valid_feature_counts = tuple(
        k for k in requested_features if 1 <= k <= X_train.shape[1]
    )
    if not valid_feature_counts:
        raise ValueError(f"Brak prawidlowych wartosci cech: {feature_option}")
    model_names = PARTS[part]
    if selected_model is not None:
        if selected_model not in model_names:
            raise ValueError(f"Model {selected_model!r} nie jest dostepny dla czesci {part}.")
        model_names = (selected_model,)
    selected_methods = SAMPLERS
    if selected_sampling is not None:
        if selected_sampling not in SAMPLERS:
            raise ValueError(f"Nieznana metoda balansowania: {selected_sampling!r}.")
        selected_methods = (selected_sampling,)
    feature_suffix = "all" if feature_option == "all" else str(feature_option)
    # Warianty danych (dedup / bez Time) maja osobne pliki, by nie mieszac wynikow.
    tag = ("_dedup" if drop_duplicates else "") + ("_bezTime" if drop_time else "")
    checkpoint_path = OUTPUT_DIR / f"wyniki_niezbalansowanie_{part}_{feature_suffix}{tag}_checkpoint.csv"
    output_csv_path = OUTPUT_DIR / f"wyniki_niezbalansowanie_{part}{tag}.csv"
    rows = pd.read_csv(checkpoint_path).to_dict("records") if checkpoint_path.exists() else []

    meta_path = OUTPUT_DIR / f"wyniki_niezbalansowanie_{part}{tag}_meta.json"
    meta_path.write_text(json.dumps({
        "part": part, "model": selected_model, "sampling": selected_sampling,
        "features": feature_option, "drop_duplicates": drop_duplicates,
        "drop_time": drop_time, "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE, "n_splits": N_SPLITS, "threshold": THRESHOLD,
        "rf_trees": RF_TREES, "rf_trees_large": RF_TREES_LARGE,
        "es_max_epochs": ES_MAX_EPOCHS, "es_patience": ES_PATIENCE, "n_rows": int(len(dataset)),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "versions": package_versions(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    for model_name in model_names:
        for k in valid_feature_counts:
            print(f"\n{model_name} | cechy={k}")
            for method in selected_methods:
                prefix = shift_prefix(method, model_name)
                labels = variant_labels(method, model_name)
                previous = pd.DataFrame(rows)
                if not previous.empty:
                    cleanup_labels = labels + (["Undersampling_surowy"] if prefix == "Undersampling" else [])
                    target_mask = (
                        (previous["Model"] == model_name)
                        & (previous["Features"] == k)
                        & previous["Sampling"].isin(cleanup_labels)
                    )
                    current = previous[target_mask]
                    complete = all(
                        len(current[current["Evaluation"] == evaluation]) == len(labels)
                        for evaluation in ("Test", "Cross-validation OOF")
                    )
                    # Wiersze ze starego checkpointu bez kolumn AUC per fold
                    # sa przeliczane, zeby nowe kolumny nie byly puste.
                    has_fold_auc = (
                        "ROC_AUC_foldmean" in current.columns
                        and current.loc[current["Evaluation"] == "Cross-validation OOF",
                                        "ROC_AUC_foldmean"].notna().all()
                    )
                    if complete and has_fold_auc:
                        print(f"  Pomijam ukończone: {method}")
                        continue
                    # Invalidate legacy or partial rows for this combination;
                    # otherwise old checkpoint entries would be duplicated.
                    rows = previous[~target_mask].to_dict("records")
                method_rows = []
                oof_raw = np.zeros(len(X_train), dtype=float)
                oof_corrected = np.zeros(len(X_train), dtype=float)
                fold_betas = np.ones(len(X_train), dtype=float)
                fold_roc, fold_pr = [], []

                for fold, (fit_idx, eval_idx) in enumerate(cv.split(X_train, y_train), start=1):
                    X_fit = X_train.iloc[fit_idx]
                    y_fit = y_train.iloc[fit_idx]
                    X_eval = X_train.iloc[eval_idx]
                    y_eval = y_train.iloc[eval_idx]

                    X_fit_ready, X_eval_ready, selector = prepare_fold(
                        X_fit, y_fit, X_eval, k
                    )
                    probabilities, beta, _ = fit_predict(
                        X_fit_ready, y_fit.to_numpy(), X_eval_ready,
                        method, model_name
                    )
                    oof_raw[eval_idx] = probabilities
                    fold_betas[eval_idx] = beta
                    # AUC liczone w obrebie foldu (jeden model => jedna skala
                    # prawdopodobienstw). Korekta Dal Pozzolo jest monotoniczna
                    # w obrebie foldu, wiec nie zmienia AUC.
                    fold_roc.append(roc_auc_score(y_eval, probabilities))
                    fold_pr.append(average_precision_score(y_eval, probabilities))
                    if prefix:
                        oof_corrected[eval_idx] = correct_undersampled_probability(
                            probabilities, beta
                        )

                # CV metrics are computed from out-of-fold predictions only.
                # Each fold's correction uses that fold's actual retention beta.
                if prefix:
                    add_result_rows(
                        method_rows, y_train, oof_raw, method, model_name, k,
                        "Cross-validation OOF", (), fold_betas, np.nan,
                    )
                    # Replace the pooled-beta correction row with fold-wise correction.
                    corrected_cv_metrics = calculate_metrics(
                        y_train, oof_corrected, THRESHOLD
                    )
                    method_rows[-1].update(corrected_cv_metrics)
                    method_rows[-1]["Undersampling_beta"] = float(np.mean(fold_betas))
                else:
                    add_result_rows(
                        method_rows, y_train, oof_raw, method, model_name, k,
                        "Cross-validation OOF", (), 1.0, np.nan,
                    )
                fold_auc_stats = {
                    "ROC_AUC_foldmean": float(np.mean(fold_roc)),
                    "ROC_AUC_foldstd": float(np.std(fold_roc, ddof=1)),
                    "PR_AUC_foldmean": float(np.mean(fold_pr)),
                    "PR_AUC_foldstd": float(np.std(fold_pr, ddof=1)),
                }
                for row in method_rows:
                    row.update(fold_auc_stats)

                X_train_ready, X_test_ready, final_selector = prepare_fold(
                    X_train, y_train, X_test, k
                )
                test_raw, beta, resampled_size = fit_predict(
                    X_train_ready, y_train.to_numpy(), X_test_ready,
                    method, model_name
                )
                selected_features = feature_names[
                    final_selector.get_support()
                ].tolist()
                add_result_rows(
                    method_rows, y_test, test_raw, method, model_name, k,
                    "Test", selected_features, beta, resampled_size,
                )
                if prefix:
                    method_rows[-1].update(calculate_metrics(
                        y_test, correct_undersampled_probability(test_raw, beta), THRESHOLD
                    ))

                rows.extend(method_rows)
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
                # Public result CSV is rewritten from the selected feature run;
                # checkpoint remains separate so one-combination commands accumulate.
                pd.DataFrame(rows).to_csv(output_csv_path, index=False)
                print(f"  Zapisano checkpoint: {checkpoint_path.name}")

                print(f"  {method}: OOF PR-AUC (pooled)={average_precision_score(y_train, oof_raw):.4f}"
                      f" | PR-AUC per fold={fold_auc_stats['PR_AUC_foldmean']:.4f}"
                      f" ± {fold_auc_stats['PR_AUC_foldstd']:.4f}")

    results = pd.DataFrame(rows)
    column_order = [
        "Model", "Evaluation", "Features", "Sampling", "Selected_features",
        "Undersampling_beta", "Resampled_train_size", "Threshold", "Accuracy",
        "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Brier", "LogLoss",
        "Cost_5", "Cost_10", "Cost_20", "TN", "FP", "FN", "TP",
        *FOLD_AUC_COLUMNS,
    ]
    results = results.reindex(columns=column_order)

    comparison_keys = ["Model", "Evaluation", "Features"]
    comparison_metrics = [
        "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC",
        "Brier", "LogLoss", "Cost_5", "Cost_10", "Cost_20",
    ]
    baseline = results.loc[
        results["Sampling"] == "Oryginalne",
        comparison_keys + comparison_metrics,
    ].rename(columns={metric: f"Oryginalne_{metric}" for metric in comparison_metrics})
    comparison = results.merge(baseline, on=comparison_keys, how="left")
    for metric in comparison_metrics:
        comparison[f"Delta_{metric}"] = (
            comparison[metric] - comparison[f"Oryginalne_{metric}"]
        )

    output_path = OUTPUT_DIR / f"wyniki_niezbalansowanie_{part}{tag}.xlsx"
    with pd.ExcelWriter(output_path) as writer:
        results.to_excel(writer, sheet_name="Wyniki", index=False)
        comparison.to_excel(writer, sheet_name="Roznica_vs_oryginal", index=False)
    print(f"\nZapisano porownanie do: {output_path}")
    print(results[results["Evaluation"] == "Test"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(PARTS), default="all",
                        help="Grupa modeli: classic, classic_wiekszy, neural, "
                             "neural_es_wagi lub all.")
    parser.add_argument("--model", choices=CLASSIC_MODELS + NEURAL_MODELS)
    parser.add_argument("--sampling", choices=SAMPLERS)
    parser.add_argument(
        "--features", choices=("10", "15", "30", "all"), default="15",
        help="Liczba wybieranych cech (domyslnie 15) albo wszystkie: 10, 15 i 30.",
    )
    parser.add_argument("--drop-duplicates", action="store_true",
                        help="Usun duplikaty wierszy przed podzialem train/test.")
    parser.add_argument("--drop-time", action="store_true",
                        help="Wylacz cechę Time z zestawu cech.")
    args = parser.parse_args()
    main(args.part, args.model, args.sampling, args.features,
         args.drop_duplicates, args.drop_time)
