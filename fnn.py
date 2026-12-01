import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

dataset = pd.read_csv("creditcard.csv")

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=0,
    stratify=y,
)

feature_counts = (
    10,
    15,
    X_train.shape[1],
)

def make_select_kbest(k):
    return SelectKBest(score_func=chi2, k=k)


selection_methods = {
    "SelectKBest": make_select_kbest,
}

class KerasFNNClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, epochs=20, batch_size=32, validation_split=0.2, verbose=0):
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.verbose = verbose

    def _build_model(self, n_features_in):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(n_features_in,)),

            tf.keras.layers.Dense(80, activation="relu"),
            tf.keras.layers.Dense(80, activation="relu"),
            tf.keras.layers.Dense(20, activation="relu"),
            tf.keras.layers.Dense(20, activation="relu"),

            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])

        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        return model

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        self.model_ = self._build_model(self.n_features_in_)

        self.model_.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            verbose=self.verbose,
        )

        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        p1 = self.model_.predict(X, verbose=0).ravel()
        p0 = 1 - p1
        return np.column_stack([p0, p1])

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)

def evaluate(y_test, y_pred, y_pred_probability):
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_probability)
    pr_auc = average_precision_score(y_test, y_pred_probability)

    cost_fp = 1
    cost_5 = fp * cost_fp + fn * 5
    cost_10 = fp * cost_fp + fn * 10
    cost_20 = fp * cost_fp + fn * 20

    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cost_5": cost_5,
        "cost_10": cost_10,
        "cost_20": cost_20,
    }


# ===== DODANE: ręczna cross-walidacja, żeby uśrednić metryki ze wszystkich podziałów =====
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)

def cross_validate_pipeline(pipeline, X, y, cv, threshold=0.8):
    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_fold_train, X_fold_val = X[train_idx], X[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]

        pipeline.fit(X_fold_train, y_fold_train)

        y_fold_proba = pipeline.predict_proba(X_fold_val)[:, 1]
        y_fold_pred = (y_fold_proba >= threshold).astype(int)

        metrics = evaluate(y_fold_val, y_fold_pred, y_fold_proba)
        metrics["fold"] = fold_idx
        fold_results.append(metrics)

    return pd.DataFrame(fold_results)

cv_metric_cols = [
    "TN", "FP", "FN", "TP",
    "accuracy", "precision", "recall", "f1",
    "roc_auc", "pr_auc", "cost_5", "cost_10", "cost_20",
]
# ===== KONIEC DODANEGO BLOKU =====


results = []

for selection_name, selection_factory in selection_methods.items():
    for k in feature_counts:

        print(f"\n{'=' * 60}")
        print(f"{selection_name} - {k} FEATURES - FNN")
        print(f"{'=' * 60}")

        pipeline = Pipeline([
            ("minmax", MinMaxScaler()),
            ("selection", selection_factory(k)),
            ("scaler", StandardScaler()),
            ("classifier", KerasFNNClassifier(
                epochs=20,
                batch_size=32,
                verbose=0,
            )),
        ])

        # ===== DODANE: liczymy CV na X_train/y_train, osobno od Twojego fit/predict poniżej =====
        cv_fold_df = cross_validate_pipeline(pipeline, X_train, y_train, cv, threshold=0.8)
        cv_mean = cv_fold_df[cv_metric_cols].mean()
        cv_std = cv_fold_df[cv_metric_cols].std()

        print("\n===== ŚREDNIE Z CV (10 foldów) =====")
        for col in cv_metric_cols:
            print(f"{col:10s}: {cv_mean[col]:.4f}  (+/- {cv_std[col]:.4f})")
        # ===== KONIEC DODANEGO BLOKU =====

        pipeline.fit(X_train, y_train)

        selector = pipeline.named_steps["selection"]
        selected_features = selector.get_support(indices=True)
        print("Selected features:", selected_features)

        y_pred_probability = pipeline.predict_proba(X_test)[:, 1]

        threshold = 0.8
        y_pred = (y_pred_probability >= threshold).astype(int)

        metrics = evaluate(y_test, y_pred, y_pred_probability)

        print("\nConfusion Matrix:")
        print(f"TN: {metrics['TN']}  FP: {metrics['FP']}")
        print(f"FN: {metrics['FN']}  TP: {metrics['TP']}")

        print("\n===== METRYKI =====")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:    {metrics['pr_auc']:.4f}")

        print("\n===== KOSZT =====")
        print(f"Koszt przy FN = 5:  {metrics['cost_5']}")
        print(f"Koszt przy FN = 10: {metrics['cost_10']}")
        print(f"Koszt przy FN = 20: {metrics['cost_20']}")

        results.append({
            "selection_method": selection_name,
            "n_features": k,
            "model": "FNN",
            "selected_features": ", ".join(map(str, selected_features)),
            **{f"cv_{col}_mean": cv_mean[col] for col in cv_metric_cols},
            **{f"cv_{col}_std": cv_std[col] for col in cv_metric_cols},
            **metrics,
        })

results_df = pd.DataFrame(results)

print(f"\n{'=' * 60}")
print("PODSUMOWANIE - FNN")
print(f"{'=' * 60}")
print(results_df.to_string(index=False))

results_df.to_csv("wyniki_fnn.csv", index=False)