
import pandas as pd

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectKBest, chi2

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from sklearn.model_selection import (
    train_test_split,
    cross_val_predict,
    StratifiedKFold,
)

from sklearn.pipeline import Pipeline

dataset = pd.read_csv("../creditcard.csv")

X = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1].astype(int)

feature_names = X.columns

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

threshold = 0.8

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=0,
)

models = {
    "LogisticRegression": LogisticRegression(
        random_state=0,
        max_iter=1000,
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=10,
        criterion="entropy",
        random_state=0,
    ),

    "XGBoost": XGBClassifier(
        random_state=0,
        eval_metric="logloss",
    ),

    "KNN": KNeighborsClassifier(),
}

def calculate_metrics(y_true, y_proba, threshold):

    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true, y_proba
        ),

        "PR_AUC": average_precision_score(
            y_true, y_proba
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

def create_pipeline(classifier, k):

    return Pipeline([
        ("minmax", MinMaxScaler()),

        ("select", SelectKBest(
            score_func=chi2,
            k=k,
        )),

        ("standard", StandardScaler()),

        ("classifier", classifier),
    ])

def evaluate_model(
    model_name,
    classifier,
    k,
    X_train,
    y_train,
    X_test,
    y_test,
    cv,
    threshold,
):

    pipeline = create_pipeline(
        classifier=classifier,
        k=k,
    )
    
    y_proba_cv = cross_val_predict(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    cv_metrics = calculate_metrics(
        y_true=y_train,
        y_proba=y_proba_cv,
        threshold=threshold,
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    selector = pipeline.named_steps["select"]

    selected_features = ", ".join(
        feature_names[
            selector.get_support()
        ].tolist()
    )

    y_proba_test = pipeline.predict_proba(
        X_test
    )[:, 1]

    test_metrics = calculate_metrics(
        y_true=y_test,
        y_proba=y_proba_test,
        threshold=threshold,
    )

    common_info = {
        "Model": model_name,
        "Features": k,
        "Selected_features": selected_features,
    }

    cv_row = {
        **common_info,
        "Evaluation": "Cross-validation OOF",
        **cv_metrics,
    }

    test_row = {
        **common_info,
        "Evaluation": "Test",
        **test_metrics,
    }

    return cv_row, test_row

results = []

for model_name, classifier in models.items():

    print(f"\nMODEL: {model_name}")

    for k in feature_counts:

        print(f"\nLiczba cech: {k}")

        cv_row, test_row = evaluate_model(
            model_name=model_name,
            classifier=classifier,
            k=k,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv=cv,
            threshold=threshold,
        )

        results.append(cv_row)
        results.append(test_row)

        print("\nCross-validation OOF:")
        print(pd.Series(cv_row).to_string())

        print("\nTest:")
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
    "ROC_AUC",
    "PR_AUC",
    "TN",
    "FP",
    "FN",
    "TP",
]

results_df = pd.DataFrame(
    results,
    columns=column_order,
)

results_df.to_excel(
    "wyniki_modeli.xlsx",
    index=False,
)

print("\nWyniki zapisano do wyniki_modeli.xlsx")
