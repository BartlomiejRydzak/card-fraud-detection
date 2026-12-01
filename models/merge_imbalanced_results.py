"""Scala wyniki części klasycznej i neuronowej do jednego skoroszytu."""
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PARTS = (
    HERE / "wyniki_niezbalansowanie_classic.csv",
    HERE / "wyniki_niezbalansowanie_neural.csv",
)
OUTPUT = HERE / "wyniki_niezbalansowanie.xlsx"


def main():
    missing = [path.name for path in PARTS if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Brakuje wyników części: " + ", ".join(missing)
            + ". Najpierw uruchom oba skrypty częściowe."
        )

    results = pd.concat([pd.read_csv(path) for path in PARTS], ignore_index=True)
    keys = ["Model", "Evaluation", "Features"]
    metrics = [
        "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC",
        "Brier", "LogLoss", "Cost_5", "Cost_10", "Cost_20",
    ]
    baseline = results.loc[
        results["Sampling"] == "Oryginalne", keys + metrics
    ].rename(columns={metric: f"Oryginalne_{metric}" for metric in metrics})
    comparison = results.merge(baseline, on=keys, how="left")
    for metric in metrics:
        comparison[f"Delta_{metric}"] = comparison[metric] - comparison[f"Oryginalne_{metric}"]

    with pd.ExcelWriter(OUTPUT) as writer:
        results.to_excel(writer, sheet_name="Wyniki", index=False)
        comparison.to_excel(writer, sheet_name="Roznica_vs_oryginal", index=False)
    print(f"Scalono {len(results)} wierszy: {OUTPUT}")


if __name__ == "__main__":
    main()
