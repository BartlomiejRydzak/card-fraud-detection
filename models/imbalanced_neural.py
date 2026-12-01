"""Uruchamia część eksperymentu dla sieci neuronowych."""
import argparse

from imbalanced_comparison import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("FNN", "FNN_Wiekszy", "1D-CNN", "1D-CNN_Wiekszy"))
    parser.add_argument("--sampling", choices=("Oryginalne", "SMOTE", "ADASYN", "Undersampling"))
    parser.add_argument("--features", choices=("10", "15", "30", "all"), default="15")
    args = parser.parse_args()
    main("neural", args.model, args.sampling, args.features)
