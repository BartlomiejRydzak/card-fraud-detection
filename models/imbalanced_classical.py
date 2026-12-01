"""Uruchamia część eksperymentu dla modeli klasycznych."""
import argparse

from imbalanced_comparison import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=("10", "15", "30", "all"), default="15")
    args = parser.parse_args()
    main("classic", feature_option=args.features)
