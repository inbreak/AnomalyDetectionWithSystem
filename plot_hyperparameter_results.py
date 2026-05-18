"""
Plot Chapter 3 hyperparameter analysis results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot hyperparameter analysis results")
    parser.add_argument("--summary_csv", default="results/hyperparameter/hyperparameter_latest_runs.csv")
    parser.add_argument("--output_dir", default="results/hyperparameter/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_csv = Path(args.summary_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not summary_csv.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_csv}")

    df = pd.read_csv(summary_csv)
    if df.empty:
        print("No hyperparameter results to plot.")
        return

    for dataset in sorted(df["dataset"].unique()):
        dataset_df = df[df["dataset"] == dataset]
        for param_name in sorted(dataset_df["param_name"].unique()):
            param_df = dataset_df[dataset_df["param_name"] == param_name].copy()
            param_df["param_value_num"] = pd.to_numeric(param_df["param_value"])
            param_df = param_df.sort_values("param_value_num")

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(param_df["param_value_num"], param_df["precision"], marker="o", label="Precision")
            ax.plot(param_df["param_value_num"], param_df["recall"], marker="s", label="Recall")
            ax.plot(param_df["param_value_num"], param_df["f1"], marker="^", label="F1")
            ax.set_title(f"{dataset} - {param_name}")
            ax.set_xlabel(param_name)
            ax.set_ylabel("Metric")
            ax.grid(True, alpha=0.3)
            ax.legend()

            output_path = output_dir / f"{dataset.lower()}_{param_name}.png"
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
