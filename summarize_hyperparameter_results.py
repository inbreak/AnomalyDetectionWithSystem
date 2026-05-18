"""
Summarize Chapter 3 hyperparameter analysis outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize hyperparameter analysis results")
    parser.add_argument("--results_dir", default="results/hyperparameter")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "hyperparameter_summary.csv"
    best_json = results_dir / "best_hyperparameters.json"
    latest_csv = results_dir / "hyperparameter_latest_runs.csv"

    rows = []
    for result_json in results_dir.rglob("training_results.json"):
        with open(result_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        row = {
            "param_name": data.get("param_name", ""),
            "param_value": data.get("param_value", ""),
            "dataset": data.get("dataset", ""),
            "seed": data.get("train_seed", ""),
            "epoch": data.get("total_epochs", data.get("epoch", 0)),
            "precision": data.get("test_metrics", {}).get("precision", data.get("precision", 0.0)),
            "recall": data.get("test_metrics", {}).get("recall", data.get("recall", 0.0)),
            "f1": data.get("test_metrics", {}).get("f1", data.get("f1", 0.0)),
            "train_time": data.get("training_time", data.get("train_time", 0.0)),
            "status": data.get("status", "unknown"),
            "result_path": str(result_json),
            "error_message": data.get("error_message", ""),
            "_mtime": result_json.stat().st_mtime,
        }
        rows.append(row)

    rows.sort(key=lambda x: (x["dataset"], x["param_name"], str(x["param_value"]), x["_mtime"]))
    headers = [
        "param_name",
        "param_value",
        "dataset",
        "seed",
        "epoch",
        "precision",
        "recall",
        "f1",
        "train_time",
        "status",
        "result_path",
        "error_message",
    ]
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in headers})

    df = pd.DataFrame(rows)
    best_payload = {}
    if not df.empty:
        latest_df = (
            df.sort_values(["dataset", "param_name", "_mtime"])
            .groupby(["dataset", "param_name", "param_value"], as_index=False)
            .tail(1)
            .drop(columns=["_mtime"])
            .sort_values(["dataset", "param_name", "param_value"])
        )
        latest_df.to_csv(latest_csv, index=False, encoding="utf-8")

        success_df = latest_df[latest_df["status"] == "success"].copy()
        for dataset in sorted(success_df["dataset"].unique()):
            dataset_df = success_df[success_df["dataset"] == dataset]
            best_payload[dataset] = {}
            for param_name in sorted(dataset_df["param_name"].unique()):
                param_df = dataset_df[dataset_df["param_name"] == param_name].sort_values("f1", ascending=False)
                if len(param_df) == 0:
                    continue
                top_row = param_df.iloc[0]
                best_payload[dataset][param_name] = {
                    "param_value": top_row["param_value"],
                    "precision": float(top_row["precision"]),
                    "recall": float(top_row["recall"]),
                    "f1": float(top_row["f1"]),
                    "result_path": top_row["result_path"],
                }

    with open(best_json, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2, ensure_ascii=False)

    print(f"Summary written to {summary_csv}")
    if latest_csv.exists():
        print(f"Latest-run summary written to {latest_csv}")
    print(f"Best hyperparameters written to {best_json}")


if __name__ == "__main__":
    main()
