"""
Summarize missing-data experiment outputs into thesis-friendly aggregate files.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize missing-data experiment results")
    parser.add_argument("--results_dir", default="results/missing_experiments")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "missing_experiment_summary.csv"
    table35_long_csv = results_dir / "table3_5_long_format.csv"
    table35_latest_csv = results_dir / "table3_5_latest_runs.csv"
    table35_mean_csv = results_dir / "table3_5_mean_runs.csv"
    table35_markdown = results_dir / "table3_5_summary.md"
    metric_pivot_paths = {
        "precision": results_dir / "table3_5_precision_pivot.csv",
        "recall": results_dir / "table3_5_recall_pivot.csv",
        "f1": results_dir / "table3_5_f1_pivot.csv",
    }

    rows = []
    for result_json in results_dir.rglob("training_results.json"):
        with open(result_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "test_metrics" in data:
            row = {
                "model": data.get("model", ""),
                "dataset": data.get("dataset", ""),
                "missing_type": data.get("missing_type", ""),
                "missing_rate": data.get("missing_rate", 0.0),
                "missing_seed": data.get("missing_seed", ""),
                "train_seed": data.get("train_seed", ""),
                "epoch": data.get("total_epochs", 0),
                "precision": data.get("test_metrics", {}).get("precision", 0.0),
                "recall": data.get("test_metrics", {}).get("recall", 0.0),
                "f1": data.get("test_metrics", {}).get("f1", 0.0),
                "train_time": data.get("training_time", 0.0),
                "status": data.get("status", "success"),
                "result_path": str(result_json),
                "error_message": "",
                "_mtime": result_json.stat().st_mtime,
            }
        else:
            row = {
                "model": data.get("model", ""),
                "dataset": data.get("dataset", ""),
                "missing_type": data.get("missing_type", ""),
                "missing_rate": data.get("missing_rate", 0.0),
                "missing_seed": data.get("missing_seed", ""),
                "train_seed": data.get("train_seed", ""),
                "epoch": data.get("epoch", 0),
                "precision": data.get("precision", 0.0),
                "recall": data.get("recall", 0.0),
                "f1": data.get("f1", 0.0),
                "train_time": data.get("train_time", 0.0),
                "status": data.get("status", "unknown"),
                "result_path": data.get("result_path", str(result_json)),
                "error_message": data.get("error_message", ""),
                "_mtime": result_json.stat().st_mtime,
            }
        rows.append(row)

    rows.sort(key=lambda x: (x.get("model", ""), x.get("dataset", ""), float(x.get("missing_rate", 0.0))))

    headers = [
        "model",
        "dataset",
        "missing_type",
        "missing_rate",
        "missing_seed",
        "train_seed",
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
    if not df.empty:
        df["missing_rate_percent"] = (df["missing_rate"].astype(float) * 100).astype(int)
        long_df = df[
            [
                "dataset",
                "missing_rate_percent",
                "model",
                "precision",
                "recall",
                "f1",
                "status",
                "result_path",
                "error_message",
                "_mtime",
            ]
        ].sort_values(["dataset", "missing_rate_percent", "model", "_mtime"])
        long_df.to_csv(table35_long_csv, index=False, encoding="utf-8")

        success_df = df[df["status"] == "success"].copy()
        if not success_df.empty:
            latest_df = (
                long_df.sort_values(["dataset", "missing_rate_percent", "model", "_mtime"])
                .groupby(["dataset", "missing_rate_percent", "model"], as_index=False)
                .tail(1)
                .drop(columns=["_mtime"])
                .sort_values(["dataset", "missing_rate_percent", "model"])
            )
            latest_df.to_csv(table35_latest_csv, index=False, encoding="utf-8")

            mean_df = (
                success_df.groupby(["dataset", "missing_rate_percent", "model"], as_index=False)
                .agg(
                    precision=("precision", "mean"),
                    recall=("recall", "mean"),
                    f1=("f1", "mean"),
                    runs=("model", "count"),
                )
                .sort_values(["dataset", "missing_rate_percent", "model"])
            )
            mean_df.to_csv(table35_mean_csv, index=False, encoding="utf-8")

            success_df["dataset_rate"] = success_df.apply(
                lambda row: f"{row['dataset']}-{int(float(row['missing_rate']) * 100)}%", axis=1
            )
            latest_success_df = (
                success_df.sort_values(["dataset", "missing_rate_percent", "model", "_mtime"])
                .groupby(["dataset", "missing_rate_percent", "model"], as_index=False)
                .tail(1)
                .copy()
            )
            latest_success_df["dataset_rate"] = latest_success_df.apply(
                lambda row: f"{row['dataset']}-{int(float(row['missing_rate']) * 100)}%", axis=1
            )
            for metric, path in metric_pivot_paths.items():
                pivot_df = latest_success_df.pivot_table(
                    index="dataset_rate",
                    columns="model",
                    values=metric,
                    aggfunc="first",
                ).sort_index()
                pivot_df.to_csv(path, encoding="utf-8")

            markdown_lines = [
                "# Table 3.5 style summary",
                "",
                "| Dataset | Missing Rate | Model | Precision | Recall | F1 | Status |",
                "|---|---:|---|---:|---:|---:|---|",
            ]
            for _, row in latest_df.iterrows():
                markdown_lines.append(
                    "| {dataset} | {rate}% | {model} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {status} |".format(
                        dataset=row["dataset"],
                        rate=int(row["missing_rate_percent"]),
                        model=row["model"],
                        precision=float(row["precision"]),
                        recall=float(row["recall"]),
                        f1=float(row["f1"]),
                        status=row["status"],
                    )
                )
            table35_markdown.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

    print(f"Summary written to {summary_csv}")
    if table35_long_csv.exists():
        print(f"Long-format Table 3.5 file written to {table35_long_csv}")
    if table35_latest_csv.exists():
        print(f"Latest-run Table 3.5 file written to {table35_latest_csv}")
    if table35_mean_csv.exists():
        print(f"Mean-run Table 3.5 file written to {table35_mean_csv}")
    for metric, path in metric_pivot_paths.items():
        if path.exists():
            print(f"{metric} pivot written to {path}")
    if table35_markdown.exists():
        print(f"Markdown report written to {table35_markdown}")


if __name__ == "__main__":
    main()
