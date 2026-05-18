"""
Summarize Chapter 3 ablation experiment outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize ablation experiment results")
    parser.add_argument("--results_dir", default="results/ablation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "ablation_summary.csv"
    latest_csv = results_dir / "table3_6_latest_runs.csv"
    pivot_csv = results_dir / "table3_6_f1_pivot.csv"
    markdown_path = results_dir / "table3_6_summary.md"

    rows = []
    for result_json in results_dir.rglob("training_results.json"):
        with open(result_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        row = {
            "variant": data.get("variant", ""),
            "variant_label": data.get("variant_label", ""),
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

    rows.sort(key=lambda x: (x["dataset"], x["variant"], x["_mtime"]))

    headers = [
        "variant",
        "variant_label",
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
    if not df.empty:
        latest_df = (
            df.sort_values(["dataset", "variant", "_mtime"])
            .groupby(["dataset", "variant"], as_index=False)
            .tail(1)
            .drop(columns=["_mtime"])
            .sort_values(["dataset", "variant"])
        )
        latest_df.to_csv(latest_csv, index=False, encoding="utf-8")

        success_df = latest_df[latest_df["status"] == "success"].copy()
        if not success_df.empty:
            pivot_df = success_df.pivot_table(
                index="dataset",
                columns="variant_label",
                values="f1",
                aggfunc="first",
            ).sort_index()
            pivot_df.to_csv(pivot_csv, encoding="utf-8")

            lines = [
                "# Table 3.6 style summary",
                "",
                "| Dataset | Variant | Precision | Recall | F1 | Status |",
                "|---|---|---:|---:|---:|---|",
            ]
            for _, row in latest_df.iterrows():
                lines.append(
                    "| {dataset} | {variant} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {status} |".format(
                        dataset=row["dataset"],
                        variant=row["variant_label"] or row["variant"],
                        precision=float(row["precision"]),
                        recall=float(row["recall"]),
                        f1=float(row["f1"]),
                        status=row["status"],
                    )
                )
            markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Summary written to {summary_csv}")
    if latest_csv.exists():
        print(f"Latest-run summary written to {latest_csv}")
    if pivot_csv.exists():
        print(f"F1 pivot written to {pivot_csv}")
    if markdown_path.exists():
        print(f"Markdown report written to {markdown_path}")


if __name__ == "__main__":
    main()
