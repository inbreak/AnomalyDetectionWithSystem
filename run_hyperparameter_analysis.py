"""
CLI runner for thesis Chapter 3 hyperparameter analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from experiments.chapter3_experiment_utils import (
    Chapter3ExperimentTrainer,
    THESIS_HYPERPARAMETERS,
)
from experiments.missing_experiment_utils import (
    ExperimentArtifacts,
    create_experiment_logger,
    ensure_dir,
    load_yaml_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run THeGraL-AD hyperparameter analysis")
    parser.add_argument("--config", default="configs/hyperparameter/hyperparameter_experiment.yaml")
    parser.add_argument("--dataset", choices=["SWAT", "WADI", "ICAD"])
    parser.add_argument("--param", choices=list(THESIS_HYPERPARAMETERS.keys()))
    parser.add_argument("--values", help="Comma separated values, e.g. 20,40,60 or 0.01,0.1")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def load_runtime_config(args: argparse.Namespace) -> Dict:
    config = load_yaml_config(args.config)
    runtime = dict(config)
    runtime["quick_test"] = args.quick_test
    if args.seed is not None:
        runtime["train_seed"] = args.seed
    if args.quick_test:
        runtime["epochs"] = int(runtime.get("quick_test_epochs", 1))
        runtime["patience"] = int(runtime.get("quick_test_patience", 1))
        runtime["hidden_dim"] = int(runtime.get("quick_test_hidden_dim", runtime.get("hidden_dim", 32)))
        runtime["quick_test_samples"] = int(runtime.get("quick_test_samples", 32))
        runtime["look_window"] = int(runtime.get("quick_test_look_window", runtime.get("look_window", 6)))
        runtime["stride_window"] = int(runtime.get("quick_test_stride_window", runtime.get("stride_window", 3)))
    return runtime


def parse_custom_values(raw_values: str, param_name: str) -> List[float]:
    parsed = []
    for value in raw_values.split(","):
        value = value.strip()
        if not value:
            continue
        if param_name == "look_window":
            parsed.append(int(float(value)))
        else:
            parsed.append(float(value))
    return parsed


def collect_targets(args: argparse.Namespace, config: Dict) -> List[Dict]:
    if args.quick_test and not args.all and args.dataset is None and args.param is None:
        return [
            {"dataset": "ICAD", "param_name": "gamma", "param_value": 0.01},
            {"dataset": "ICAD", "param_name": "gamma", "param_value": 0.1},
        ]

    if args.all:
        datasets = config.get("datasets", ["SWAT", "WADI", "ICAD"])
        targets = []
        for param_name, info in THESIS_HYPERPARAMETERS.items():
            values = config.get("hyperparameters", {}).get(param_name, info["values"])
            for dataset in datasets:
                for value in values:
                    targets.append({"dataset": dataset, "param_name": param_name, "param_value": value})
        return targets

    if args.dataset is None or args.param is None:
        raise ValueError("Single-run mode requires both --dataset and --param.")

    values = (
        parse_custom_values(args.values, args.param)
        if args.values
        else config.get("hyperparameters", {}).get(args.param, THESIS_HYPERPARAMETERS[args.param]["values"])
    )
    return [{"dataset": args.dataset, "param_name": args.param, "param_value": value} for value in values]


def build_experiment_dir(results_root: Path, dataset: str, param_name: str, param_value: float, seed: int) -> Path:
    value_slug = str(param_value).replace(".", "_")
    return ensure_dir(results_root / dataset.lower() / param_name / f"value_{value_slug}" / f"seed_{seed}")


def prepare_artifacts(exp_dir: Path) -> ExperimentArtifacts:
    return ExperimentArtifacts(
        experiment_dir=exp_dir,
        log_path=exp_dir / "run.log",
        config_path=exp_dir / "config.json",
        result_path=exp_dir / "training_results.json",
        summary_path=exp_dir / "summary_row.json",
        cache_path=None,
    )


def append_summary_csv(results_root: Path, row: Dict) -> None:
    csv_path = results_root / "hyperparameter_summary.csv"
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
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in headers})


def append_error_log(results_root: Path, message: str) -> None:
    error_log = results_root / "hyperparameter_errors.log"
    with open(error_log, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def find_existing_result(results_root: Path, dataset: str, param_name: str, param_value: float) -> Optional[Path]:
    value_slug = str(param_value).replace(".", "_")
    param_dir = results_root / dataset.lower() / param_name / f"value_{value_slug}"
    if not param_dir.exists():
        return None
    candidate_paths = sorted(param_dir.glob("seed_*/training_results.json"))
    for candidate in candidate_paths:
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status") == "success":
                return candidate
        except Exception:
            continue
    return candidate_paths[0] if candidate_paths else None


def run_single_target(config: Dict, target: Dict, args: argparse.Namespace) -> Dict:
    results_root = ensure_dir(Path(config["results_dir"]))
    seed = int(config.get("train_seed", 42))
    exp_dir = build_experiment_dir(results_root, target["dataset"], target["param_name"], target["param_value"], seed)
    artifacts = prepare_artifacts(exp_dir)

    existing_result_path = None
    if args.skip_existing:
        if artifacts.result_path.exists():
            existing_result_path = artifacts.result_path
        else:
            existing_result_path = find_existing_result(
                results_root, target["dataset"], target["param_name"], target["param_value"]
            )

    if existing_result_path is not None:
        logger = create_experiment_logger(artifacts.log_path)
        logger.info("Skipping existing result at %s", existing_result_path)
        with open(existing_result_path, "r", encoding="utf-8") as f:
            result = json.load(f)
        row = {
            "param_name": result.get("param_name", target["param_name"]),
            "param_value": result.get("param_value", target["param_value"]),
            "dataset": result.get("dataset", target["dataset"]),
            "seed": result.get("train_seed", seed),
            "epoch": result.get("total_epochs", result.get("epoch", 0)),
            "precision": result.get("test_metrics", {}).get("precision", result.get("precision", 0.0)),
            "recall": result.get("test_metrics", {}).get("recall", result.get("recall", 0.0)),
            "f1": result.get("test_metrics", {}).get("f1", result.get("f1", 0.0)),
            "train_time": result.get("training_time", result.get("train_time", 0.0)),
            "status": "skipped_existing",
            "result_path": str(existing_result_path),
            "error_message": "",
        }
        append_summary_csv(results_root, row)
        return row

    logger = create_experiment_logger(artifacts.log_path)
    logger.info(
        "Starting hyperparameter analysis: dataset=%s param=%s value=%s",
        target["dataset"], target["param_name"], target["param_value"]
    )

    experiment_config = dict(config)
    config_key = THESIS_HYPERPARAMETERS[target["param_name"]]["config_key"]
    experiment_config[config_key] = target["param_value"]
    experiment_config["model_name"] = "thegral_ad"

    with open(artifacts.config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=2, ensure_ascii=False)

    trainer = Chapter3ExperimentTrainer(experiment_config, logger)
    try:
        results = trainer.train_regular_experiment(
            dataset_name=target["dataset"],
            artifacts=artifacts,
            experiment_type="hyperparameter",
            metadata={
                "model": "thegral_ad",
                "param_name": target["param_name"],
                "param_value": target["param_value"],
            },
        )
        row = {
            "param_name": results["param_name"],
            "param_value": results["param_value"],
            "dataset": results["dataset"],
            "seed": results["train_seed"],
            "epoch": results["total_epochs"],
            "precision": results["test_metrics"]["precision"],
            "recall": results["test_metrics"]["recall"],
            "f1": results["test_metrics"]["f1"],
            "train_time": results["training_time"],
            "status": results["status"],
            "result_path": str(artifacts.result_path),
            "error_message": "",
        }
        append_summary_csv(results_root, row)
        logger.info("Hyperparameter experiment finished successfully")
        return row
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.error("Experiment failed: %s", message)
        logger.error(traceback.format_exc())
        row = {
            "param_name": target["param_name"],
            "param_value": target["param_value"],
            "dataset": target["dataset"],
            "seed": seed,
            "epoch": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "train_time": 0.0,
            "status": "failed",
            "result_path": str(artifacts.result_path),
            "error_message": message,
        }
        with open(artifacts.result_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2, ensure_ascii=False)
        append_summary_csv(results_root, row)
        append_error_log(results_root, f"{artifacts.experiment_dir}: {message}")
        return row


def main() -> None:
    args = parse_args()
    config = load_runtime_config(args)
    targets = collect_targets(args, config)

    rows = [run_single_target(config, target, args) for target in targets]

    print("\n" + "=" * 80)
    print("Hyperparameter analysis run completed")
    for row in rows:
        print(
            f"{row['dataset']:>5s} | param={row['param_name']} value={row['param_value']} | "
            f"status={row['status']} | f1={float(row['f1']):.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
