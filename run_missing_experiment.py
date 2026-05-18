"""
CLI runner for thesis Chapter 3 missing-data experiments.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from experiments.missing_experiment_utils import (
    ExperimentArtifacts,
    MissingExperimentTrainer,
    THESIS_MISSING_RATES,
    THESIS_MISSING_TYPE,
    create_experiment_logger,
    ensure_dir,
    load_yaml_config,
)


SUPPORTED_MODEL = "thegral_ad"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run THeGraL-AD missing-data experiments")
    parser.add_argument("--config", default="configs/missing_experiment.yaml")
    parser.add_argument("--dataset", choices=["SWAT", "WADI", "ICAD"])
    parser.add_argument("--missing_rate", type=float)
    parser.add_argument("--missing_type", default=THESIS_MISSING_TYPE)
    parser.add_argument("--missing_seed", type=int)
    parser.add_argument("--model", default=SUPPORTED_MODEL)
    parser.add_argument("--all", action="store_true", help="Run all thesis missing-rate experiments")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--save_missing_data", action="store_true")
    parser.add_argument("--use_existing_missing_data", action="store_true")
    return parser.parse_args()


def load_runtime_config(args: argparse.Namespace) -> Dict:
    config = load_yaml_config(args.config)

    runtime = dict(config)
    runtime["quick_test"] = args.quick_test
    runtime["missing_type"] = args.missing_type
    if args.missing_seed is not None:
        runtime["missing_seed"] = args.missing_seed

    if args.quick_test:
        runtime["epochs"] = int(runtime.get("quick_test_epochs", 2))
        runtime["patience"] = int(runtime.get("quick_test_patience", 2))
        runtime["hidden_dim"] = int(runtime.get("quick_test_hidden_dim", runtime.get("hidden_dim", 64)))
        runtime["quick_test_samples"] = int(runtime.get("quick_test_samples", 256))
        runtime["look_window"] = int(runtime.get("quick_test_look_window", runtime.get("look_window", 12)))
        runtime["stride_window"] = int(runtime.get("quick_test_stride_window", runtime.get("stride_window", 6)))

    return runtime


def build_experiment_dir(results_root: Path, dataset: str, model: str, missing_rate: float, missing_seed: int) -> Path:
    rate_name = int(missing_rate * 100)
    return ensure_dir(results_root / model / dataset.lower() / f"rate_{rate_name}" / f"seed_{missing_seed}")


def prepare_artifacts(exp_dir: Path, cache_enabled: bool) -> ExperimentArtifacts:
    return ExperimentArtifacts(
        experiment_dir=exp_dir,
        log_path=exp_dir / "run.log",
        config_path=exp_dir / "config.json",
        result_path=exp_dir / "training_results.json",
        summary_path=exp_dir / "summary_row.json",
        cache_path=(exp_dir / "processed_missing_data.pt") if cache_enabled else None,
    )


def find_existing_rate_result(results_root: Path, dataset: str, model: str, missing_rate: float) -> Optional[Path]:
    rate_dir = results_root / model / dataset.lower() / f"rate_{int(missing_rate * 100)}"
    if not rate_dir.exists():
        return None

    candidate_paths = sorted(rate_dir.glob("seed_*/training_results.json"))
    for candidate in candidate_paths:
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status") == "success":
                return candidate
        except Exception:
            continue
    return candidate_paths[0] if candidate_paths else None


def collect_experiment_targets(args: argparse.Namespace, config: Dict) -> List[Dict]:
    if args.all:
        datasets = config.get("datasets", ["SWAT", "WADI", "ICAD"])
        missing_rates = config.get("missing_rates", THESIS_MISSING_RATES)
    else:
        if args.dataset is None or args.missing_rate is None:
            raise ValueError("Single-run mode requires both --dataset and --missing_rate.")
        datasets = [args.dataset]
        missing_rates = [args.missing_rate]

    missing_seed = int(args.missing_seed if args.missing_seed is not None else config.get("missing_seed", 56789))
    return [
        {
            "dataset": dataset,
            "missing_rate": float(missing_rate),
            "missing_seed": missing_seed,
        }
        for dataset in datasets
        for missing_rate in missing_rates
    ]


def append_summary_csv(results_root: Path, row: Dict) -> Path:
    import csv

    csv_path = results_root / "missing_experiment_summary.csv"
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
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in headers})
    return csv_path


def append_error_log(results_root: Path, message: str) -> Path:
    error_log = results_root / "missing_experiment_errors.log"
    with open(error_log, "a", encoding="utf-8") as f:
        f.write(message + "\n")
    return error_log


def run_single_target(args: argparse.Namespace, config: Dict, target: Dict) -> Dict:
    results_root = ensure_dir(Path(config["results_dir"]))
    model_name = args.model.lower()

    exp_dir = build_experiment_dir(
        results_root=results_root,
        dataset=target["dataset"],
        model=model_name,
        missing_rate=target["missing_rate"],
        missing_seed=target["missing_seed"],
    )
    artifacts = prepare_artifacts(exp_dir, cache_enabled=(args.save_missing_data or args.use_existing_missing_data))

    existing_result_path = None
    if args.skip_existing:
        if artifacts.result_path.exists():
            existing_result_path = artifacts.result_path
        else:
            existing_result_path = find_existing_rate_result(
                results_root=results_root,
                dataset=target["dataset"],
                model=model_name,
                missing_rate=target["missing_rate"],
            )

    if args.skip_existing and existing_result_path is not None:
        logger = create_experiment_logger(artifacts.log_path)
        logger.info("Skipping existing result at %s", existing_result_path)
        with open(existing_result_path, "r", encoding="utf-8") as f:
            result = json.load(f)
        row = {
            "model": result.get("model", model_name),
            "dataset": result.get("dataset", target["dataset"]),
            "missing_type": result.get("missing_type", config["missing_type"]),
            "missing_rate": result.get("missing_rate", target["missing_rate"]),
            "missing_seed": result.get("missing_seed", target["missing_seed"]),
            "train_seed": result.get("train_seed", config.get("train_seed", 42)),
            "epoch": result.get("total_epochs", 0),
            "precision": result.get("test_metrics", {}).get("precision", 0.0),
            "recall": result.get("test_metrics", {}).get("recall", 0.0),
            "f1": result.get("test_metrics", {}).get("f1", 0.0),
            "train_time": result.get("training_time", 0.0),
            "status": "skipped_existing",
            "result_path": str(existing_result_path),
            "error_message": "",
        }
        append_summary_csv(results_root, row)
        return row

    logger = create_experiment_logger(artifacts.log_path)
    logger.info("Starting missing-data experiment")
    logger.info("Dataset=%s Model=%s MissingRate=%.2f MissingType=%s MissingSeed=%d",
                target["dataset"], model_name, target["missing_rate"], config["missing_type"], target["missing_seed"])

    experiment_config = dict(config)
    experiment_config["missing_rate"] = float(target["missing_rate"])
    experiment_config["missing_seed"] = int(target["missing_seed"])

    with open(artifacts.config_path, "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, indent=2, ensure_ascii=False)

    if model_name != SUPPORTED_MODEL:
        message = (
            f"Model '{model_name}' is referenced in the thesis comparison, "
            f"but no runnable implementation exists in this repository."
        )
        logger.error(message)
        row = {
            "model": model_name,
            "dataset": target["dataset"],
            "missing_type": config["missing_type"],
            "missing_rate": target["missing_rate"],
            "missing_seed": target["missing_seed"],
            "train_seed": config.get("train_seed", 42),
            "epoch": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "train_time": 0.0,
            "status": "not_implemented_in_repo",
            "result_path": str(artifacts.result_path),
            "error_message": message,
        }
        with open(artifacts.result_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2, ensure_ascii=False)
        append_summary_csv(results_root, row)
        append_error_log(results_root, message)
        return row

    trainer = MissingExperimentTrainer(experiment_config, logger)
    try:
        results = trainer.train(
            dataset_name=target["dataset"],
            artifacts=artifacts,
            save_missing_data=args.save_missing_data,
            use_existing_missing_data=args.use_existing_missing_data,
        )
        row = {
            "model": results["model"],
            "dataset": results["dataset"],
            "missing_type": results["missing_type"],
            "missing_rate": results["missing_rate"],
            "missing_seed": results["missing_seed"],
            "train_seed": results["train_seed"],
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
        logger.info("Experiment finished successfully")
        return row
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.error("Experiment failed: %s", message)
        logger.error(traceback.format_exc())
        row = {
            "model": model_name,
            "dataset": target["dataset"],
            "missing_type": config["missing_type"],
            "missing_rate": target["missing_rate"],
            "missing_seed": target["missing_seed"],
            "train_seed": config.get("train_seed", 42),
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
    targets = collect_experiment_targets(args, config)

    rows = []
    for target in targets:
        row = run_single_target(args, config, target)
        rows.append(row)

    print("\n" + "=" * 80)
    print("Missing-data experiment run completed")
    for row in rows:
        print(
            f"{row['dataset']:>5s} | rate={float(row['missing_rate']):.2f} | "
            f"model={row['model']} | status={row['status']} | f1={float(row['f1']):.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
