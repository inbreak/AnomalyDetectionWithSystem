"""
Utilities for thesis Chapter 3 missing-data experiments.

This module adds a minimal, runnable experiment pipeline for the thesis-aligned
"data missing conditions" comparison setting:
    - datasets: SWAT / WADI / ICAD
    - missing type: random point dropping
    - missing rates: 20% / 40% / 60%
    - metrics: Precision / Recall / F1

The implementation intentionally reuses the current project's data loading,
preprocessing, model definition and evaluation logic where possible.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.preprocessor import THeGraLDataProcessor
from data.unified_data_loader import UnifiedDataLoader
from enhanced_anomaly_injector import prepare_enhanced_labeled_dataset
from models.thegral_ad import THeGraLAD


THESIS_MISSING_RATES = [0.2, 0.4, 0.6]
THESIS_MISSING_TYPE = "random_point"
THESIS_METRICS = ["precision", "recall", "f1"]


def load_yaml_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_experiment_logger(log_path: Path) -> logging.Logger:
    logger_name = f"missing_experiment_{log_path.parent.name}_{log_path.stem}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def build_static_adjacency_matrix(static_graph: Dict, num_features: int) -> torch.Tensor:
    adjacency = torch.zeros((num_features, num_features), dtype=torch.float32)
    edge_index = static_graph["edge_index"]
    edge_weights = static_graph["edge_weights"]
    if edge_index.numel() == 0:
        return adjacency

    for idx in range(edge_index.shape[1]):
        src = int(edge_index[0, idx].item())
        dst = int(edge_index[1, idx].item())
        adjacency[src, dst] = float(edge_weights[idx].item())
    return adjacency


def summarize_window_missingness(windows: List[Dict]) -> Dict:
    if not windows:
        return {
            "num_windows": 0,
            "num_points": 0,
            "num_missing": 0,
            "actual_missing_rate": 0.0,
        }

    num_points = 0
    num_missing = 0
    for window in windows:
        mask = window.get("missing_mask")
        if mask is None:
            points = int(window["node_features"].numel())
            num_points += points
            continue
        num_points += int(mask.numel())
        num_missing += int((mask == 0).sum().item())

    return {
        "num_windows": len(windows),
        "num_points": num_points,
        "num_missing": num_missing,
        "actual_missing_rate": (num_missing / num_points) if num_points else 0.0,
    }


@dataclass
class ExperimentArtifacts:
    experiment_dir: Path
    log_path: Path
    config_path: Path
    result_path: Path
    summary_path: Path
    cache_path: Optional[Path]


class MissingExperimentTrainer:
    """
    Generic THeGraL-AD trainer for the thesis Chapter 3 missing-data experiment.

    This trainer intentionally keeps the original dataset splitting logic where
    the underlying loaders already provide split datasets, and uses the current
    ICAD anomaly injection pipeline because the repository's ICAD file does not
    contain ground-truth anomaly labels.
    """

    def __init__(self, config: Dict, logger: logging.Logger):
        self.config = config
        self.logger = logger

        device_cfg = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        if device_cfg == "auto":
            device_cfg = "cuda" if torch.cuda.is_available() else "cpu"
        if device_cfg == "cuda" and not torch.cuda.is_available():
            device_cfg = "cpu"
        self.device = torch.device(device_cfg)

        self.epochs = int(config.get("epochs", 100))
        self.batch_size = int(config.get("batch_size", 1))
        self.learning_rate = float(config.get("learning_rate", 1e-3))
        self.weight_decay = float(config.get("weight_decay", 1e-5))
        self.patience = int(config.get("patience", 10))
        self.gradient_clip = float(config.get("gradient_clip", 1.0))
        self.random_seed = int(config.get("train_seed", 42))

        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.data_loader = UnifiedDataLoader(config)
        self.data_processor = THeGraLDataProcessor(config)

        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.train_losses: List[float] = []
        self.val_f1_scores: List[float] = []

    def _load_swat_with_repo_fallback(self) -> Dict:
        """
        Best-effort SWAT loader.

        The repository does not contain the paper-scale SWAT split files, so we
        fall back to the local workbook if the standard split files are absent.
        """
        try:
            return self.data_loader.load_dataset("SWAT", data_dir=self.config["data_dir"])
        except Exception as exc:
            self.logger.warning("Standard SWAT split files unavailable: %s", exc)

        fallback_candidates = [
            Path("data/raw/SWaT_Dataset.xlsx"),
            Path("data/raw/SWaT_Dataset.csv"),
        ]
        fallback_path = next((p for p in fallback_candidates if p.exists()), None)
        if fallback_path is None:
            raise FileNotFoundError("No SWAT file found for fallback loading.")

        self.logger.info("Using SWAT fallback file: %s", fallback_path)
        if fallback_path.suffix.lower() == ".xlsx":
            df = pd.read_excel(fallback_path)
        else:
            df = pd.read_csv(fallback_path, low_memory=False)

        train_data, train_labels = self.data_loader._process_swat_dataframe(df, is_train=True)
        split_idx = int(len(train_data) * 0.7)
        return {
            "dataset_type": "split",
            "train_data": train_data[:split_idx],
            "train_labels": train_labels[:split_idx],
            "test_data": train_data[split_idx:],
            "test_labels": train_labels[split_idx:],
            "feature_names": [f"feature_{i}" for i in range(train_data.shape[1])],
        }

    def _subset_raw_data_for_quick_test(self, raw_data: Dict) -> Dict:
        subset_size = int(self.config.get("quick_test_samples", 256))
        raw_data = dict(raw_data)
        if raw_data.get("dataset_type") == "enhanced_split":
            for key in ["train_data", "train_labels", "val_data", "val_labels", "test_data", "test_labels"]:
                raw_data[key] = raw_data[key][:subset_size]
        elif raw_data.get("dataset_type") == "split":
            for key in ["train_data", "train_labels", "test_data", "test_labels"]:
                raw_data[key] = raw_data[key][:subset_size]
        elif raw_data.get("dataset_type") == "single":
            raw_data["data"] = raw_data["data"][:subset_size]
            raw_data["labels"] = raw_data["labels"][:subset_size]
        return raw_data

    def load_or_prepare_data(
        self,
        dataset_name: str,
        cache_path: Optional[Path] = None,
        save_missing_data: bool = False,
        use_existing_missing_data: bool = False,
    ) -> Dict:
        if use_existing_missing_data and cache_path is not None and cache_path.exists():
            self.logger.info("Loading cached missing-data artifact from %s", cache_path)
            return torch.load(cache_path, map_location="cpu")

        dataset_name_upper = dataset_name.upper()
        if dataset_name_upper == "ICAD":
            icad_file = Path(self.config["data_dir"]) / "icad" / "dataSet.csv"
            raw_data = prepare_enhanced_labeled_dataset(str(icad_file), self.config)
            raw_data["dataset_type"] = "enhanced_split"
            if self.config.get("quick_test", False):
                raw_data = self._subset_raw_data_for_quick_test(raw_data)
            processed_data = self.data_processor.process_enhanced_pipeline(raw_data)
        elif dataset_name_upper == "SWAT":
            raw_data = self._load_swat_with_repo_fallback()
            if self.config.get("quick_test", False):
                raw_data = self._subset_raw_data_for_quick_test(raw_data)
            processed_data = self.data_processor.process_complete_pipeline(raw_data)
        elif dataset_name_upper == "WADI":
            raw_data = self.data_loader.load_dataset("WADI", data_dir=self.config["data_dir"])
            if self.config.get("quick_test", False):
                raw_data = self._subset_raw_data_for_quick_test(raw_data)
            processed_data = self.data_processor.process_complete_pipeline(raw_data)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        if save_missing_data and cache_path is not None:
            self.logger.info("Saving cached missing-data artifact to %s", cache_path)
            ensure_dir(cache_path.parent)
            torch.save(processed_data, cache_path)

        return processed_data

    def _create_loader(self, windows: List[Dict]) -> Optional[DataLoader]:
        if not windows:
            return None

        def collate_fn(batch):
            return batch[0] if len(batch) == 1 else batch

        return DataLoader(
            windows,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )

    def build_model(self) -> THeGraLAD:
        model_config = {
            "input_dim": 1,
            "hidden_dim": int(self.config.get("hidden_dim", 64)),
            "num_layers": int(self.config.get("num_layers", 2)),
            "num_heads": int(self.config.get("num_heads", 4)),
            "dropout": float(self.config.get("dropout", 0.1)),
            "solver": self.config.get("solver", "euler"),
            "rtol": float(self.config.get("rtol", 1e-3)),
            "atol": float(self.config.get("atol", 1e-4)),
            "prediction_horizon": 1,
            "reconstruction_weight": float(self.config.get("reconstruction_weight", 0.7)),
            "prediction_weight": float(self.config.get("prediction_weight", 0.3)),
            "anomaly_percentile": float(self.config.get("anomaly_percentile", 95.0)),
            "device": str(self.device),
        }
        model = THeGraLAD(model_config).to(self.device)
        total_params = sum(p.numel() for p in model.parameters())
        self.logger.info("Model built on %s with %s parameters", self.device, f"{total_params:,}")
        return model

    def prepare_batch(self, batch_data: Dict, adjacency_matrix: torch.Tensor) -> Dict:
        node_features = batch_data["node_features"]  # [T, N]
        timestamps = batch_data["timestamps"]  # [T]
        T, N = node_features.shape

        prepared = {
            "node_features": node_features.unsqueeze(0).unsqueeze(-1).to(self.device),  # [1, T, N, 1]
            "timestamps": timestamps.unsqueeze(0).to(self.device),  # [1, T]
            "adjacency_matrix": adjacency_matrix.to(self.device),  # [N, N]
        }

        if "labels" in batch_data:
            labels = batch_data["labels"]
            if labels.dim() == 1:
                labels = labels.unsqueeze(0)
            prepared["labels"] = labels.to(self.device)

        if "reconstruction_target" in batch_data:
            target = batch_data["reconstruction_target"].unsqueeze(0).unsqueeze(-1)
            prepared["reconstruction_target"] = target.to(self.device)

        if "prediction_target" in batch_data:
            prepared["prediction_target"] = batch_data["prediction_target"].to(self.device)

        if "missing_mask" in batch_data:
            prepared["missing_mask"] = batch_data["missing_mask"].unsqueeze(0).to(self.device)

        return prepared

    def _calculate_metrics(self, scores: List[float], predictions: List[float], labels: List[float]) -> Dict:
        metrics = {metric: 0.0 for metric in THESIS_METRICS}
        if not labels or not predictions:
            return metrics

        scores_arr = np.asarray(scores)
        preds_arr = np.asarray(predictions)
        labels_arr = np.asarray(labels)

        valid = np.isfinite(scores_arr) & np.isfinite(preds_arr) & np.isfinite(labels_arr)
        if valid.sum() == 0:
            return metrics

        preds_arr = (preds_arr[valid] > 0.5).astype(int)
        labels_arr = (labels_arr[valid] > 0.5).astype(int)

        metrics["precision"] = precision_score(labels_arr, preds_arr, zero_division=0)
        metrics["recall"] = recall_score(labels_arr, preds_arr, zero_division=0)
        metrics["f1"] = f1_score(labels_arr, preds_arr, zero_division=0)
        return metrics

    def train_epoch(self, model: THeGraLAD, train_loader: DataLoader, optimizer: optim.Optimizer,
                    adjacency_matrix: torch.Tensor) -> float:
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_data in tqdm(train_loader, desc="Training", leave=False):
            prepared = self.prepare_batch(batch_data, adjacency_matrix)
            optimizer.zero_grad()

            output = model(prepared)
            loss_dict = model.compute_enhanced_loss(prepared, output)
            loss = loss_dict["total_loss"]

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def evaluate_loader(self, model: THeGraLAD, loader: DataLoader, adjacency_matrix: torch.Tensor) -> Tuple[float, Dict]:
        model.eval()
        total_loss = 0.0
        num_batches = 0
        all_scores: List[float] = []
        all_predictions: List[float] = []
        all_labels: List[float] = []

        with torch.no_grad():
            for batch_data in tqdm(loader, desc="Evaluating", leave=False):
                prepared = self.prepare_batch(batch_data, adjacency_matrix)
                output = model(prepared)
                loss_dict = model.compute_enhanced_loss(prepared, output)
                loss = loss_dict["total_loss"]

                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                    num_batches += 1

                detection_result = model.detect_anomalies(prepared)
                scores = detection_result["anomaly_scores"].detach().cpu().numpy()
                predictions = detection_result["anomaly_predictions"].detach().cpu().numpy()
                labels = prepared["labels"].detach().cpu().numpy()

                # Aggregate node dimension to the time dimension, consistent with current repo logic.
                time_scores = np.max(scores, axis=2)
                time_predictions = np.max(predictions, axis=2)

                all_scores.extend(time_scores.flatten().tolist())
                all_predictions.extend(time_predictions.flatten().tolist())
                all_labels.extend(labels.flatten().tolist())

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self._calculate_metrics(all_scores, all_predictions, all_labels)
        return avg_loss, metrics

    def save_checkpoint(self, model: THeGraLAD, optimizer: optim.Optimizer, path: Path, epoch: int, metrics: Dict):
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }
        torch.save(payload, path)

    def plot_curves(self, save_path: Path) -> None:
        if not self.train_losses:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(self.train_losses) + 1)

        ax1.plot(epochs, self.train_losses, label="Train Loss", color="blue")
        ax1.set_title("Training Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True)
        ax1.legend()

        if self.val_f1_scores:
            ax2.plot(epochs, self.val_f1_scores, label="Val F1", color="orange")
            ax2.axhline(self.best_val_f1, linestyle="--", color="red", label=f"Best={self.best_val_f1:.4f}")
        ax2.set_title("Validation F1")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("F1")
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def train(self, dataset_name: str, artifacts: ExperimentArtifacts,
              save_missing_data: bool = False, use_existing_missing_data: bool = False) -> Dict:
        start_time = time.time()

        processed_data = self.load_or_prepare_data(
            dataset_name=dataset_name,
            cache_path=artifacts.cache_path,
            save_missing_data=save_missing_data,
            use_existing_missing_data=use_existing_missing_data,
        )

        train_loader = self._create_loader(processed_data["train"])
        val_loader = self._create_loader(processed_data["val"])
        test_loader = self._create_loader(processed_data["test"])
        if train_loader is None or val_loader is None or test_loader is None:
            raise RuntimeError("One of train/val/test loaders is empty; cannot run experiment.")

        adjacency_matrix = build_static_adjacency_matrix(
            processed_data["static_graph"],
            processed_data["num_features"],
        )

        model = self.build_model()
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )

        checkpoint_path = artifacts.experiment_dir / "checkpoint_best.pt"
        curve_path = artifacts.experiment_dir / "training_curves.png"

        for epoch in range(self.epochs):
            epoch_start = time.time()
            train_loss = self.train_epoch(model, train_loader, optimizer, adjacency_matrix)
            val_loss, val_metrics = self.evaluate_loader(model, val_loader, adjacency_matrix)
            scheduler.step(val_metrics["f1"])

            self.train_losses.append(train_loss)
            self.val_f1_scores.append(val_metrics["f1"])
            self.logger.info(
                "Epoch %d/%d - train_loss=%.4f val_loss=%.4f val_precision=%.4f val_recall=%.4f val_f1=%.4f time=%.2fs",
                epoch + 1,
                self.epochs,
                train_loss,
                val_loss,
                val_metrics["precision"],
                val_metrics["recall"],
                val_metrics["f1"],
                time.time() - epoch_start,
            )

            if val_metrics["f1"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["f1"]
                self.patience_counter = 0
                self.save_checkpoint(model, optimizer, checkpoint_path, epoch, val_metrics)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    self.logger.info("Early stopping triggered at epoch %d", epoch + 1)
                    break

        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(checkpoint["model_state_dict"])

        _, test_metrics = self.evaluate_loader(model, test_loader, adjacency_matrix)
        training_time = time.time() - start_time

        split_missing_stats = {
            "train": summarize_window_missingness(processed_data["train"]),
            "val": summarize_window_missingness(processed_data["val"]),
            "test": summarize_window_missingness(processed_data["test"]),
        }

        results = {
            "dataset": dataset_name.upper(),
            "model": "thegral_ad",
            "missing_type": self.config["missing_type"],
            "missing_rate": float(self.config["missing_rate"]),
            "missing_seed": int(self.config["missing_seed"]),
            "train_seed": self.random_seed,
            "best_val_f1": self.best_val_f1,
            "test_metrics": test_metrics,
            "training_time": training_time,
            "total_epochs": len(self.train_losses),
            "graph_quality": processed_data.get("graph_quality", {}),
            "split_missing_stats": split_missing_stats,
            "cache_path": str(artifacts.cache_path) if artifacts.cache_path else None,
            "config": self.config,
            "status": "success",
        }

        with open(artifacts.result_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        self.plot_curves(curve_path)

        summary_row = {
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
        with open(artifacts.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_row, f, indent=2, ensure_ascii=False)

        return results
