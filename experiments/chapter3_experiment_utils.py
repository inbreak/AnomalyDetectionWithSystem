"""
Shared utilities for Chapter 3 ablation and hyperparameter experiments.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.optim as optim

from experiments.missing_experiment_utils import (
    ExperimentArtifacts,
    MissingExperimentTrainer,
    build_static_adjacency_matrix,
    summarize_window_missingness,
)


THESIS_ABLATION_VARIANTS = {
    "full": {
        "variant_label": "THeGraL-AD",
    },
    "h_minus": {
        "variant_label": "THeGraL-AD_h-",
        "use_homogeneous_graph": True,
    },
    "c_minus": {
        "variant_label": "THeGraL-AD_c-",
        "temporal_model_type": "tcn",
        "tcn_kernel_size": 3,
        "tcn_layers": 2,
    },
}

THESIS_HYPERPARAMETERS = {
    "look_window": {
        "config_key": "look_window",
        "values": [20, 40, 60, 80, 100, 200],
    },
    "gamma": {
        "config_key": "attention_temperature",
        "values": [0.01, 0.05, 0.1, 0.5, 1, 2],
    },
}


class Chapter3ExperimentTrainer(MissingExperimentTrainer):
    """Reuses the missing-experiment trainer backbone for regular Chapter 3 studies."""

    def train_regular_experiment(
        self,
        dataset_name: str,
        artifacts: ExperimentArtifacts,
        experiment_type: str,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        metadata = metadata or {}
        start_time = time.time()

        processed_data = self.load_or_prepare_data(
            dataset_name=dataset_name,
            cache_path=None,
            save_missing_data=False,
            use_existing_missing_data=False,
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

        split_window_stats = {
            "train": summarize_window_missingness(processed_data["train"]),
            "val": summarize_window_missingness(processed_data["val"]),
            "test": summarize_window_missingness(processed_data["test"]),
        }

        results = {
            "dataset": dataset_name.upper(),
            "model": metadata.get("model_name", "thegral_ad"),
            "experiment_type": experiment_type,
            "train_seed": self.random_seed,
            "best_val_f1": self.best_val_f1,
            "test_metrics": test_metrics,
            "training_time": training_time,
            "total_epochs": len(self.train_losses),
            "graph_quality": processed_data.get("graph_quality", {}),
            "split_window_stats": split_window_stats,
            "config": self.config,
            "status": "success",
        }
        results.update(metadata)

        with open(artifacts.result_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        self.plot_curves(curve_path)

        summary_row = {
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
        for key in ["variant", "variant_label", "param_name", "param_value", "model"]:
            if key in results:
                summary_row[key] = results[key]

        with open(artifacts.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_row, f, indent=2, ensure_ascii=False)

        return results
