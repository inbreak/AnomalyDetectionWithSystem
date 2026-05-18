from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from experiments.missing_experiment_utils import (  # noqa: E402
    MissingExperimentTrainer,
    build_static_adjacency_matrix,
    create_experiment_logger,
    load_yaml_config,
)


class Chapter3AnomalyDetector:
    """Wraps Chapter 3 preprocessing and anomaly scoring for the demo UI."""

    def __init__(self, chapter3_config: Dict, project_paths: Dict):
        self.config = chapter3_config
        self.project_paths = project_paths
        self.project_root = Path(project_paths["chapter3_root"])
        self.base_config_path = Path(chapter3_config["base_config_path"])
        self.compatible_checkpoint = chapter3_config.get("compatible_checkpoint", {})
        self._processed_cache: Dict[Tuple[str, int, int, bool], Dict] = {}
        self._inference_cache: Dict[Tuple[str, int, int, str, int], Dict] = {}

    def _build_config(self, look_window: int, stride_window: int, quick_test: bool) -> Dict:
        config = load_yaml_config(str(self.base_config_path))
        config.update(
            {
                "data_dir": str(self.project_root / "data" / "datasets"),
                "look_window": int(look_window),
                "stride_window": int(stride_window),
                "quick_test": bool(quick_test),
                "quick_test_samples": int(self.config.get("quick_test_samples", 96)),
                "device": "cpu",
            }
        )
        return config

    def _trainer(self, look_window: int, stride_window: int, quick_test: bool) -> MissingExperimentTrainer:
        config = self._build_config(look_window, stride_window, quick_test)
        logger = create_experiment_logger(Path("/tmp/visual_demo_ch3.log"))
        return MissingExperimentTrainer(config, logger)

    def load_processed_data(
        self,
        dataset_name: str,
        look_window: int,
        stride_window: int,
        quick_test: bool = False,
    ) -> Dict:
        key = (dataset_name.upper(), int(look_window), int(stride_window), bool(quick_test))
        if key in self._processed_cache:
            return self._processed_cache[key]
        trainer = self._trainer(look_window, stride_window, quick_test)
        processed = trainer.load_or_prepare_data(dataset_name)
        processed["adjacency_matrix"] = build_static_adjacency_matrix(
            processed["static_graph"],
            processed["num_features"],
        )
        self._processed_cache[key] = processed
        return processed

    def _resolve_real_mode(self, dataset_name: str, look_window: int, stride_window: int) -> bool:
        ckpt_path = self.compatible_checkpoint.get("path")
        if not ckpt_path:
            return False
        return (
            dataset_name.upper() == str(self.compatible_checkpoint.get("dataset", "")).upper()
            and int(look_window) == int(self.compatible_checkpoint.get("look_window", -1))
            and int(stride_window) == int(self.compatible_checkpoint.get("stride_window", -1))
            and Path(ckpt_path).exists()
        )

    def _load_real_model(self):
        checkpoint = torch.load(self.compatible_checkpoint["path"], map_location="cpu")
        checkpoint_config = dict(checkpoint.get("config", {}))
        checkpoint_config["data_dir"] = str(self.project_root / "data" / "datasets")
        checkpoint_config["device"] = "cpu"
        logger = create_experiment_logger(Path("/tmp/visual_demo_ch3_real.log"))
        trainer = MissingExperimentTrainer(checkpoint_config, logger)
        model = trainer.build_model()
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model.eval()
        return model, checkpoint, trainer

    @staticmethod
    def _demo_node_scores(window: Dict, adjacency_matrix: torch.Tensor, quantile: float) -> Dict:
        node_values = window["node_features"].float()
        latest = node_values[-1]
        mean = node_values.mean(dim=0)
        std = node_values.std(dim=0) + 1e-6
        z_score = torch.abs(latest - mean) / std
        trend = torch.abs(node_values[-1] - node_values[0])
        trend = trend / (trend.max() + 1e-6)
        adjacency = adjacency_matrix.float()
        adjacency = adjacency / (adjacency.sum(dim=1, keepdim=True) + 1e-6)
        graph_influence = adjacency @ z_score
        scores = 0.55 * z_score + 0.3 * trend + 0.15 * graph_influence
        threshold = float(torch.quantile(scores, quantile).item())
        predictions = (scores >= threshold).float()
        return {
            "scores": scores,
            "threshold": threshold,
            "predictions": predictions,
            "mode": "demo_fallback",
            "mode_detail": "未找到与当前模型实现兼容的论文正式权重，使用基于窗口偏离度和图邻域影响的演示评分。",
        }

    def _detect_single_window(
        self,
        dataset_name: str,
        split: str,
        window_index: int,
        look_window: int,
        stride_window: int,
        mode: str = "auto",
        quick_test: bool = False,
    ) -> Dict:
        cache_key = (dataset_name.upper(), look_window, stride_window, split, window_index)
        if mode == "auto" and cache_key in self._inference_cache:
            return self._inference_cache[cache_key]

        trainer = self._trainer(look_window, stride_window, quick_test)
        processed = self.load_processed_data(dataset_name, look_window, stride_window, quick_test)
        windows = processed[split]
        if not windows:
            raise ValueError(f"No windows available for split={split}")
        window_index = max(0, min(window_index, len(windows) - 1))
        window = windows[window_index]
        adjacency = processed["adjacency_matrix"]

        use_real = mode == "real" or (mode == "auto" and self._resolve_real_mode(dataset_name, look_window, stride_window))
        result = None
        if use_real:
            try:
                model, checkpoint, real_trainer = self._load_real_model()
                prepared = real_trainer.prepare_batch(window, adjacency)
                detection = model.detect_anomalies(prepared)
                node_scores = detection["anomaly_scores"][0, -1].detach().cpu()
                predictions = (node_scores >= float(detection["threshold"])).float()
                result = {
                    "scores": node_scores,
                    "threshold": float(detection["threshold"]),
                    "predictions": predictions,
                    "mode": "real_code_repo_checkpoint",
                    "mode_detail": (
                        f"已接入{self.project_root}/目录下的数据预处理、图构建与异常识别流程代码，"
                        f"并加载当前仓库的 {dataset_name.upper()} 数据集下的模型权重。"
                    ),
                    "checkpoint_metadata": {
                        "path": str(self.compatible_checkpoint["path"]),
                        "epoch": checkpoint.get("epoch"),
                        "metrics": checkpoint.get("metrics", {}),
                    },
                }
            except Exception as exc:
                result = self._demo_node_scores(
                    window,
                    adjacency,
                    float(self.config.get("demo_threshold_quantile", 0.9)),
                )
                result["mode_detail"] += f" 自动回退原因: {exc}"

        if result is None:
            result = self._demo_node_scores(
                window,
                adjacency,
                float(self.config.get("demo_threshold_quantile", 0.9)),
            )

        payload = {
            **result,
            "window": window,
            "processed_data": processed,
            "adjacency_matrix": adjacency,
            "window_index": window_index,
            "num_windows": len(windows),
        }
        if mode == "auto":
            self._inference_cache[cache_key] = payload
        return payload

    def feature_names(self, dataset_name: str, num_features: int) -> List[str]:
        if dataset_name.upper() == "ICAD":
            raw_path = self.project_root / "data" / "datasets" / "icad" / "dataSet.csv"
            if raw_path.exists():
                import pandas as pd
                df = pd.read_csv(raw_path, nrows=1)
                drop_cols = [col for col in ["Date", "SystemRecoveryTime"] if col in df.columns]
                names = [col for col in df.columns if col not in drop_cols]
                if len(names) >= num_features:
                    return names[:num_features]
        return [f"Factor {idx}" for idx in range(num_features)]

    def run_detection(
        self,
        dataset_name: str,
        split: str,
        window_index: int,
        look_window: int,
        stride_window: int,
        topk: int,
        mode: str = "auto",
        quick_test: bool = False,
    ) -> Dict:
        detection = self._detect_single_window(
            dataset_name=dataset_name,
            split=split,
            window_index=window_index,
            look_window=look_window,
            stride_window=stride_window,
            mode=mode,
            quick_test=quick_test,
        )
        window = detection["window"]
        num_features = int(window["node_features"].shape[1])
        feature_names = self.feature_names(dataset_name, num_features)
        scores = detection["scores"].detach().cpu()
        predictions = detection["predictions"].detach().cpu()
        latest_values = window["node_features"][-1].detach().cpu()
        topk = min(topk, scores.numel())
        top_indices = torch.topk(scores, k=topk).indices.tolist()
        top_nodes = []
        for idx in top_indices:
            top_nodes.append(
                {
                    "node_id": int(idx),
                    "node_name": feature_names[idx] if idx < len(feature_names) else f"Factor {idx}",
                    "score": float(scores[idx].item()),
                    "is_anomalous": bool(predictions[idx].item() > 0.5),
                    "latest_value": float(latest_values[idx].item()),
                }
            )

        history_scores = []
        split_windows = detection["processed_data"][split]
        for hist_idx, _ in enumerate(split_windows[: detection["window_index"] + 1]):
            hist_detection = self._detect_single_window(
                dataset_name=dataset_name,
                split=split,
                window_index=hist_idx,
                look_window=look_window,
                stride_window=stride_window,
                mode=mode,
                quick_test=quick_test,
            )
            history_scores.append(hist_detection["scores"].detach().cpu())

        return {
            "dataset_name": dataset_name.upper(),
            "split": split,
            "mode": detection["mode"],
            "mode_detail": detection["mode_detail"],
            "window": window,
            "window_index": detection["window_index"],
            "num_windows": detection["num_windows"],
            "feature_names": feature_names,
            "node_scores": scores,
            "predictions": predictions,
            "threshold": float(detection["threshold"]),
            "top_nodes": top_nodes,
            "history_scores": history_scores,
            "processed_data": detection["processed_data"],
            "adjacency_matrix": detection["adjacency_matrix"],
        }

    def dump_debug_snapshot(self, payload: Dict, save_path: Path) -> None:
        serializable = {
            "dataset_name": payload["dataset_name"],
            "split": payload["split"],
            "mode": payload["mode"],
            "mode_detail": payload["mode_detail"],
            "window_index": payload["window_index"],
            "threshold": payload["threshold"],
            "top_nodes": payload["top_nodes"],
        }
        save_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
