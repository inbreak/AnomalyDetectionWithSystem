from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visual_demo_system.chapter3_adapter.anomaly_detector import Chapter3AnomalyDetector
from visual_demo_system.chapter4_adapter.anomaly_predictor import Chapter4AnomalyPredictor
from visual_demo_system.data_adapters.icad_loader import DatasetRepository
from visual_demo_system.data_adapters.window_builder import build_window_summary
from visual_demo_system.graph_builder.temporal_graph_builder import build_window_graph


class DemoPipeline:
    """Coordinates Chapter 3 and Chapter 4 adapters for the visual demo."""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.dataset_repo = DatasetRepository(self.config["project_paths"])
        self.chapter3 = Chapter3AnomalyDetector(self.config["chapter3"], self.config["project_paths"])
        self.chapter4 = Chapter4AnomalyPredictor(self.config["chapter4"], self.config["project_paths"])
        self.output_root = Path(self.config["output"]["root_dir"])
        self.output_root.mkdir(parents=True, exist_ok=True)

    def list_datasets(self):
        return self.dataset_repo.list_datasets()

    def dataset_summary(self, name: str) -> Dict:
        return self.dataset_repo.dataset_summary(name)

    def run(
        self,
        dataset_name: str,
        split: str,
        window_index: int,
        look_window: int,
        stride_window: int,
        topk: int,
        prediction_steps: int,
        chapter3_mode: str = "auto",
        chapter4_mode: str = "auto",
        quick_test: bool = False,
    ) -> Dict:
        started = time.time()
        chapter3_payload = self.chapter3.run_detection(
            dataset_name=dataset_name,
            split=split,
            window_index=window_index,
            look_window=look_window,
            stride_window=stride_window,
            topk=topk,
            mode=chapter3_mode,
            quick_test=quick_test,
        )
        graph = build_window_graph(
            chapter3_payload["window"],
            chapter3_payload["feature_names"],
            chapter3_payload["node_scores"],
            focus_topk=topk,
        )
        chapter4_payload = self.chapter4.predict(
            chapter3_payload=chapter3_payload,
            prediction_steps=prediction_steps,
            topk=topk,
            mode=chapter4_mode,
        )
        window_summary = build_window_summary(chapter3_payload["window"], chapter3_payload["feature_names"])
        dataset_summary = self.dataset_summary(dataset_name)
        history_mean_scores = [float(scores.mean().item()) for scores in chapter3_payload["history_scores"]]

        result = {
            "dataset_summary": dataset_summary,
            "window_summary": window_summary,
            "chapter3": chapter3_payload,
            "chapter4": chapter4_payload,
            "history_mean_scores": history_mean_scores,
            "graph": graph,
            "runtime_seconds": time.time() - started,
        }

        if self.config["output"].get("save_run_artifacts", True):
            result["artifact_dir"] = str(self._save_artifacts(result))
        return result

    def _save_artifacts(self, payload: Dict) -> Path:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = self.output_root / "runs" / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "dataset": payload["dataset_summary"]["name"],
            "window_summary": payload["window_summary"],
            "chapter3_mode": payload["chapter3"]["mode"],
            "chapter4_mode": payload["chapter4"]["mode"],
            "chapter3_threshold": payload["chapter3"]["threshold"],
            "chapter3_top_nodes": payload["chapter3"]["top_nodes"],
            "chapter4_predicted_nodes": payload["chapter4"]["predicted_nodes"],
            "history_mean_scores": payload["history_mean_scores"],
            "future_mean_scores": payload["chapter4"]["overall_future"],
            "runtime_seconds": payload["runtime_seconds"],
        }
        (run_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        self.chapter3.dump_debug_snapshot(payload["chapter3"], run_dir / "chapter3_snapshot.json")
        (run_dir / "chapter4_snapshot.json").write_text(
            json.dumps(
                {
                    "mode": payload["chapter4"]["mode"],
                    "mode_detail": payload["chapter4"]["mode_detail"],
                    "event_count": payload["chapter4"].get("event_count", 0),
                    "predicted_nodes": payload["chapter4"]["predicted_nodes"],
                    "overall_future": payload["chapter4"]["overall_future"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return run_dir
