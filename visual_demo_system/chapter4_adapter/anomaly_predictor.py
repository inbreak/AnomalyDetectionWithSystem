from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch


class Chapter4AnomalyPredictor:
    """Bridges Chapter 3 anomaly output to Chapter 4 forecasting logic."""

    def __init__(self, chapter4_config: Dict, project_paths: Dict):
        self.config = chapter4_config
        self.project_paths = project_paths
        self.chapter4_root = Path(project_paths["chapter4_root"])
        if str(self.chapter4_root) not in sys.path:
            sys.path.insert(0, str(self.chapter4_root))

        from stnh.data.dataset import DynamicGraphData  # noqa: WPS433
        from stnh.data.event_builder import EventBuilder, EventBuilderConfig  # noqa: WPS433
        from stnh.models.stnh import STNH  # noqa: WPS433

        self.DynamicGraphData = DynamicGraphData
        self.EventBuilder = EventBuilder
        self.EventBuilderConfig = EventBuilderConfig
        self.STNH = STNH
        self._real_model_cache = None
        self._node_names_cache = None

    def _load_node_names(self) -> List[str]:
        if self._node_names_cache is not None:
            return self._node_names_cache
        node_index_path = self.config.get("icad_node_index")
        if node_index_path and Path(node_index_path).exists():
            df = pd.read_csv(node_index_path, sep="\t")
            self._node_names_cache = df["raw_node_id"].astype(str).tolist()
        else:
            self._node_names_cache = [f"ICAD_Node_{idx}" for idx in range(61)]
        return self._node_names_cache

    def _build_dynamic_data(self, chapter3_payload: Dict):
        windows = chapter3_payload["processed_data"][chapter3_payload["split"]][: chapter3_payload["window_index"] + 1]
        history_scores = chapter3_payload["history_scores"]
        num_base_nodes = int(chapter3_payload["window"]["node_features"].shape[1])
        target_num_nodes = max(num_base_nodes, len(self._load_node_names()))
        static_adjacency = chapter3_payload["adjacency_matrix"].float().detach().cpu()
        src, dst = torch.where(static_adjacency > 0)
        node_level_edge_index = torch.stack([src.long(), dst.long()], dim=0) if src.numel() > 0 else torch.empty((2, 0), dtype=torch.long)

        graphs = []
        node_features = []
        anomaly_scores = []
        timestamps = []
        prev_counts = torch.zeros(target_num_nodes)
        cumulative_counts = torch.zeros(target_num_nodes)

        for idx, window in enumerate(windows):
            scores = history_scores[idx].float()
            padded_scores = torch.zeros(target_num_nodes)
            padded_scores[: scores.numel()] = scores
            active_mask = (padded_scores[: scores.numel()] >= torch.quantile(padded_scores[: scores.numel()], 0.75)).float()
            padded_active = torch.zeros(target_num_nodes)
            padded_active[: active_mask.numel()] = active_mask
            cumulative_counts += padded_active
            trend = padded_active - prev_counts

            latest_values = torch.zeros(target_num_nodes)
            latest_values[:num_base_nodes] = window["node_features"][-1].float()
            normalized_recency = padded_scores / (padded_scores.max() + 1e-6)
            feat = torch.stack(
                [
                    padded_active,
                    cumulative_counts,
                    latest_values.abs(),
                    padded_scores,
                    normalized_recency,
                    trend,
                ],
                dim=-1,
            ).float()
            feat = (feat - feat.mean(dim=0, keepdim=True)) / (feat.std(dim=0, keepdim=True) + 1e-6)
            graphs.append(
                {
                    "edge_index": node_level_edge_index.clone(),
                    "num_nodes": target_num_nodes,
                }
            )
            node_features.append(feat.detach().cpu())
            anomaly_scores.append(padded_scores.detach().cpu())
            timestamps.append(float(window["timestamps"][-1].item()))
            prev_counts = padded_active.clone()

        return self.DynamicGraphData(
            graphs=graphs,
            node_features=node_features,
            anomaly_scores=anomaly_scores,
            timestamps=timestamps,
            metadata={
                "dataset_name": chapter3_payload["dataset_name"],
                "prediction_horizon": float(self.config.get("prediction_horizon", 3.0)),
            },
        )

    def _real_checkpoint_available(self, dataset_name: str) -> bool:
        checkpoint_path = self.config.get("icad_checkpoint")
        return dataset_name.upper() == "ICAD" and bool(checkpoint_path) and Path(checkpoint_path).exists()

    def _load_real_model(self):
        if self._real_model_cache is not None:
            return self._real_model_cache
        checkpoint_path = Path(self.config["icad_checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_kwargs = dict(checkpoint["config"]["model"])
        model_kwargs.pop("max_history_events", None)
        self._real_model_cache = {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint": checkpoint,
            "model_kwargs": model_kwargs,
        }
        return self._real_model_cache

    @staticmethod
    def _build_future_event(
        node_id: int,
        event_time: float,
        anomaly_score: float,
        data,
        current_history: List[dict],
    ) -> Dict:
        time_idx = len(data.timestamps) - 1
        base_feature = data.node_features[time_idx][node_id].detach().clone()
        return {
            "node_id": int(node_id),
            "time": float(event_time),
            "time_idx": int(time_idx),
            "anomaly_score": float(anomaly_score),
            "node_feature": base_feature,
            "cascade_id": "demo_forecast",
            "parent_node_id": int(current_history[-1]["node_id"]) if current_history else None,
            "relative_time": float(event_time),
            "original_time": float(event_time),
        }

    def _real_forecast(self, chapter3_payload: Dict, dynamic_data, events: List[dict], prediction_steps: int, topk: int) -> Dict:
        model_bundle = self._load_real_model()
        checkpoint = model_bundle["checkpoint"]
        model = self.STNH(
            num_nodes=dynamic_data.num_nodes,
            feat_dim=dynamic_data.feat_dim,
            **model_bundle["model_kwargs"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        node_names = self._load_node_names()
        history = list(events)
        if len(history) < 2:
            raise RuntimeError("Not enough STNH history events to run real Chapter 4 forecasting.")

        overall_history = [float(scores.mean().item()) for scores in chapter3_payload["history_scores"]]
        overall_future = []
        future_scores = []
        future_steps = []
        current_history = history
        trace_summary = None

        for step_idx in range(prediction_steps):
            query_time = float(current_history[-1]["time"]) + 1.0
            node_pred = model.predict_nodes(
                history_events=current_history,
                data=dynamic_data,
                query_time=query_time,
                topk=topk,
            )
            node_scores = node_pred["node_scores"].detach().cpu()
            top_nodes = node_pred["topk_nodes"]
            target_node = int(top_nodes[0])
            time_pred = model.predict_time(
                history_events=current_history,
                data=dynamic_data,
                target_node=target_node,
            )
            pred_time = float(time_pred["pred_time"].item())
            pred_time = max(pred_time, float(current_history[-1]["time"]) + 1e-3)

            future_scores.append(node_scores)
            overall_future.append(float(node_scores.mean().item()))
            future_steps.append(
                {
                    "step": step_idx + 1,
                    "target_node": target_node,
                    "pred_time": pred_time,
                    "topk_nodes": [int(node_id) for node_id in top_nodes],
                }
            )

            if step_idx == 0:
                trace_summary = model.trace_sources(
                    history_events=current_history,
                    target_node=target_node,
                    target_time=pred_time,
                    data=dynamic_data,
                    topk_nodes=min(5, topk),
                    topk_paths=5,
                )

            appended_event = self._build_future_event(
                node_id=target_node,
                event_time=pred_time,
                anomaly_score=float(node_scores[target_node].item()),
                data=dynamic_data,
                current_history=current_history,
            )
            current_history = current_history + [appended_event]

        final_scores = future_scores[-1] if future_scores else dynamic_data.anomaly_scores[-1]
        base_scores = dynamic_data.anomaly_scores[-1]
        top_indices = torch.topk(final_scores, k=min(topk, final_scores.numel())).indices.tolist()
        predicted_nodes = []
        for idx in top_indices:
            predicted_nodes.append(
                {
                    "node_id": int(idx),
                    "node_name": node_names[idx] if idx < len(node_names) else f"ICAD_Node_{idx}",
                    "score": float(final_scores[idx].item()),
                    "current_score": float(base_scores[idx].item()),
                }
            )

        source_desc = ""
        if trace_summary and trace_summary.get("top_sources"):
            source_desc = ", ".join(
                f"{node_names[int(node_id)] if int(node_id) < len(node_names) else f'ICAD_Node_{int(node_id)}'}({score:.3f})"
                for node_id, score in trace_summary["top_sources"][:3]
            )
        explanation = (
            "系统使用第三章输出的历史异常分数序列构造事件，通过第四章异常预测的STNH推理链路，"
            f"并加载本地 ICAD STNH checkpoint `{Path(model_bundle['checkpoint_path']).name}` 进行节点预测和时间预测。"
            f" 未来首个高风险节点为 {predicted_nodes[0]['node_name']}，"
            f"首个预测发生时刻约为 {future_steps[0]['pred_time']:.3f}。"
        )
        if source_desc:
            explanation += f" 溯源解释显示主要历史影响源包括 {source_desc}。"

        return {
            "mode": "real_stnh_checkpoint",
            "mode_detail": (
                f"已接入/home/gxx/GraduationThesis/目录下的 STNH 异常预测代码与 {chapter3_payload['dataset_name']} 数据集下的模型权重。"
            ),
            "overall_history": overall_history,
            "overall_future": overall_future,
            "future_scores": future_scores,
            "predicted_nodes": predicted_nodes,
            "future_steps": future_steps,
            "trace_summary": trace_summary,
            "checkpoint_metadata": {
                "path": model_bundle["checkpoint_path"],
                "dataset_summary": checkpoint.get("dataset_summary", {}),
            },
            "explanation": explanation,
        }

    def _demo_forecast(
        self,
        chapter3_payload: Dict,
        prediction_steps: int,
        topk: int,
    ) -> Dict:
        history_scores = [scores.float() for scores in chapter3_payload["history_scores"]]
        current = history_scores[-1].clone()
        previous = history_scores[-2].clone() if len(history_scores) > 1 else current.clone()
        trend = current - previous
        adjacency = chapter3_payload["adjacency_matrix"].float()
        adjacency = adjacency / (adjacency.sum(dim=1, keepdim=True) + 1e-6)

        future_scores = []
        decay = float(self.config.get("future_decay", 0.68))
        trend_weight = float(self.config.get("trend_weight", 0.18))
        neighbor_weight = float(self.config.get("neighbor_weight", 0.14))

        state = current
        last_state = previous
        for _ in range(prediction_steps):
            positive_trend = torch.relu(state - last_state)
            neighbor = adjacency @ state
            next_state = torch.relu(decay * state + trend_weight * positive_trend + neighbor_weight * neighbor)
            future_scores.append(next_state.clone())
            last_state = state
            state = next_state

        overall_history = [float(scores.mean().item()) for scores in history_scores]
        overall_future = [float(scores.mean().item()) for scores in future_scores]
        final_scores = future_scores[-1] if future_scores else current
        top_indices = torch.topk(final_scores, k=min(topk, final_scores.numel())).indices.tolist()
        predicted_nodes = []
        names = chapter3_payload["feature_names"]
        for idx in top_indices:
            predicted_nodes.append(
                {
                    "node_id": int(idx),
                    "node_name": names[idx] if idx < len(names) else f"Factor {idx}",
                    "score": float(final_scores[idx].item()),
                    "current_score": float(current[idx].item()),
                }
            )

        explanation = (
            f"第四章演示流程已接入真实事件构造接口，共从第三章历史窗口中抽取 {len(history_scores)} 段异常分数序列。"
            f" 当前预测模块因缺少 {chapter3_payload['dataset_name']} 对应的 STNH 训练权重，"
            f"采用基于近期异常趋势和图邻域传播的 demo 预测。"
            f" 未来 {prediction_steps} 个窗口内风险最高的节点为 "
            f"{', '.join(item['node_name'] for item in predicted_nodes[: min(3, len(predicted_nodes))])}。"
        )

        return {
            "mode": "demo_fallback",
            "mode_detail": "已接入第四章真实事件构造代码，预测阶段使用图扩散 + 趋势平滑的 demo fallback。",
            "overall_history": overall_history,
            "overall_future": overall_future,
            "future_scores": future_scores,
            "predicted_nodes": predicted_nodes,
            "explanation": explanation,
        }

    def predict(self, chapter3_payload: Dict, prediction_steps: int, topk: int, mode: str = "auto") -> Dict:
        dynamic_data = self._build_dynamic_data(chapter3_payload)
        threshold_quantile = float(self.config.get("event_threshold_quantile", 0.9))
        event_builder = self.EventBuilder(self.EventBuilderConfig(threshold_mode="quantile", threshold_value=threshold_quantile))
        events = event_builder.build_events(dynamic_data)

        use_real = mode == "real" or (mode == "auto" and self._real_checkpoint_available(chapter3_payload["dataset_name"]))
        if use_real:
            try:
                result = self._real_forecast(chapter3_payload, dynamic_data, events, prediction_steps, topk)
                result["events"] = events
                result["event_count"] = len(events)
                result["dynamic_data"] = dynamic_data
                return result
            except Exception as exc:
                demo_result = self._demo_forecast(chapter3_payload, prediction_steps, topk)
                demo_result["mode_detail"] += f" 自动回退原因: {exc}"
                demo_result["events"] = events
                demo_result["event_count"] = len(events)
                demo_result["dynamic_data"] = dynamic_data
                return demo_result

        demo_result = self._demo_forecast(chapter3_payload, prediction_steps, topk)
        demo_result["events"] = events
        demo_result["event_count"] = len(events)
        demo_result["dynamic_data"] = dynamic_data
        return demo_result
