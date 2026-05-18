from __future__ import annotations

from typing import Dict, List


def build_window_summary(window: Dict, feature_names: List[str]) -> Dict:
    timestamps = window["timestamps"].tolist()
    return {
        "window_id": int(window.get("window_id", 0)),
        "start_idx": int(window.get("start_idx", 0)),
        "end_idx": int(window.get("end_idx", 0)),
        "window_length": int(window["node_features"].shape[0]),
        "num_nodes": int(window["node_features"].shape[1]),
        "timestamps": timestamps,
        "feature_preview": feature_names[: min(10, len(feature_names))],
    }


def build_window_selector_labels(windows: List[Dict]) -> List[str]:
    labels = []
    for idx, window in enumerate(windows):
        labels.append(
            f"{idx}: window={window.get('window_id', idx)} "
            f"[{window.get('start_idx', 0)}-{window.get('end_idx', 0)}]"
        )
    return labels
