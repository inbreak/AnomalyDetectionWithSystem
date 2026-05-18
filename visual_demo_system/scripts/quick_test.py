from __future__ import annotations

import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
APP_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = APP_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visual_demo_system.pipeline import DemoPipeline  # noqa: E402


def main():
    pipeline = DemoPipeline(APP_ROOT / "configs" / "demo_config.yaml")
    result = pipeline.run(
        dataset_name="ICAD",
        split="test",
        window_index=0,
        look_window=6,
        stride_window=3,
        topk=8,
        prediction_steps=3,
        chapter3_mode="auto",
        chapter4_mode="auto",
        quick_test=True,
    )
    summary = {
        "dataset": result["dataset_summary"]["name"],
        "chapter3_mode": result["chapter3"]["mode"],
        "chapter4_mode": result["chapter4"]["mode"],
        "artifact_dir": result.get("artifact_dir"),
        "top_anomaly_node": result["chapter3"]["top_nodes"][0],
        "top_future_node": result["chapter4"]["predicted_nodes"][0],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
