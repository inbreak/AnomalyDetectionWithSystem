from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd


@dataclass
class DatasetInfo:
    name: str
    path: str
    file_type: str
    num_rows: int
    num_features: int
    has_labels: bool
    time_range: str
    notes: str
    feature_names: List[str]


class DatasetRepository:
    """Scans the local thesis project for demo-eligible datasets."""

    def __init__(self, project_paths: Dict):
        self.chapter3_root = Path(project_paths["chapter3_root"])
        self._datasets = self._build_catalog()

    def _build_catalog(self) -> Dict[str, DatasetInfo]:
        catalog: Dict[str, DatasetInfo] = {}

        icad_path = self.chapter3_root / "data" / "datasets" / "icad" / "dataSet.csv"
        if icad_path.exists():
            df = pd.read_csv(icad_path)
            drop_cols = [col for col in ["Date", "SystemRecoveryTime"] if col in df.columns]
            feature_names = [col for col in df.columns if col not in drop_cols]
            catalog["ICAD"] = DatasetInfo(
                name="ICAD",
                path=str(icad_path),
                file_type="csv",
                num_rows=len(df),
                num_features=len(feature_names),
                has_labels=False,
                time_range=f"0 - {len(df) - 1}",
                notes="当前仓库中的产业链风险因素数据，第三章主展示数据。",
                feature_names=feature_names,
            )

        wadi_path = self.chapter3_root / "data" / "datasets" / "wadi" / "WADI_14days_new.csv"
        if wadi_path.exists():
            df = pd.read_csv(wadi_path, nrows=10)
            feature_names = [col for col in df.columns if str(col).lower() not in {"row", "timestamp", "date", "time"}]
            catalog["WADI"] = DatasetInfo(
                name="WADI",
                path=str(wadi_path),
                file_type="csv",
                num_rows=self._safe_count_rows(wadi_path),
                num_features=len(feature_names),
                has_labels=True,
                time_range="see raw file index",
                notes="项目内 WADI 数据，可用于第三章异常识别演示；第四章预测默认走 demo fallback。",
                feature_names=feature_names,
            )

        swat_candidates = [
            self.chapter3_root / "data" / "raw" / "SWaT_Dataset.csv",
            self.chapter3_root / "data" / "raw" / "SWaT_Dataset.xlsx",
        ]
        swat_path = next((path for path in swat_candidates if path.exists()), None)
        if swat_path is not None:
            try:
                if swat_path.suffix.lower() == ".csv":
                    df = pd.read_csv(swat_path, nrows=10, low_memory=False, encoding_errors="ignore")
                    num_rows = self._safe_count_rows(swat_path)
                else:
                    df = pd.read_excel(swat_path, nrows=10)
                    num_rows = -1
                feature_names = [col for col in df.columns if str(col).lower() not in {"timestamp", "normal/attack"}]
            except Exception:
                feature_names = [f"feature_{idx}" for idx in range(51)]
                num_rows = -1
            catalog["SWAT"] = DatasetInfo(
                name="SWAT",
                path=str(swat_path),
                file_type=swat_path.suffix.lower().lstrip("."),
                num_rows=num_rows,
                num_features=len(feature_names),
                has_labels=True,
                time_range="see raw file index",
                notes="项目内 SWAT 数据，可用于第三章异常识别演示；第四章预测默认走 demo fallback。",
                feature_names=feature_names,
            )

        return catalog

    @staticmethod
    def _safe_count_rows(path: Path) -> int:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return max(sum(1 for _ in f) - 1, 0)

    def list_datasets(self) -> List[str]:
        return list(self._datasets.keys())

    def get_dataset_info(self, name: str) -> DatasetInfo:
        key = name.upper()
        if key not in self._datasets:
            raise KeyError(f"Dataset not found: {name}")
        return self._datasets[key]

    def dataset_summary(self, name: str) -> Dict:
        info = self.get_dataset_info(name)
        return {
            "name": info.name,
            "path": info.path,
            "file_type": info.file_type,
            "num_rows": info.num_rows,
            "num_features": info.num_features,
            "has_labels": info.has_labels,
            "time_range": info.time_range,
            "notes": info.notes,
        }
