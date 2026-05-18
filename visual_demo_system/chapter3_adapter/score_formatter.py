from __future__ import annotations

from typing import Dict, List

import pandas as pd


def format_node_score_table(top_nodes: List[Dict]) -> pd.DataFrame:
    rows = []
    for rank, item in enumerate(top_nodes, start=1):
        rows.append(
            {
                "Rank": rank,
                "Node ID": item["node_id"],
                "Node": item["node_name"],
                "Anomaly Score": item["score"],
                "Is Anomalous": item["is_anomalous"],
                "Latest Value": item["latest_value"],
            }
        )
    return pd.DataFrame(rows)
