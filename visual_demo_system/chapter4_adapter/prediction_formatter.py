from __future__ import annotations

from typing import Dict, List

import pandas as pd


def format_prediction_table(predicted_nodes: List[Dict]) -> pd.DataFrame:
    rows = []
    for rank, item in enumerate(predicted_nodes, start=1):
        rows.append(
            {
                "Rank": rank,
                "Node ID": item["node_id"],
                "Node": item["node_name"],
                "Predicted Risk": item["score"],
                "Current Score": item["current_score"],
            }
        )
    return pd.DataFrame(rows)
