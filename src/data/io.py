# src/data/io.py
from __future__ import annotations
import json, pandas as pd
from typing import Dict, Any

def load_json_node2feats(path: str) -> Dict[str, list]:
    """Load mapping: node_id -> list of feature ids.
    Semua ID dipaksa string agar konsisten."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # paksa string
    clean = {str(k): [str(x) for x in v] for k, v in data.items()}
    return clean

def load_csv_labels(path: str, id_col: str, group_col: str) -> pd.DataFrame:
    """Load CSV label kelompok. Paksa kolom id ke string agar join aman."""
    df = pd.read_csv(path, dtype={id_col: str})
    if group_col not in df.columns:
        raise ValueError(f"Kolom {group_col} tidak ada di CSV")
    if id_col not in df.columns:
        raise ValueError(f"Kolom {id_col} tidak ada di CSV")
    df = df[[id_col, group_col]].dropna().drop_duplicates()
    df[group_col] = df[group_col].astype(str)
    return df.rename(columns={id_col: "node_id", group_col: "group"})
