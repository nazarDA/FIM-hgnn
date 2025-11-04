# scripts/prepare_data.py
from __future__ import annotations
import os, json, yaml
from typing import Dict, List
from collections import defaultdict

# === import sebagai modul (lebih kebal daripada import nama fungsi) ===
from src.utils.seed import set_seed
import src.data.groups_builder as GB
from src.data.io import load_json_node2feats, load_csv_labels
from src.data.utils_data import (
    index_nodes_edges, build_incidence, save_npz_np
)

def main(cfg_path: str = "configs/default.yaml", seed: int = 42):
    set_seed(seed)

    # -------------------------
    # 0) Load config
    # -------------------------
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_json = cfg["paths"]["raw_json"]
    raw_csv  = cfg["paths"]["raw_csv"]
    out_dir  = cfg["paths"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    id_col   = cfg["schema"]["csv_id_col"]
    grp_col  = cfg["schema"]["csv_group_col"]

    drop_singleton = bool(cfg["build"]["drop_singleton_edges"])
    cap_p          = float(cfg["build"]["cap_edge_percentile"])
    keep_groups    = set(cfg["build"]["keep_groups"])

    top_preview    = int(cfg["log"]["print_top_edges"])

    # -------------------------
    # 1) LOAD data mentah
    # -------------------------
    node2feats = load_json_node2feats(raw_json)     # {node_id(str): [feat_id(str), ...]}
    labels_df  = load_csv_labels(raw_csv, id_col, grp_col)  # columns: node_id(str), group(str)

    # mapping awal dari CSV (mungkin mengandung node yang tidak ada di JSON)
    node2group_csv = dict(zip(labels_df["node_id"].tolist(),
                              labels_df["group"].tolist()))

    nodes_in_json      = set(node2feats.keys())
    nodes_with_label   = set(node2group_csv.keys())

    # -------------------------
    # 2) PERBAIKAN PENTING:
    #    HANYA pakai label untuk node yang ada di JSON.
    #    Lalu, beri UNK untuk node-JSON yang belum punya label.
    # -------------------------
    # filter ke irisan JSON∩CSV
    node2group: Dict[str, str] = {n: g for n, g in node2group_csv.items()
                                  if n in nodes_in_json}

    missing_json_nodes = nodes_in_json - set(node2group.keys())
    if missing_json_nodes:
        for n in missing_json_nodes:
            node2group[n] = "UNK"
        print(f"[INFO] Menandai {len(missing_json_nodes)} node JSON tanpa label sebagai 'UNK'.")

    # ringkasan sinkronisasi
    print(f"[SYNC] Node JSON: {len(nodes_in_json)} | Label CSV (sebelum filter): {len(nodes_with_label)} | "
          f"Label dipakai (setelah filter): {len(node2group) - len(missing_json_nodes)} | "
          f"UNK ditambahkan: {len(missing_json_nodes)}")

    # -------------------------
    # 3) BANGUN hyperedge groups
    #    - rawjson   : dari JSON (fitur->node) + pembersihan
    #    - attribute : dari page_type (satu hyperedge per kelompok) + pembersihan
    # -------------------------
    groups: Dict[str, Dict[str, List[str]]] = {}
    stats_all = {}

    if "rawjson" in keep_groups:
        g_raw = GB.build_group_rawjson(
            node2feats, drop_singleton=drop_singleton, cap_percentile=cap_p
        )
        groups["rawjson"] = g_raw
        _, st = GB.group_stats(g_raw)
        stats_all["rawjson"] = st
        print(f"[GROUP] rawjson -> {len(g_raw)} hyperedges "
              f"(size min/median/mean/max: {st['min']}/{st['median']}/{st['mean']:.2f}/{st['max']})")

    if "attribute" in keep_groups:
        # penting: node2group SUDAH difilter ke node JSON di langkah #2
        g_attr = GB.build_group_attribute(
            node2group, drop_singleton=drop_singleton, cap_percentile=cap_p
        )
        groups["attribute"] = g_attr
        _, st = GB.group_stats(g_attr)
        stats_all["attribute"] = st
        print(f"[GROUP] attribute -> {len(g_attr)} hyperedges "
              f"(size min/median/mean/max: {st['min']}/{st['median']}/{st['mean']:.2f}/{st['max']})")

    if not groups:
        raise RuntimeError("Tidak ada group yang dibangun. Cek 'keep_groups' di config.")

    # -------------------------
    # 4) INDEX global (gabungan semua grup)
    #    - prefix nama grup ke setiap edge id agar unik global
    # -------------------------
    all_edges = {}
    for name, e2n in groups.items():
        for e, nlist in e2n.items():
            all_edges[f"{name}:{e}"] = nlist

    node2idx, edge2idx, shape_info = index_nodes_edges(all_edges)
    print(f"[INDEX] num_nodes={shape_info['num_nodes']} | num_edges={shape_info['num_edges']}")

    # -------------------------
    # 5) BANGUN matriks insidensi per grup + fitur hyperedge (entropy komposisi kelompok)
    # -------------------------
    for name, e2n in groups.items():
        prefixed = {f"{name}:{e}": nlist for e, nlist in e2n.items()}
        H = build_incidence(prefixed, node2idx, edge2idx)

        # fitur hyperedge (opsional): entropi komposisi kelompok
        edge_entropy = GB.edge_entropy_by_group(prefixed, node2group)

        save_npz_np(out_dir, name, H, edge_entropy)
        print(f"[SAVE] H_{name}.npz  shape={H.shape}  nnz={H.nnz}  | edgefeat_{name}.json")

    # -------------------------
    # 6) Equity targets (komposisi populasi)
    # -------------------------
    equity_targets = GB.compute_equity_targets(node2group)

    with open(os.path.join(out_dir, "node2idx.json"), "w", encoding="utf-8") as f:
        json.dump(node2idx, f)
    with open(os.path.join(out_dir, "edge2idx.json"), "w", encoding="utf-8") as f:
        json.dump(edge2idx, f)
    with open(os.path.join(out_dir, "equity_targets.json"), "w", encoding="utf-8") as f:
        json.dump(equity_targets, f)

    # simpan statistik ringkas
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({
            "num_nodes": shape_info["num_nodes"],
            "num_edges": shape_info["num_edges"],
            "groups": stats_all
        }, f, indent=2)

    # -------------------------
    # 7) Preview beberapa hyperedge
    # -------------------------
    for name, e2n in groups.items():
        print(f"\n[Preview] {name}: {len(e2n)} hyperedges")
        shown = 0
        for e, nodes in e2n.items():
            print(f"  - {e} -> size={len(nodes)}")
            shown += 1
            if shown >= top_preview:
                break

    print("\n[Done] Data processed saved to:", out_dir)

if __name__ == "__main__":
    main()
