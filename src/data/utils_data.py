# src/data/utils_data.py
from __future__ import annotations
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
import json, os
from scipy import sparse

def invert_node2feats(node2feats: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """node->features  ==> feature->nodes (rawjson hyperedges)"""
    feat2nodes = defaultdict(list)
    for nid, feats in node2feats.items():
        # unique per node to avoid duplicates in one hyperedge
        for f in set(feats):
            feat2nodes[str(f)].append(str(nid))
    return dict(feat2nodes)

def clean_edges(edge2nodes: Dict[str, List[str]],
                drop_singleton: bool = True,
                cap_percentile: float = 99.0
                ) -> Dict[str, List[str]]:
    """Remove |e|<2 and cap overly large hyperedges (> percentile)."""
    sizes = [len(set(v)) for v in edge2nodes.values()]
    if not sizes:
        return {}
    cap = np.percentile(sizes, cap_percentile) if cap_percentile else None
    cap = int(cap) if cap else None

    cleaned = {}
    for eid, nodes in edge2nodes.items():
        uniq = list(dict.fromkeys(nodes))             # preserve order, dedup
        if drop_singleton and len(uniq) < 2:
            continue
        if cap and len(uniq) > cap:
            uniq = uniq[:cap]
        cleaned[eid] = uniq
    return cleaned

def index_nodes_edges(edge2nodes: Dict[str, List[str]]
                      ) -> Tuple[dict, dict, dict]:
    """Create contiguous indices for nodes and edges; return maps."""
    all_nodes = set()
    for nodes in edge2nodes.values():
        all_nodes.update(nodes)
    node_list = sorted(all_nodes)
    edge_list = sorted(edge2nodes.keys())

    node2idx = {n:i for i,n in enumerate(node_list)}
    edge2idx = {e:i for i,e in enumerate(edge_list)}
    return node2idx, edge2idx, {"num_nodes": len(node_list), "num_edges": len(edge_list)}

def build_incidence(edge2nodes: Dict[str, List[str]],
                    node2idx: dict, edge2idx: dict
                    ) -> sparse.csr_matrix:
    """Build sparse incidence matrix H (|V| x |E|), H[v,e]=1 if v in e."""
    rows, cols = [], []
    for e, nodes in edge2nodes.items():
        eidx = edge2idx[e]
        for n in nodes:
            rows.append(node2idx[n])
            cols.append(eidx)
    data = np.ones(len(rows), dtype=np.float32)
    H = sparse.csr_matrix((data, (rows, cols)),
                          shape=(len(node2idx), len(edge2idx)))
    return H

def save_npz_np(out_dir: str, group_name: str, H: sparse.csr_matrix,
                edge_features: dict | None = None):
    os.makedirs(out_dir, exist_ok=True)
    from scipy.sparse import save_npz
    save_npz(os.path.join(out_dir, f"H_{group_name}.npz"), H)
    if edge_features is not None:
        with open(os.path.join(out_dir, f"edgefeat_{group_name}.json"), "w", encoding="utf-8") as f:
            json.dump(edge_features, f)

def entropy_of_counts(counts: List[int]) -> float:
    """Shannon entropy of counts list."""
    s = float(sum(counts))
    if s <= 0: return 0.0
    p = [c/s for c in counts if c>0]
    return float(-sum(pi*np.log2(pi) for pi in p))
