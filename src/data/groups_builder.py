# src/data/groups_builder.py
from __future__ import annotations
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
from .utils_data import invert_node2feats, clean_edges, index_nodes_edges, build_incidence, entropy_of_counts

def build_group_rawjson(node2feats: Dict[str, List[str]],
                        drop_singleton=True, cap_percentile=99.0
                        ) -> Dict[str, List[str]]:
    feat2nodes = invert_node2feats(node2feats)
    return clean_edges(feat2nodes, drop_singleton, cap_percentile)

def build_group_attribute(node2group: Dict[str, str],
                          drop_singleton=True, cap_percentile=99.0
                          ) -> Dict[str, List[str]]:
    g2nodes = defaultdict(list)
    for n, g in node2group.items():
        g2nodes[str(g)].append(str(n))
    return clean_edges(dict(g2nodes), drop_singleton, cap_percentile)

def edge_entropy_by_group(edge2nodes: Dict[str, List[str]],
                          node2group: Dict[str, str]) -> Dict[str, float]:
    """Entropy of group composition per hyperedge (feature for edges)."""
    out = {}
    for e, nodes in edge2nodes.items():
        counts = defaultdict(int)
        for n in nodes:
            g = node2group.get(n, None)
            if g is not None:
                counts[g] += 1
        out[e] = entropy_of_counts(list(counts.values()))
    return out

def group_stats(edge2nodes: Dict[str, List[str]]) -> Tuple[int, dict]:
    sizes = [len(v) for v in edge2nodes.values()]
    if not sizes:
        return 0, {}
    stats = {
        "num_edges": len(sizes),
        "min": int(np.min(sizes)),
        "p25": float(np.percentile(sizes, 25)),
        "median": float(np.median(sizes)),
        "mean": float(np.mean(sizes)),
        "p75": float(np.percentile(sizes, 75)),
        "p95": float(np.percentile(sizes, 95)),
        "max": int(np.max(sizes)),
    }
    return len(sizes), stats

def compute_equity_targets(node2group: Dict[str, str]) -> Dict[str, float]:
    """Target share per group = population composition."""
    from collections import Counter
    cnt = Counter(node2group.values())
    total = sum(cnt.values())
    return {g: c/total for g, c in cnt.items()}
