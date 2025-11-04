# src/infmax/fair_greedy.py
from __future__ import annotations
from typing import Dict, Iterable, List, Tuple
import os, json, numpy as np
from scipy import sparse

from src.infmax.simulate import load_processed, simulate_ic
from src.data.dataset import HypergraphDataset

def equity_deviation(active_counts: Dict[str, int], targets: Dict[str, float]) -> float:
    """
    L1 deviasi proporsi aktual vs target. Lebih kecil = lebih adil.
    active_counts: {"company": n, ...}
    targets: {"company": 0.28, ...}
    """
    tot = sum(active_counts.values()) + 1e-9
    dev = 0.0
    for g, t in targets.items():
        p = active_counts.get(g, 0) / tot
        dev += abs(p - t)
    return float(dev)

def estimate_fairness(
    labels: np.ndarray, label_names: List[str], seeds: Iterable[int],
) -> Dict[str, int]:
    """Hitung jumlah seed per label (proxy untuk komposisi awal)."""
    counts = {name: 0 for name in label_names}
    for s in seeds:
        li = labels[s]
        if li >= 0:
            counts[label_names[li]] += 1
    return counts

def greedy_select(
    processed_dir: str = "data/processed",
    embeddings_path: str = "runs/embeddings.npy",
    k: int = 50,
    p_base: float = 0.05,
    steps: int = 3,
    mc: int = 64,
    lam_equity: float = 0.5,
    gamma_overlap: float = 0.0,       # placeholder if later you add overlap penalty
    candidate_top_by_degree: int = 2000,
    seed: int = 42,
) -> Tuple[List[int], Dict[str, float]]:
    """
    Greedy dengan skor:
       score(u | S) = ΔSpread - λ * ΔEquityDeviation  - γ * OverlapProxy
    """
    # Load artefak
    H_raw, deg_e, p_edge_vec = load_processed(processed_dir)
    ds = HypergraphDataset(processed_dir, groups=("rawjson","attribute"))
    degrees = ds.degrees().cpu().numpy()

    # Equity targets & label info
    with open(os.path.join(processed_dir, "equity_targets.json"), "r", encoding="utf-8") as f:
        equity_targets = json.load(f)
    label_names = ds.label_names
    labels = ds.node_labels.cpu().numpy()

    # Embeddings (optional untuk pelengkap info)
    Z = np.load(embeddings_path) if os.path.exists(embeddings_path) else None

    # Kandidat = top-N by degree (cepat dan kuat sebagai baseline)
    cand_idx = np.argsort(-degrees)[:candidate_top_by_degree].astype(np.int64)

    rng = np.random.default_rng(seed)
    selected: List[int] = []
    best_spread = 0.0
    current_equity = equity_deviation(estimate_fairness(labels, label_names, selected), equity_targets)

    for it in range(k):
        best_gain = -1e18
        best_u = None
        # (opsional) bisa acak sebagian kandidat agar cepat
        # sample_k = min(400, len(cand_idx))
        # subset = rng.choice(cand_idx, size=sample_k, replace=False)
        subset = cand_idx

        for u in subset:
            if u in selected:
                continue
            trial_seeds = selected + [int(u)]

            # ΔSpread
            spread_u = simulate_ic(H_raw, p_edge_vec, trial_seeds, p_base=p_base, steps=steps, mc=mc, rng_seed=seed+it)
            delta_spread = spread_u - best_spread

            # ΔEquity
            eq_counts = estimate_fairness(labels, label_names, trial_seeds)
            eq_dev = equity_deviation(eq_counts, equity_targets)
            delta_eq = eq_dev - current_equity  # >0 berarti makin tidak adil

            # skor total
            score = delta_spread - lam_equity * delta_eq

            if score > best_gain:
                best_gain = score
                best_u = u
                best_trial_spread = spread_u
                best_trial_eq = eq_dev

        # commit pilihan terbaik iterasi ini
        selected.append(int(best_u))
        best_spread = best_trial_spread
        current_equity = best_trial_eq

        # hilangkan dari kandidat
        cand_idx = cand_idx[cand_idx != best_u]

        print(f"[GREEDY] it={it+1:02d}  pick={best_u}  spread={best_spread:.1f}  equity_dev={current_equity:.4f}")

    # ringkasan
    final_counts = estimate_fairness(labels, label_names, selected)
    result = {
        "final_spread": float(best_spread),
        "final_equity_dev": float(current_equity),
        "selected_k": int(len(selected)),
        "label_breakdown": final_counts,
    }
    return selected, result
