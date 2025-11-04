# src/infmax/simulate.py
from __future__ import annotations
from typing import Dict, Iterable, Tuple
import json, numpy as np
from scipy import sparse

# -------------------------
# Util: load processed artefacts
# -------------------------
def load_processed(
    processed_dir: str = "data/processed",
) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """
    Returns:
      H_raw (csr, N x E), deg_e (E,), p_edge (E,)  // p_edge = base prob per edge (bisa di-scale)
    """
    H_raw = sparse.load_npz(f"{processed_dir}/H_rawjson.npz").tocsr()

    # derajat hyperedge = ukuran edge
    deg_e = np.asarray(H_raw.sum(axis=0)).ravel().astype(np.int32)
    deg_e = np.maximum(deg_e, 1)

    # probabilitas dasar per edge (lebih kecil untuk edge besar)
    # p_edge[e] = p_base / deg_e[e]
    p_edge = 1.0 / deg_e  # base 1, nanti akan dikalikan oleh p_base

    # kalau ada fitur entropi untuk edge, skala p_edge (opsional)
    try:
        with open(f"{processed_dir}/edgefeat_rawjson.json", "r", encoding="utf-8") as f:
            ef = json.load(f)  # {"rawjson:<eid>": entropy}
        # susun ke urutan kolom global
        with open(f"{processed_dir}/edge2idx.json", "r", encoding="utf-8") as f:
            e2i = json.load(f)
        ent = np.zeros(H_raw.shape[1], dtype=np.float32)
        for k, v in ef.items():
            idx = e2i.get(k, None)
            if idx is not None:
                ent[idx] = float(v)
        # normalisasi [0,1]
        if ent.max() > 0:
            ent = ent / ent.max()
        # simpan sebagai faktor skala (1 + alpha*ent) → nanti dikalikan di simulate
        return H_raw, deg_e, p_edge * (1.0 + ent)  # NOTE: ent dimasukkan
    except Exception:
        return H_raw, deg_e, p_edge

# -------------------------
# Hypergraph IC via incidence matrix
# -------------------------
def simulate_ic(
    H_raw: sparse.csr_matrix,
    p_edge_vec: np.ndarray,
    seeds: Iterable[int],
    p_base: float = 0.05,
    steps: int = 3,
    mc: int = 64,
    rng_seed: int = 42,
) -> float:
    """
    Independent Cascade di hypergraph (aproksimasi cepat & vektorisasi).
    - Aktivasi node disebar via edge.
    - Per edge e: peluang transmit q_e = 1 - (1 - p_e)^{k_e}, dengan k_e = #active di e.
    - Per node v: peluang aktif baru = 1 - ∏_{e incident v} (1 - q_e).
    - p_e = p_base * p_edge_vec[e]  (sudah termasuk penalti edge besar & bonus entropi).
    Returns: expected spread (rata-rata node aktif).
    """
    N, E = H_raw.shape
    H = H_raw.tocsr()
    p_edge = np.clip(p_base * p_edge_vec, 1e-6, 1.0 - 1e-6)

    # Precompute log(1 - p_e) untuk product
    log1m_p = np.log(1.0 - p_edge, dtype=np.float64)

    rng = np.random.default_rng(rng_seed)
    seeds = np.array(list(seeds), dtype=np.int64)

    spreads = []
    for rep in range(mc):
        active = np.zeros(N, dtype=np.int8)
        active[seeds] = 1

        for _ in range(steps):
            # k_e = (# active nodes) per edge = (H^T * active)
            k_e = H.transpose().dot(active).astype(np.int32)  # (E,)
            # q_e = 1 - (1 - p_e)^{k_e}
            q_e = 1.0 - np.exp(log1m_p * k_e)

            # Untuk setiap node: prod_e (1 - q_e) pada edge incident
            # log prod = sum_e H[v,e] * log(1-q_e)
            log1m_q = np.log(1.0 - q_e, dtype=np.float64)
            s = H.dot(log1m_q)                       # (N,)
            p_new = 1.0 - np.exp(s)                  # (N,)
            # jangan aktifkan node yang sudah aktif
            p_new = p_new * (1 - active)

            # sampling Bernoulli
            rand = rng.random(N)
            newly = (rand < p_new).astype(np.int8)
            if newly.sum() == 0:
                break
            active |= newly

        spreads.append(int(active.sum()))
    return float(np.mean(spreads))
