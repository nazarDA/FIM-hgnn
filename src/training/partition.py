# src/training/partition.py
from __future__ import annotations
import numpy as np
from typing import Dict, List, Sequence, Tuple
from scipy import sparse
import torch

# ---------- slicing util ----------

def slice_rows(m: sparse.csr_matrix, rows: np.ndarray) -> sparse.csr_matrix:
    """Ambil baris-baris tertentu dari matriks sparse (kolom tetap global)."""
    if not sparse.isspmatrix_csr(m):
        m = m.tocsr()
    return m[rows, :]

def scipy_edge_dropout(H: sparse.csr_matrix, p: float, seed: int | None = None) -> sparse.csr_matrix:
    """Drop sebagian entri H (node-edge incidence) -> simulasi hilangnya koneksi."""
    if p <= 0.0:
        return H
    rng = np.random.default_rng(seed)
    Hc = H.tocoo(copy=True)
    mask = rng.random(Hc.nnz) >= p
    return sparse.csr_matrix((Hc.data[mask], (Hc.row[mask], Hc.col[mask])), shape=H.shape)

def torch_coo_from_scipy(m: sparse.csr_matrix) -> torch.Tensor:
    m = m.tocoo()
    idx = np.vstack((m.row, m.col)).astype(np.int64)
    val = m.data.astype(np.float32)
    t = torch.sparse_coo_tensor(
        torch.from_numpy(idx),
        torch.from_numpy(val),
        torch.Size(m.shape),
        dtype=torch.float32,
    )
    return t.coalesce()

def feature_dropout(X: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0.0:
        return X
    if X.is_sparse:
        raise ValueError("Feature dropout expects dense features.")
    mask = (torch.rand_like(X) >= p).float()
    return X * mask

# ---------- partitioning ----------

def build_partitions_by_kmeans(
    node_features: np.ndarray, n_parts: int, seed: int = 42
) -> List[np.ndarray]:
    """
    Partisi node pakai KMeans atas fitur ringan (contoh: derajat).
    Kalau sklearn tidak tersedia, fallback ke random.
    """
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_parts, n_init=10, random_state=seed)
        labels = km.fit_predict(node_features)
    except Exception:
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, n_parts, size=node_features.shape[0])
    parts = [np.where(labels == i)[0].astype(np.int64) for i in range(n_parts)]
    # pastikan tidak ada partisi kosong; kalau ada, bagi ulang secara random
    for i, p in enumerate(parts):
        if p.size == 0:
            # ambil acak sejumlah ~N/n_parts
            N = node_features.shape[0]
            take = max(1, N // n_parts)
            parts[i] = np.random.choice(N, size=take, replace=False).astype(np.int64)
    return parts

def build_random_partitions(N: int, n_parts: int, seed: int = 42) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    return np.array_split(perm, n_parts)

# ---------- views (augmentations) ----------

def make_two_views_for_partition(
    rows: np.ndarray,
    H_scipy: Dict[str, sparse.csr_matrix],
    X_dense: torch.Tensor,
    edge_drop_p: float,
    feat_drop_p: float,
    seed: int,
):
    """
    Ambil subgraph baris=rows (kolom tetap global) -> buat dua views:
    - View A & B: edge dropout + feature dropout
    """
    rng1 = seed
    rng2 = seed + 12345

    H_part = {g: slice_rows(H, rows) for g, H in H_scipy.items()}

    H_A = {g: scipy_edge_dropout(H, edge_drop_p, rng1) for g, H in H_part.items()}
    H_B = {g: scipy_edge_dropout(H, edge_drop_p, rng2) for g, H in H_part.items()}

    H_A_torch = {g: torch_coo_from_scipy(H) for g, H in H_A.items()}
    H_B_torch = {g: torch_coo_from_scipy(H) for g, H in H_B.items()}

    X_part = X_dense[rows]
    XA = feature_dropout(X_part, feat_drop_p)
    XB = feature_dropout(X_part, feat_drop_p)

    return (H_A_torch, XA), (H_B_torch, XB)
