# src/data/dataset.py
from __future__ import annotations
import os, json
from typing import Dict, List, Tuple
import numpy as np
from scipy import sparse
import torch

# ---------- util ----------

def _load_sparse_npz(path: str) -> sparse.csr_matrix:
    m = sparse.load_npz(path)
    if not sparse.isspmatrix_csr(m):
        m = m.tocsr()
    return m

def _scipy_to_torch_coo(m: sparse.csr_matrix) -> torch.Tensor:
    """CSR SciPy -> COO torch.sparse_coo_tensor (float32, unnormalized)."""
    m = m.tocoo()
    indices = np.vstack((m.row, m.col)).astype(np.int64)
    values  = m.data.astype(np.float32)
    shape   = m.shape
    t = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        torch.Size(shape),
        dtype=torch.float32,
    )
    return t.coalesce()

def _sum_rows_by_cols(m: sparse.csr_matrix, cols: np.ndarray) -> np.ndarray:
    """Return per-row sum restricted to given set of column indices."""
    if len(cols) == 0:
        return np.zeros(m.shape[0], dtype=np.float32)
    # efficiently slice by columns and sum along axis=1
    sub = m[:, cols]
    return np.asarray(sub.sum(axis=1)).ravel().astype(np.float32)

# ---------- main dataset ----------

class HypergraphDataset:
    """
    Memuat seluruh artefak di data/processed/ dan menyiapkan:
      - H_total (torch sparse) untuk setiap grup (rawjson, attribute)
      - index kolom (edge) per grup (berdasarkan prefix di edge2idx)
      - fitur node sederhana: [deg_total, deg_rawjson, deg_attribute]
      - label kelompok node (diambil dari membership ke hyperedge 'attribute:*')
      - equity targets dalam urutan label_index
    """
    def __init__(self,
                 processed_dir: str = "data/processed",
                 groups: List[str] = ("rawjson", "attribute")):
        self.dir = processed_dir
        self.groups = list(groups)

        # ---- load core mapping ----
        with open(os.path.join(self.dir, "node2idx.json"), "r", encoding="utf-8") as f:
            self.node2idx: Dict[str, int] = json.load(f)
        with open(os.path.join(self.dir, "edge2idx.json"), "r", encoding="utf-8") as f:
            self.edge2idx: Dict[str, int] = json.load(f)

        self.num_nodes = len(self.node2idx)
        self.num_edges = len(self.edge2idx)

        # indeks kolom per grup (berdasarkan prefix "group:")
        self.group_colidx: Dict[str, np.ndarray] = {}
        for g in self.groups:
            cols = [idx for eid, idx in self.edge2idx.items() if eid.startswith(f"{g}:")]
            cols = np.array(sorted(cols), dtype=np.int64)
            self.group_colidx[g] = cols

        # ---- load incidence per grup ----
        # Catatan: setiap H_*.npz ber-shape (num_nodes, num_edges_global),
        # berisi entri hanya pada kolom milik grup tsb.
        self.H_scipy: Dict[str, sparse.csr_matrix] = {}
        self.H_torch: Dict[str, torch.Tensor] = {}
        for g in self.groups:
            H_path = os.path.join(self.dir, f"H_{g}.npz")
            H = _load_sparse_npz(H_path)
            assert H.shape[0] == self.num_nodes and H.shape[1] == self.num_edges, \
                f"Shape H_{g} tidak konsisten dengan mapping."
            self.H_scipy[g] = H
            self.H_torch[g] = _scipy_to_torch_coo(H)

        # ---- node degrees ----
        deg_total = np.zeros(self.num_nodes, dtype=np.float32)
        per_group_deg = {}
        for g in self.groups:
            cols = self.group_colidx[g]
            deg_g = _sum_rows_by_cols(self.H_scipy[g], cols)
            per_group_deg[g] = deg_g
            deg_total += deg_g

        # Node features sederhana: [deg_total, deg_rawjson, deg_attribute (jika ada)]
        feats = [deg_total]
        for g in ("rawjson", "attribute"):
            if g in per_group_deg:
                feats.append(per_group_deg[g])
        self.node_features = torch.from_numpy(np.stack(feats, axis=1))  # (N, F)

        # ---- label kelompok per node dari hyperedge attribute ----
        # Ambil daftar label (group names) dari prefix edge2idx "attribute:*"
        self.label_names: List[str] = []
        if "attribute" in self.groups:
            # mapping col -> label_name
            attr_cols = []
            for eid, idx in self.edge2idx.items():
                if eid.startswith("attribute:"):
                    label = eid.split("attribute:", 1)[1]
                    self.label_names.append(label)
                    attr_cols.append((idx, label))
            # urutkan label unik berdasarkan nama
            self.label_names = sorted(set(self.label_names))
            label_to_idx = {lab: i for i, lab in enumerate(self.label_names)}
            # bangun membership matriks (N x A) dari H_attribute pada kolom attribute saja
            cols_only = np.array([c for c, _ in attr_cols], dtype=np.int64)
            H_attr = self.H_scipy["attribute"][:, cols_only]
            # untuk setiap node, tentukan label dgn kolom edge yang berisi 1
            # asumsinya setiap node hanya ada pada satu edge atribut
            coo = H_attr.tocoo()
            # kumpulkan label_idx per node
            node_label_idx = np.full(self.num_nodes, fill_value=-1, dtype=np.int64)
            # jika ternyata ada >1 edge per node, pilih yang pertama (atau bisa diubah mayoritas)
            for r, c in zip(coo.row, coo.col):
                if node_label_idx[r] == -1:
                    node_label_idx[r] = c
            # map kolom c (0..A-1) ke label index global
            # kita butuh urutan label sesuai cols_only; ambil nama utk setiap col
            col_to_label = []
            # dapatkan mapping col index -> nama label-nya
            inv = {idx: lab for idx, lab in attr_cols}
            for col_idx in cols_only:
                col_to_label.append(inv[col_idx])
            # remap node_label_idx -> label_to_idx
            for i in range(self.num_nodes):
                c = node_label_idx[i]
                if c == -1:
                    # node tak punya label, tandai sebagai -1
                    continue
                lab = col_to_label[c]
                node_label_idx[i] = label_to_idx[lab]
            self.node_labels = torch.from_numpy(node_label_idx)  # (N,)
        else:
            self.label_names = []
            self.node_labels = torch.full((self.num_nodes,), -1, dtype=torch.long)

        # ---- equity targets dalam urutan self.label_names ----
        self.equity_targets = None
        eq_path = os.path.join(self.dir, "equity_targets.json")
        if os.path.exists(eq_path):
            with open(eq_path, "r", encoding="utf-8") as f:
                eq = json.load(f)  # dict name->share
            if self.label_names:
                vec = [float(eq.get(name, 0.0)) for name in self.label_names]
                s = sum(vec)
                self.equity_targets = torch.tensor(vec, dtype=torch.float32) / (s if s > 0 else 1.0)

    # ---------- helper API ----------
    def get_group_coo(self, name: str) -> torch.Tensor:
        return self.H_torch[name]

    def degrees(self) -> torch.Tensor:
        """Return (N, ) derajat total (sepanjang semua grup)."""
        return self.node_features[:, 0]

    def to_device(self, device: torch.device | str = "cpu"):
        """Kirim tensor ke device (in-place refs disimpan)."""
        dev = torch.device(device)
        for g in self.groups:
            self.H_torch[g] = self.H_torch[g].to(dev)
        self.node_features = self.node_features.to(dev)
        self.node_labels = self.node_labels.to(dev)
        if self.equity_targets is not None:
            self.equity_targets = self.equity_targets.to(dev)
        return self

    # ringkasan untuk debug
    def summary(self) -> Dict:
        info = {
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "groups": {},
            "node_features_shape": tuple(self.node_features.shape),
            "num_labels": len(self.label_names),
            "label_names": self.label_names,
        }
        for g in self.groups:
            H = self.H_scipy[g]
            info["groups"][g] = {
                "shape": tuple(H.shape),
                "nnz": int(H.nnz),
                "num_group_edges": int(len(self.group_colidx[g])),
            }
        if self.equity_targets is not None:
            info["equity_targets"] = self.equity_targets.cpu().numpy().tolist()
        return info
