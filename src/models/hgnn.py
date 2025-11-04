# src/models/hgnn.py
from __future__ import annotations
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

def sparse_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply sparse COO (a) with dense/sparse (b) safely."""
    # a: (N x M) sparse, b: (M x D) dense
    return torch.sparse.mm(a, b)

class HGNNConv(nn.Module):
    """
    Satu layer message passing hypergraph (V->E->V) untuk SATU grup.
    - Input: X (N x F), H (N x E) sparse COO
    - Proses:
        E = D_e^-1 H^T X           (agregasi node->edge; rata-rata anggota)
        V = D_v^-1 H E W           (agregasi edge->node; rata-rata hyperedge)
    - Output: (N x F_out)
    """
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    @staticmethod
    def _degree_norm(H: torch.Tensor):
        # H: sparse (N x E)
        # deg_v: sum across edges per node; deg_e: sum across nodes per edge
        # gunakan coalesce supaya indices unique
        Hc = H.coalesce()
        idx = Hc.indices()
        val = Hc.values()
        N, E = Hc.shape

        # deg_v (N,): jumlah edge yang incident ke node v
        deg_v = torch.zeros(N, device=H.device, dtype=val.dtype)
        deg_v.scatter_add_(0, idx[0], val)

        # deg_e (E,): jumlah node dalam edge e
        deg_e = torch.zeros(E, device=H.device, dtype=val.dtype)
        deg_e.scatter_add_(0, idx[1], val)

        # hindari div0
        deg_v = torch.clamp(deg_v, min=1.0)
        deg_e = torch.clamp(deg_e, min=1.0)
        return deg_v, deg_e

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        # H: (N x E) sparse
        deg_v, deg_e = self._degree_norm(H)

        # Node -> Edge (mean)
        # H^T X : (E x N) @ (N x F) = (E x F)
        HX = sparse_mm(H.transpose(0,1), X)
        E_emb = HX / deg_e.unsqueeze(1)

        # Edge -> Node (mean)
        HE = sparse_mm(H, E_emb) / deg_v.unsqueeze(1)

        # Linear proj
        out = self.lin(HE)
        return out

class HGNN(nn.Module):
    """
    Multi-grup HGNN dengan adaptive fusion:
      - Untuk setiap grup g: apply HGNNConv_g
      - Fuse: weighted sum dengan bobot learnable w_g (softmax)
      - Stack beberapa layer
    """
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int,
                 groups: List[str], num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.groups = list(groups)
        self.num_layers = num_layers
        self.dropout = dropout

        # layer per grup per layer
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hid_dim]*(num_layers-1) + [out_dim]
        for l in range(num_layers):
            convs = nn.ModuleDict()
            for g in self.groups:
                convs[g] = HGNNConv(dims[l], dims[l+1])
            self.layers.append(convs)

        # fusion weights per layer (learnable)
        self.fusion_logits = nn.ParameterList([
            nn.Parameter(torch.zeros(len(self.groups))) for _ in range(num_layers)
        ])

        self.act = nn.ReLU()

    def forward(self, X: torch.Tensor, H: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = X
        for l, convs in enumerate(self.layers):
            fused = 0.0
            weights = torch.softmax(self.fusion_logits[l], dim=0)  # (G,)
            for gi, g in enumerate(self.groups):
                h_g = convs[g](h, H[g])           # (N x d)
                fused = fused + weights[gi] * h_g
            # nonlin + dropout (kecuali layer akhir)
            if l < self.num_layers - 1:
                fused = self.act(fused)
                fused = F.dropout(fused, p=self.dropout, training=self.training)
            h = fused
        return h  # embedding node (N x out_dim)
