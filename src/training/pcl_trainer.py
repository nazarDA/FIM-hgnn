# src/training/pcl_trainer.py
from __future__ import annotations
from typing import Dict, List
import os, math, time, json
import numpy as np
import torch
import torch.nn.functional as F

from src.models.hgnn import HGNN
from src.training.partition import (
    build_partitions_by_kmeans, build_random_partitions,
    make_two_views_for_partition,
)

class PCLTrainer:
    """
    Partition-based Contrastive Learning untuk hypergraph embeddings.
    - Tiap epoch: iterasi partisi -> buat dua views -> forward -> NT-Xent loss.
    - Optimizer: Adam.
    - Simpan checkpoint & embedding fullgraph (inference) setelah training.
    """
    def __init__(
        self,
        model: HGNN,
        H_scipy: Dict[str, "scipy.sparse.csr_matrix"],
        X_dense: torch.Tensor,
        n_parts: int = 32,
        use_kmeans: bool = True,
        edge_drop_p: float = 0.05,
        feat_drop_p: float = 0.05,
        tau: float = 0.2,
        lr: float = 1e-3,
        device: str = "cpu",
        out_dir: str = "runs",
        seed: int = 42,
    ):
        self.model = model.to(device)
        self.H_scipy = H_scipy
        self.X = X_dense.to(device)
        self.N = X_dense.shape[0]
        self.device = torch.device(device)

        self.n_parts = n_parts
        self.edge_drop_p = edge_drop_p
        self.feat_drop_p = feat_drop_p
        self.tau = tau
        self.out_dir = out_dir
        self.seed = seed

        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(os.path.join(self.out_dir, "checkpoints"), exist_ok=True)

        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        # partisi
        if use_kmeans:
            feats_np = self.X.cpu().numpy()
            self.parts = build_partitions_by_kmeans(feats_np, n_parts, seed)
        else:
            self.parts = build_random_partitions(self.N, n_parts, seed)

    # ---------- loss ----------
    @staticmethod
    def _nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
        """
        NT-Xent (SimCLR): positives = (i from z1) vs (i from z2), negatives = others in the same batch.
        z1, z2: (B, d)
        """
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        B = z1.size(0)

        reps = torch.cat([z1, z2], dim=0)                     # (2B, d)
        sim = torch.mm(reps, reps.t())                        # (2B, 2B)
        # mask untuk meniadakan self-similarity
        mask = torch.eye(2*B, device=sim.device).bool()
        sim.masked_fill_(mask, -9e15)

        # logits untuk pasangan positif
        pos = torch.sum(z1 * z2, dim=1)                       # (B,)
        pos = torch.cat([pos, pos], dim=0)                    # (2B,)
        logits = sim / tau

        # target: untuk i di [0..B-1] cocok dengan j=i+B, dan sebaliknya
        targets = torch.arange(B, 2*B, device=sim.device)
        targets = torch.cat([targets, torch.arange(0, B, device=sim.device)], dim=0)

        loss = F.cross_entropy(logits, targets)
        return loss

    # ---------- training ----------
    def train(self, epochs: int = 5, log_every: int = 1):
        self.model.train()
        rng = np.random.default_rng(self.seed)

        for ep in range(1, epochs+1):
            t0 = time.time()
            losses = []

            # shuffle urutan partisi setiap epoch
            order = rng.permutation(len(self.parts))
            for pi in order:
                rows = self.parts[pi]
                (H_A, XA), (H_B, XB) = make_two_views_for_partition(
                    rows, self.H_scipy, self.X, self.edge_drop_p, self.feat_drop_p, seed=self.seed+pi+ep
                )
                # pindah device
                H_A = {g: H_A[g].to(self.device) for g in H_A}
                H_B = {g: H_B[g].to(self.device) for g in H_B}
                XA = XA.to(self.device); XB = XB.to(self.device)

                z1 = self.model(XA, H_A)
                z2 = self.model(XB, H_B)

                loss = self._nt_xent(z1, z2, self.tau)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

                losses.append(float(loss.item()))

            dt = time.time() - t0
            if ep % log_every == 0:
                print(f"[PCL] epoch {ep:02d} | loss={np.mean(losses):.4f} | time={dt:.1f}s")

        # simpan checkpoint
        ckpt_path = os.path.join(self.out_dir, "checkpoints", "pcl_hgnn.pt")
        torch.save({"state_dict": self.model.state_dict()}, ckpt_path)
        print(f"[SAVE] checkpoint -> {ckpt_path}")
    @torch.no_grad()
    def inference_full(self) -> torch.Tensor:
        """Hitung embedding untuk SELURUH graf (tanpa augmentasi)."""
        self.model.eval()
        # siapkan dict H dalam torch sparse COO
        from src.training.partition import torch_coo_from_scipy
        H_full = {g: torch_coo_from_scipy(H).to(self.device) for g, H in self.H_scipy.items()}
        Z = self.model(self.X.to(self.device), H_full)   # (N, d)
        return Z
