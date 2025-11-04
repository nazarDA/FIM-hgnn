# scripts/forward_embed.py
from __future__ import annotations
import torch
from pprint import pprint

from src.data.dataset import HypergraphDataset
from src.models.hgnn import HGNN

def main(device: str = "cpu"):
    # 1) load dataset
    ds = HypergraphDataset(processed_dir="data/processed",
                           groups=("rawjson", "attribute")).to_device(device)
    info = ds.summary()
    print("\n=== DATASET (short) ===")
    pprint({
        "num_nodes": info["num_nodes"],
        "num_edges": info["num_edges"],
        "groups": {k: {"nnz": v["nnz"]} for k, v in info["groups"].items()},
        "node_features_shape": info["node_features_shape"],
        "labels": info.get("label_names", []),
    })

    # 2) model
    in_dim  = ds.node_features.shape[1]   # (deg_total, deg_rawjson, deg_attribute) -> 3
    hid_dim = 64
    out_dim = 64
    model = HGNN(in_dim, hid_dim, out_dim,
                 groups=["rawjson", "attribute"],
                 num_layers=2, dropout=0.2).to(device)

    # 3) forward (tanpa training dulu)
    model.eval()
    with torch.no_grad():
        Z = model(ds.node_features, {g: ds.get_group_coo(g) for g in ["rawjson", "attribute"]})
    print(f"\nEmbedding shape: {tuple(Z.shape)}")  # (N, 64)

    # 4) sanity: statistik singkat
    z_mean = Z.mean(dim=0).abs().mean().item()
    z_std  = Z.std(dim=0).mean().item()
    print(f"Embedding stats: mean(|μ|)={z_mean:.4f}, mean(σ)={z_std:.4f}")

    # 5) contoh: ambil 5 node pertama
    print("Sample rows (5):")
    print(Z[:5].cpu())

    print("\n[OK] Forward HGNN selesai.")

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    main(dev)
