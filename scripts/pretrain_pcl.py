# scripts/pretrain_pcl.py
from __future__ import annotations
import os, argparse, numpy as np, torch

from src.data.dataset import HypergraphDataset
from src.models.hgnn import HGNN
from src.training.pcl_trainer import PCLTrainer

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", type=str, default="data/processed")
    ap.add_argument("--out_dir", type=str, default="runs")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n_parts", type=int, default=32)
    ap.add_argument("--use_kmeans", action="store_true", default=True)
    ap.add_argument("--edge_drop", type=float, default=0.05)
    ap.add_argument("--feat_drop", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--out", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Load dataset
    ds = HypergraphDataset(args.processed_dir, groups=("rawjson","attribute"))
    ds = ds.to_device(args.device)

    # 2) Model
    in_dim = ds.node_features.shape[1]
    model = HGNN(in_dim, args.hid, args.out,
                 groups=["rawjson","attribute"],
                 num_layers=args.layers, dropout=0.2).to(args.device)

    # 3) Trainer
    trainer = PCLTrainer(
        model=model,
        H_scipy=ds.H_scipy,
        X_dense=ds.node_features,
        n_parts=args.n_parts,
        use_kmeans=args.use_kmeans,
        edge_drop_p=args.edge_drop,
        feat_drop_p=args.feat_drop,
        tau=args.tau,
        lr=args.lr,
        device=args.device,
        out_dir=args.out_dir,
        seed=42,
    )

    # 4) Train
    trainer.train(epochs=args.epochs)

    # 5) Inference full graph & save embeddings
    with torch.no_grad():
        Z = trainer.inference_full().cpu().numpy()   # (N, d)
    np.save(os.path.join(args.out_dir, "embeddings.npy"), Z)
    print(f"[SAVE] embeddings -> {os.path.join(args.out_dir, 'embeddings.npy')}  shape={Z.shape}")

if __name__ == "__main__":
    main()
