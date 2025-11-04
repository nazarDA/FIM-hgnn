# scripts/select_seeds.py
from __future__ import annotations
import os, json, argparse, numpy as np

from src.infmax.fair_greedy import greedy_select

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", type=str, default="data/processed")
    ap.add_argument("--embeddings", type=str, default="runs/embeddings.npy")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--p_base", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--mc", type=int, default=64)
    ap.add_argument("--lambda_equity", type=float, default=0.5)
    ap.add_argument("--gamma_overlap", type=float, default=0.0)
    ap.add_argument("--candidates", type=int, default=2000)
    ap.add_argument("--out", type=str, default="runs/selected_seeds.json")
    return ap.parse_args()

def main():
    args = parse_args()
    seeds, info = greedy_select(
        processed_dir=args.processed_dir,
        embeddings_path=args.embeddings,
        k=args.k,
        p_base=args.p_base,
        steps=args.steps,
        mc=args.mc,
        lam_equity=args.lambda_equity,
        gamma_overlap=args.gamma_overlap,
        candidate_top_by_degree=args.candidates,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "info": info}, f, indent=2)
    print("\n[RESULT]")
    print(f"seeds saved -> {args.out}")
    print(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()
