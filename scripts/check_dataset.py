# scripts/check_dataset.py
from __future__ import annotations
import json
from pprint import pprint

from src.data.dataset import HypergraphDataset

def main():
    ds = HypergraphDataset(processed_dir="data/processed",
                           groups=("rawjson", "attribute"))
    info = ds.summary()

    print("\n=== DATASET SUMMARY ===")
    pprint(info, width=100)

    # Konsistensi shapes
    assert info["groups"]["rawjson"]["shape"] == info["groups"]["attribute"]["shape"], \
        "Shape H_rawjson dan H_attribute harus sama (global index)."

    # Tampilkan beberapa statistik tambahan
    deg = ds.degrees()
    print(f"\nDerajat node (total): min={float(deg.min()):.1f}  "
          f"median={float(deg.median()):.1f}  mean={float(deg.float().mean()):.2f}  "
          f"max={float(deg.max()):.1f}")

    # Distribusi label (jika ada)
    if ds.label_names:
        import torch
        valid = ds.node_labels >= 0
        counts = torch.bincount(ds.node_labels[valid], minlength=len(ds.label_names)).tolist()
        dist = {name: int(c) for name, c in zip(ds.label_names, counts)}
        print("\nDistribusi label (attribute):")
        pprint(dist, width=80)

        if ds.equity_targets is not None:
            eq = {name: float(p) for name, p in zip(ds.label_names, ds.equity_targets.cpu().numpy())}
            print("\nEquity targets (proporsi populasi):")
            pprint(eq, width=80)

    print("\n[OK] Dataset siap untuk tahap model (HGNN).")

if __name__ == "__main__":
    main()
