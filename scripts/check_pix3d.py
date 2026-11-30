import pickle
import PIL
import json
import numpy as np
from collections import Counter
from pathlib import Path


def main():
    pix3d_dir = Path("/projectnb/ece601/colemian/data/raw/pix3d/")
    meta = json.load(open(pix3d_dir / "pix3d.json"))

    pkls = sorted(p for p in (pix3d_dir / "total3d_processed").rglob("*.pkl") if "flipped" not in p.name)

    print(len(pkls), "pickles;", len(meta), "json entries")

    CLASSES = ["misc", "bed", "bookcase", "chair", "desk", "sofa", "table", "tool", "wardrobe"]

    for p in pkls[:5]:
        d = pickle.load(open(p, 'rb')) # sample
        m = meta[int(d['sample_id'])] #metadata from sample
        print(f"File: {p}" \
            f"\nKeys: {d.keys()}")
        print(f"Metadata for {p}:")
        for k in m.keys():
            print(f"\t{k}")


if __name__ == "__main__":
    main()