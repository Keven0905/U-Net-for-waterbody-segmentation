import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.engine import load_ensemble, validate
from utils.patches import WaterPatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("runs/joint/ensemble.json"))
    parser.add_argument("--root", type=Path, default=Path("VOCdevkit/VOC2007"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data = WaterPatches(args.root, args.manifest or args.root / "patches.json", args.split)
    model = load_ensemble(args.model, args.device)
    print(validate(model, DataLoader(data, batch_size=args.batch), args.device))
