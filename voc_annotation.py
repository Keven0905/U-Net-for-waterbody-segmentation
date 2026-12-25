import argparse
from pathlib import Path

from utils.patches import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("VOCdevkit/VOC2007"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(prepare(args.root, args.output or args.root / "patches.json", args.seed))
