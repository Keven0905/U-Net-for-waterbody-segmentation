import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter


def tile_boxes(width, height, size):
    for top in range(0, height, size):
        for left in range(0, width, size):
            yield left, top, min(left + size, width), min(top + size, height)


def prepare(root, output, seed=11, size=512):
    root, output = Path(root), Path(output)
    images = sorted((root / "JPEGImages").glob("*.jpg"))
    masks = {p.stem for p in (root / "SegmentationClass").glob("*.png")}
    if masks != {p.stem for p in images} or len(images) < 3:
        raise ValueError("Expected at least three matching JPG/PNG pairs")
    groups = []
    for path in images:
        with Image.open(path) as image, Image.open(root / "SegmentationClass" / (path.stem + ".png")) as mask:
            if image.size != mask.size:
                raise ValueError(f"Image and mask sizes differ for {path}")
            groups.append([(path.stem, *box) for box in tile_boxes(*image.size, size)])

    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    total = sum(map(len, groups))
    targets = {"train": round(total * .70), "val": round(total * .15)}
    targets["test"] = total - sum(targets.values())
    splits = {key: [] for key in targets}
    for i, group in enumerate(groups):
        empty = [key for key in splits if not splits[key]]
        choices = empty if len(groups) - i == len(empty) else splits
        key = max(choices, key=lambda k: (targets[k] - len(splits[k])) / max(targets[k], 1))
        splits[key].extend(group)
    for rows in splits.values():
        rng.shuffle(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(size=size, seed=seed, **splits)), encoding="utf8")
    return {key: len(rows) for key, rows in splits.items()}


def binary_mask(mask):
    values = np.asarray(mask)
    if values.ndim == 3 and np.all(values == values[..., :1]):
        values = values[..., 0]
    if values.ndim != 2 or not np.isin(values, [0, 1, 255]).all():
        raise ValueError("Expected a binary mask with values 0/1 or 0/255")
    return (values > 0).astype(np.uint8)


class WaterPatches(Dataset):
    def __init__(self, root, manifest, split):
        self.root = Path(root)
        data = json.loads(Path(manifest).read_text(encoding="utf8"))
        self.rows = data[split]
        self.size = data["size"]
        self.train = split == "train"
        self.color = ColorJitter(.2, .2, .2, .05)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, *box = self.rows[index]
        with Image.open(self.root / "JPEGImages" / (name + ".jpg")) as src:
            image = src.crop(box).convert("RGB")
        with Image.open(self.root / "SegmentationClass" / (name + ".png")) as src:
            mask = Image.fromarray(binary_mask(src.crop(box)))

        size = self.size
        if self.train:
            scale = random.uniform(.75, 1.25)
            shape = tuple(max(1, round(d * scale)) for d in image.size)
            image = image.resize(shape, Image.Resampling.BILINEAR)
            mask = mask.resize(shape, Image.Resampling.NEAREST)
            if random.random() < .5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            image = self.color(image)
            origin = tuple(random.randint(min(0, size - d), max(0, size - d)) for d in shape)
        else:
            origin = (0, 0)
        canvas = Image.new("RGB", (size, size))
        labels = Image.new("L", (size, size), 2)
        canvas.paste(image, origin)
        labels.paste(mask, origin)
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)
        return x, torch.from_numpy(np.array(labels)).long()
