import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.engine import fit, load_ensemble, validate, write_json
from utils.evolution import ALGORITHMS, Population, decode, fusion_weights
from utils.patches import WaterPatches, prepare


def options(default):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("fixed", "joint", *ALGORITHMS), default=default)
    p.add_argument("--root", type=Path, default=Path("VOCdevkit/VOC2007"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--backbone", choices=("resnet50", "vgg", "densenet", "mobilenet"), default="resnet50")
    p.add_argument("--attention", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--loss", choices=("ce", "focal"), default="focal")
    p.add_argument("--lambda-cls", type=float, default=1.)
    p.add_argument("--beta", type=float, default=1.)
    p.add_argument("--adapt-loss", choices=("ga", "pso"))
    p.add_argument("--tune-loss", action="store_true")
    p.add_argument("--optimizer", choices=("adam", "sgd", "both"), default="adam")
    p.add_argument("--momentum", type=float, default=.9)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--val-batch", type=int, default=2)
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--population", type=int, default=20)
    p.add_argument("--trial-epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=0, help="Limit training batches per epoch")
    p.add_argument("--val-steps", type=int, default=0, help="Limit validation batches")
    a = p.parse_args()
    if min(a.epochs, a.trial_epochs, a.population, a.generations, a.batch, a.val_batch, *a.batches) < 1:
        p.error("Epochs, population, generations and batch sizes must be positive")
    if min(a.workers, a.steps, a.val_steps, a.beta, a.lambda_cls) < 0 or not (a.beta or a.lambda_cls):
        p.error("Invalid limits or loss weights")
    if not 0 < a.min_lr <= a.lr or not 0 <= a.momentum < 1:
        p.error("Invalid learning rates or momentum")
    if a.mode == "fixed" and (a.optimizer == "both" or a.tune_loss):
        p.error("Choose a search mode to evolve optimizer or loss weights")
    a.out = a.out or Path("runs") / a.mode
    a.manifest = a.manifest or a.root / "patches.json"
    return a


def evaluate_fusion(args, validation, files, scores, progress, filename):
    path = args.out / filename
    mix = fusion_weights(progress, scores)
    write_json(path, dict(files=files, weights=mix, validation_f1=scores))
    ensemble = load_ensemble(path, args.device)
    loader = DataLoader(validation, batch_size=args.val_batch, num_workers=args.workers)
    result = validate(ensemble, loader, args.device, args.val_steps)
    return dict(weights=mix, ensemble_f1=result["F1"])


def search(args, datasets):
    names = ALGORITHMS if args.mode == "joint" else (args.mode,)
    dim = 3 + int(args.optimizer == "both") + 2 * int(args.tune_loss)
    groups = {name: Population(name, args.population, dim, args.seed + ALGORITHMS.index(name))
              for name in names}
    files = {name: f"trial_{name}.pth" for name in names}
    winners, history = {}, []

    for generation in range(args.generations):
        trials = {}
        for name, group in groups.items():
            trials[name] = []
            threshold = group.score
            for point in group.points:
                params = decode(point, args.batches, args.optimizer, args.lambda_cls,
                                args.beta, args.tune_loss)
                try:
                    score = fit(args, datasets, params, args.trial_epochs, args.out / files[name], threshold)
                except FloatingPointError as exc:
                    trials[name].append(dict(params=params, f1=None, error=str(exc)))
                    continue
                trials[name].append(dict(params=params, f1=score))
                if score > threshold:
                    winners[name] = params
                    threshold = score
            if name not in winners:
                raise FloatingPointError(f"No finite candidates for {name}")
            group.advance([row["f1"] if row["f1"] is not None else 0. for row in trials[name]])
        scores = {name: group.score for name, group in groups.items()}
        progress = generation / max(1, args.generations - 1)
        fusion = evaluate_fusion(args, datasets[1], files, scores, progress, "trial.json")
        history.append(dict(generation=generation + 1, trials=trials, best_f1=scores, **fusion))
        write_json(args.out / "search.json", dict(history=history, selected=winners,
                                                best_algorithm=max(scores, key=scores.get)))
    return winners


def main(default="fixed"):
    args = options(default)
    if not args.manifest.exists():
        print(prepare(args.root, args.manifest, args.seed))
    datasets = [WaterPatches(args.root, args.manifest, key) for key in ("train", "val")]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "config.json", {k: str(v) if isinstance(v, (Path, torch.device)) else v
                                          for k, v in vars(args).items()})
    if args.mode == "fixed":
        selected = {"fixed": {k: getattr(args, k) for k in
                              ("lr", "batch", "momentum", "optimizer", "lambda_cls", "beta")}}
    else:
        selected = search(args, datasets)
    files = {name: f"{name}.pth" for name in selected}
    scores = {name: fit(args, datasets, params, args.epochs, args.out / files[name])
              for name, params in selected.items()}
    evaluate_fusion(args, datasets[1], files, scores, 1., "ensemble.json")
    print(args.out / "ensemble.json")


if __name__ == "__main__":
    main()
