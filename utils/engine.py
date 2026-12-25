import copy
import json
import math
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from nets.unet import Unet
from nets.unet_training import segmentation_loss
from utils.evolution import Population
from utils.scoring import confusion, metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Unet(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state"])
    return model.eval().to(device)


class Ensemble(nn.Module):
    def __init__(self, models, weights):
        super().__init__()
        self.members = nn.ModuleList(models)
        self.weights = list(weights)
        if (len(self.members) != len(self.weights) or min(self.weights) < 0
                or not math.isclose(sum(self.weights), 1., abs_tol=1e-6)):
            raise ValueError("Expected one normalized weight per member")

    def forward(self, x):
        return sum(w * model(x).float().softmax(1) for w, model in zip(self.weights, self.members))


def load_ensemble(path, device):
    path = Path(path)
    if path.suffix == ".json":
        manifest = json.loads(path.read_text(encoding="utf8"))
        weights = manifest["weights"]
        models = [load_model(path.parent / manifest["files"][name], device) for name in weights]
        return Ensemble(models, weights.values()).eval()
    return Ensemble([load_model(path, device)], [1.]).eval()


def batches(loader, limit):
    return islice(loader, limit) if limit else iter(loader)


@torch.inference_mode()
def validate(model, loader, device, limit=0):
    model.eval()
    counts = torch.zeros((2, 2), dtype=torch.long, device=device)
    for x, y in batches(loader, limit):
        output = model(x.to(device))
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite validation prediction")
        pred = output.argmax(1)
        counts += confusion(pred, y.to(device))
    if not counts.sum():
        raise ValueError("No valid pixels in validation set")
    return metrics(counts)


def make_optimizer(model, params):
    if params["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), params["lr"], betas=(params["momentum"], .999))
    return torch.optim.SGD(model.parameters(), params["lr"], momentum=params["momentum"],
                           nesterov=params["momentum"] > 0)


def train_step(model, opt, batch, device, use_bf16, loss_type, weights):
    x, y = batch
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(x.to(device))
    loss = segmentation_loss(logits.float(), y.to(device), loss_type, *weights)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    opt.step()


def select_loss_weights(group, model, opt, batch, validation, args, use_bf16):
    scores = []
    candidates = .5 + 1.5 * group.points
    for weights in candidates:
        probe, optimizer = copy.deepcopy((model, opt))
        train_step(probe, optimizer, batch, args.device, use_bf16, args.loss, weights.tolist())
        scores.append(validate(probe, validation, args.device, args.val_steps)["F1"])
        del probe, optimizer
    group.advance(scores)
    return candidates[np.argmax(scores)].tolist()


def fit(args, datasets, params, epochs, checkpoint, threshold=None):
    seed_all(args.seed)
    architecture = dict(backbone=args.backbone, attention=args.attention)
    model = Unet(**architecture, pretrained=args.pretrained).to(args.device)
    opt = make_optimizer(model, params)
    training = DataLoader(datasets[0], batch_size=params["batch"], shuffle=True,
                          generator=torch.Generator().manual_seed(args.seed), num_workers=args.workers)
    validation = DataLoader(datasets[1], batch_size=args.val_batch, num_workers=args.workers)
    use_bf16 = args.device.type == "cuda" and torch.cuda.is_bf16_supported() and args.amp
    weights = [params["lambda_cls"], params["beta"]]
    adapt = None
    if args.adapt_loss and threshold is None:
        adapt = Population(args.adapt_loss, args.population, 2, args.seed)
        adapt.points[0] = np.clip((np.array(weights) - .5) / 1.5, 0, 1)
    best = -1.
    for epoch in range(epochs):
        ratio = (1 + math.cos(math.pi * epoch / max(1, epochs - 1))) / 2
        lr = args.min_lr + (params["lr"] - args.min_lr) * ratio
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        for step, batch in enumerate(batches(training, args.steps)):
            if step == 0 and adapt is not None:
                weights = select_loss_weights(adapt, model, opt, batch, validation, args, use_bf16)
            train_step(model, opt, batch, args.device, use_bf16, args.loss, weights)
        scores = validate(model, validation, args.device, args.val_steps)
        score = scores["F1"]
        if score > best and (threshold is None or score > threshold):
            torch.save(dict(state=model.state_dict(), architecture=architecture,
                            params=params, loss_weights=weights, loss=args.loss, epoch=epoch + 1, scores=scores), checkpoint)
        best = max(best, score)
        print(f"{checkpoint.stem} epoch {epoch + 1}/{epochs} lr={lr:.3g} val_F1={score:.5f}", flush=True)
    return best
