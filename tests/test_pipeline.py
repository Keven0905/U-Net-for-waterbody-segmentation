import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from nets.unet import CBAM, Unet
from nets.unet_training import CE_Loss, Dice_loss, Focal_Loss, segmentation_loss
from predict import segment
from utils.engine import Ensemble, make_optimizer
from utils.evolution import ALGORITHMS, Population, decode, fusion_weights
from utils.patches import WaterPatches, binary_mask, prepare
from utils.scoring import confusion, metrics


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_attention(self):
        block = CBAM(32)
        x = torch.randn(2, 32, 17, 15, requires_grad=True)
        self.assertEqual([m.kernel_size for m in block.spectral if isinstance(m, nn.Conv1d)], [(5,), (3,)])
        self.assertEqual([m.kernel_size for m in block.spatial if isinstance(m, nn.Conv2d)], [(1, 7), (7, 1)])
        self.assertEqual(block.gate[0].out_channels, 2)
        coefficients = block.gate(x.mean((2, 3), keepdim=True))
        torch.testing.assert_close(coefficients.sum(1), torch.ones(2, 1, 1))
        y = block(x)
        y.square().mean().backward()
        for branch in (block.spectral, block.spatial, block.gate):
            self.assertGreater(branch[0].weight.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            block.spatial[1].weight.zero_()
            block.spatial[1].bias.zero_()
            torch.testing.assert_close(block(x), x * (.5 * coefficients[:, :1] + coefficients[:, 1:]))

    def test_loss_and_ignore(self):
        x = torch.randn(2, 2, 4, 5, requires_grad=True)
        y = torch.randint(2, (2, 4, 5))
        y[0, 0] = 2
        for name, cls in (("focal", Focal_Loss), ("ce", CE_Loss)):
            total = segmentation_loss(x, y, name, .6, .9)
            torch.testing.assert_close(total, .6 * cls(x, y) + .9 * Dice_loss(x, y))
            torch.testing.assert_close(segmentation_loss(x, y, name, beta=0), cls(x, y))
            total.backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertFalse(x.grad[0, :, 0].any())

    def test_metrics(self):
        counts = confusion(torch.tensor([0, 0, 1, 1, 1, 1]), torch.tensor([0, 0, 0, 1, 1, 2]))
        self.assertEqual(counts.tolist(), [[2, 1], [0, 2]])
        result = metrics(counts)
        for key, expected in dict(F1=.8, PA=.8, mIoU=2/3, mPA=5/6, mPrecision=5/6).items():
            self.assertAlmostEqual(result[key], expected)

    def test_evolution(self):
        for name in ALGORITHMS:
            pop = Population(name, 20, 6, 11)
            best = pop.points[19].copy()
            pop.advance(np.linspace(0, 1, 20))
            pop.advance(np.zeros(20))
            np.testing.assert_equal(pop.best, best)
            self.assertTrue(((pop.points >= 0) & (pop.points <= 1)).all())
        params = decode(np.ones(6), [2, 4, 6], "both", 1, 1, True)
        self.assertEqual(params["batch"], 6)
        self.assertEqual(params["optimizer"], "sgd")
        self.assertEqual(params["beta"], 2)

    def test_fusion(self):
        scores = dict.fromkeys(ALGORITHMS, .5)
        for t, key, target in [(0, "ga", .35), (.5, "aco", .28), (.5, "pso", .32), (1, "ae", .4)]:
            self.assertAlmostEqual(fusion_weights(t, scores)[key], target)
        weights = fusion_weights(1, dict(scores, ae=1))
        self.assertGreater(weights["ae"], .4)
        self.assertAlmostEqual(sum(weights.values()), 1)
        net = Ensemble([nn.Identity(), nn.Identity()], [.3, .7])
        x = torch.randn(1, 2, 7, 9)
        torch.testing.assert_close(net(x), x.softmax(1))
        net = Ensemble([nn.Identity(), nn.ReLU()], [.3, .7])
        torch.testing.assert_close(net(x), .3 * x.softmax(1) + .7 * x.relu().softmax(1))

    def test_patches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "JPEGImages").mkdir()
            (root / "SegmentationClass").mkdir()
            for i in range(20):
                Image.new("RGB", (45, 24), "white").save(root / "JPEGImages" / f"{i}.jpg")
                Image.new("L", (45, 24), 255).save(root / "SegmentationClass" / f"{i}.png")
            path = root / "patches.json"
            self.assertEqual(prepare(root, path, size=32), dict(train=28, val=6, test=6))
            data = json.loads(path.read_text())
            groups = [{row[0] for row in data[k]} for k in ("train", "val", "test")]
            self.assertEqual(sum(map(len, groups)), len(set().union(*groups)))
            x, y = WaterPatches(root, path, "val")[0]
            self.assertEqual(x.shape, (3, 32, 32))
            self.assertEqual(x.max(), 1.)
            self.assertEqual(y.unique().tolist(), [1, 2])
            mask = segment(nn.Identity(), Image.new("RGB", (45, 24), "lime"), "cpu", 32)
            self.assertEqual(mask.size, (45, 24))
            self.assertEqual(mask.getextrema(), (1, 1))
            with self.assertRaises(ValueError):
                binary_mask(Image.new("L", (3, 3), 3))

    def test_backbones_and_optimizers(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.rand(2, 3, 64, 64, device=device)
        y = torch.randint(2, (2, 64, 64), device=device)
        for arch in ("resnet50", "vgg", "densenet", "mobilenet"):
            model = Unet(backbone=arch).to(device)
            model.freeze_backbone()
            self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
            model.unfreeze_backbone()
            for kind in ("adam", "sgd"):
                opt = make_optimizer(model, dict(optimizer=kind, lr=1e-4, momentum=.9))
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                self.assertEqual(logits.shape, (2, 2, 64, 64))
                loss = segmentation_loss(logits, y)
                loss.backward()
                opt.step()
                self.assertTrue(torch.isfinite(loss))
                del opt, loss, logits
            del model
