import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from nets.resnet import resnet50


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv1d(1, 1, 5, padding=2), nn.ReLU(),
            nn.Conv1d(1, 1, 3, padding=1), nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, (1, 7), padding=(0, 3)),
            nn.Conv2d(1, 1, (7, 1), padding=(3, 0)), nn.Sigmoid(),
        )
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, 2, 1), nn.Softmax(dim=1),
        )

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1)
        weights = self.spectral(pooled.flatten(2).transpose(1, 2))
        spectral = x * weights.transpose(1, 2).unsqueeze(-1)
        context = torch.cat((spectral.mean(1, keepdim=True), spectral.amax(1, keepdim=True)), 1)
        spatial = self.spatial(context)
        gamma, beta = self.gate(pooled).chunk(2, dim=1)
        return gamma * (spatial * x) + beta * x


class unetUp(nn.Module):
    def __init__(self, in_size, out_size, attention=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_size, out_size, 3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, 3, padding=1)
        self.cbam = CBAM(out_size) if attention else nn.Identity()

    def forward(self, skip, deep):
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        x = F.relu(self.conv1(torch.cat((skip, deep), 1)))
        return self.cbam(F.relu(self.conv2(x)))


class Pyramid(nn.Module):
    def __init__(self, features, indices):
        super().__init__()
        self.features = features
        self.indices = indices

    def forward(self, x):
        outputs = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.indices:
                outputs.append(x)
        return outputs


def encoder(name, pretrained):
    weights = "DEFAULT" if pretrained else None
    if name == "resnet50":
        return resnet50(pretrained), [64, 256, 512, 1024, 2048]
    if name == "vgg":
        layers = models.vgg16(weights=weights).features[:-1]
        return Pyramid(layers, (3, 8, 15, 22, 29)), [64, 128, 256, 512, 512]
    if name == "densenet":
        layers = models.densenet121(weights=weights).features
        return Pyramid(layers, (2, 4, 6, 8, 11)), [64, 256, 512, 1024, 1024]
    if name == "mobilenet":
        layers = models.mobilenet_v2(weights=weights).features[:18]
        return Pyramid(layers, (1, 3, 6, 13, 17)), [16, 24, 32, 96, 320]
    raise ValueError(f"Unknown backbone: {name}")


class Unet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, backbone="resnet50", attention=True):
        super().__init__()
        self.backbone = backbone
        self.encoder, channels = encoder(backbone, pretrained)
        c1, c2, c3, c4, c5 = channels
        self.up_concat4 = unetUp(c4 + c5, 512, attention)
        self.up_concat3 = unetUp(c3 + 512, 256, attention)
        self.up_concat2 = unetUp(c2 + 256, 128, attention)
        self.up_concat1 = unetUp(c1 + 128, 64, attention)
        self.up_conv = None if backbone == "vgg" else nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, inputs):
        a, b, c, d, e = self.encoder(inputs)
        x = self.up_concat4(d, e)
        x = self.up_concat3(c, x)
        x = self.up_concat2(b, x)
        x = self.up_concat1(a, x)
        if self.up_conv is not None:
            x = F.interpolate(x, size=inputs.shape[-2:], mode="bilinear", align_corners=True)
            x = self.up_conv(x)
        return self.final(x)

    def freeze_backbone(self):
        self.encoder.requires_grad_(False)

    def unfreeze_backbone(self):
        self.encoder.requires_grad_(True)
