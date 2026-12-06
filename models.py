"""Network architectures and image preprocessing shared by training and inference."""

import torch
from torch import nn
from torchvision import models, transforms


def screenshot_transform(train=False):
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=.15, contrast=.15) if train else nn.Identity(),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])


class Detector(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.vision = None
        self.url = None
        if kind == "resnet18":
            self.vision = models.resnet18(weights=None)
            self.vision.fc = nn.Identity()
            channels = 512
        elif kind == "cnn":
            layers = []
            previous = 3
            for size in (32, 64, 128, 192):
                layers.extend((nn.Conv2d(previous, size, 3, padding=1, bias=False),
                               nn.BatchNorm2d(size), nn.ReLU(), nn.MaxPool2d(2)))
                previous = size
            self.vision = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            channels = previous
        elif kind == "mlp":
            self.url = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.ReLU(),
                                     nn.Dropout(.3), nn.Linear(128, 64), nn.ReLU())
            channels = 64
        else:
            raise ValueError(f"Unknown architecture: {kind}")
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(channels, 1))

    def forward(self, image, features):
        inputs = self.vision(image) if self.vision is not None else self.url(features)
        return self.head(inputs).flatten()
