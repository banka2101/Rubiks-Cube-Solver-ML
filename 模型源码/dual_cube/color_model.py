"""颜色贴纸分类模型。"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms


COLOR_NAMES = ("blue", "green", "orange", "red", "white", "yellow")


def color_transform(train: bool = False) -> transforms.Compose:
    operations = [transforms.Resize((96, 96))]
    if train:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
        ])
    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(operations)


class StickerColorResNet34(nn.Module):
    """用于单贴纸六分类的 ResNet34。"""

    def __init__(self, pretrained: bool = False, class_count: int = 6, *, flash_adapter: bool = False) -> None:
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        self.network = models.resnet34(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, class_count)
        if flash_adapter:
            self.network.layer2.add_module("flash_adapter", FlashResidualBlock())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class FlashResidualBlock(nn.Module):
    """A narrow residual branch for glare, initialized as an identity."""

    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(128, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 128, 1, bias=False),
            nn.BatchNorm2d(128),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.branch(features)


def read_color_checkpoint(path: Path | str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != COLOR_NAMES or checkpoint.get("input_size", 96) != 96:
        raise ValueError("颜色模型的类别顺序或输入尺寸不匹配")
    if checkpoint.get("architecture", "resnet34") not in ("resnet34", "resnet34_flash"):
        raise ValueError("不支持的颜色模型结构")
    return checkpoint


def load_color_model(path: Path | str, device: torch.device) -> StickerColorResNet34:
    checkpoint = read_color_checkpoint(path)
    model = StickerColorResNet34(flash_adapter=checkpoint.get("architecture") == "resnet34_flash")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def default_color_checkpoint(outputs: Path) -> Path:
    improved = outputs / "color_resnet34_flash.pt"
    return improved if improved.is_file() else outputs / "color_resnet34_scratch.pt"
