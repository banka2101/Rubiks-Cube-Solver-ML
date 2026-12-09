"""二阶/三阶共享视觉模块。

本文件刻意把三个任务分开：

1. 网格几何：根据魔方类型把已经校正的面切成 2×2 或 3×3；
2. 颜色 CNN：每次只判断一个贴纸是什么颜色；
3. 坐标重组：把预测颜色放回 (cube_type, face, row, col) 坐标。

因此颜色 CNN 的输入维数不因二阶/三阶改变。二阶一次有 24 个 patch，
三阶一次有 54 个 patch，但每个 patch 始终是同样的 RGB 图片。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


# torchvision.datasets.ImageFolder 按字母顺序分配标签；保持这里一致，
# 这样训练、推理和检查点的类别编号不会静默错位。
COLOR_NAMES: tuple[str, ...] = (
    "blue",
    "green",
    "orange",
    "red",
    "white",
    "yellow",
)


@dataclass(frozen=True)
class PatchPrediction:
    """一个坐标位置上的颜色预测。"""

    cube_type: str
    face: str
    row: int
    col: int
    color: str
    confidence: float


def split_face(face_bgr: np.ndarray, grid_size: int) -> list[tuple[int, int, np.ndarray]]:
    """把正方形透视校正面切分成 patch，并返回 row/col 坐标。

    只取每格中心约 70% 的区域，减少黑色缝隙和边框对颜色的影响。
    ``grid_size`` 只能为 2 或 3。
    """

    if grid_size not in (2, 3):
        raise ValueError("grid_size 只能是 2 或 3")
    height, width = face_bgr.shape[:2]
    if abs(height - width) > max(height, width) * 0.03:
        raise ValueError("透视校正后的面应近似正方形")

    patches = []
    for row in range(grid_size):
        for col in range(grid_size):
            y1, y2 = round(row * height / grid_size), round((row + 1) * height / grid_size)
            x1, x2 = round(col * width / grid_size), round((col + 1) * width / grid_size)
            margin_y = round((y2 - y1) * 0.15)
            margin_x = round((x2 - x1) * 0.15)
            patch = face_bgr[y1 + margin_y:y2 - margin_y, x1 + margin_x:x2 - margin_x]
            patches.append((row, col, patch))
    return patches


def order_face_corners(points: np.ndarray) -> np.ndarray:
    """将四个角点整理为左上、右上、右下、左下。"""

    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    ordered = np.empty((4, 2), dtype=np.float32)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def rectify_face(face_bgr: np.ndarray, corners: np.ndarray, size: int = 300) -> np.ndarray:
    """用四角点做单应性变换，输出规则正方形。"""

    source = order_face_corners(corners)
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(face_bgr, matrix, (size, size))


class SharedColorCNN(nn.Module):
    """二阶、三阶共享的六分类贴纸颜色 CNN。

    不输入坐标、不输入整颗魔方、不输出公式；一个 patch 对应一个颜色。
    默认 MobileNetV3 方便未来导出到边缘设备，也可替换成 ResNet18。
    """

    def __init__(self, backbone: str = "mobilenet_v3_small") -> None:
        super().__init__()
        if backbone == "mobilenet_v3_small":
            self.network = models.mobilenet_v3_small(weights=None)
            input_features = self.network.classifier[-1].in_features
            self.network.classifier[-1] = nn.Linear(input_features, 6)
        elif backbone == "resnet18":
            self.network = models.resnet18(weights=None)
            self.network.fc = nn.Linear(self.network.fc.in_features, 6)
        else:
            raise ValueError("backbone 只能是 mobilenet_v3_small 或 resnet18")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def color_transform(train: bool = False):
    """训练/推理共用的 patch 预处理；训练时加入适度颜色扰动。"""

    if train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((96, 96)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def classify_patches(
    model: nn.Module,
    patches: Iterable[tuple[str, int, int, np.ndarray]],
    device: torch.device,
) -> list[PatchPrediction]:
    """批量分类带坐标的 patch，坐标原样放回结果。"""

    items = list(patches)
    if not items:
        return []
    transform = color_transform(False)
    tensor = torch.stack([transform(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)) for _, _, _, patch in items])
    with torch.inference_mode():
        probabilities = model(tensor.to(device)).softmax(dim=1).cpu()

    predictions = []
    for item, probability in zip(items, probabilities):
        cube_type, row, col, _ = item
        index = int(probability.argmax())
        predictions.append(PatchPrediction(
            cube_type=cube_type,
            face="unknown",  # 调用方可在组织多面 patch 时填充 face
            row=row,
            col=col,
            color=COLOR_NAMES[index],
            confidence=float(probability[index]),
        ))
    return predictions
