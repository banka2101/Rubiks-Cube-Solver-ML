"""训练 ResNet34 六分类贴纸颜色 CNN。"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFile
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "模型源码"))
from dual_cube.color_model import COLOR_NAMES, StickerColorResNet34, color_transform


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, class_count: int) -> tuple[float, np.ndarray]:
    model.eval()
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu().numpy()
            for truth, prediction in zip(labels.numpy(), predictions):
                matrix[int(truth), int(prediction)] += 1
    return float(np.trace(matrix) / max(matrix.sum(), 1)), matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/color")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--output", default="outputs/color_resnet34.pt")
    args = parser.parse_args()

    root = Path(args.data)
    train_dataset = datasets.ImageFolder(root / "train", transform=color_transform(True))
    val_dataset = datasets.ImageFolder(root / "val", transform=color_transform(False))
    expected = list(COLOR_NAMES)
    if train_dataset.classes != expected or val_dataset.classes != expected:
        raise ValueError(f"train/val 类别目录必须严格为 {expected}")
    if not train_dataset.samples or not val_dataset.samples:
        raise ValueError("train 和 val 都必须包含贴纸图片")

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    output = Path(args.output)
    if args.pretrained:
        torch.hub.set_dir(str(output.parent.resolve() / "torch_cache"))
    model = StickerColorResNet34(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".csv")
    best_accuracy = -1.0
    log_rows = []
    print(f"device={device}, train={len(train_dataset)}, val={len(val_dataset)}, parameters={sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        scheduler.step()
        accuracy, matrix = evaluate(model, val_loader, device, len(expected))
        mean_loss = total_loss / len(train_dataset)
        print(f"epoch={epoch} train_loss={mean_loss:.5f} val_accuracy={accuracy:.4%}")
        log_rows.append({"epoch": epoch, "train_loss": mean_loss, "val_accuracy": accuracy})
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "resnet34",
                "classes": expected,
                "input_size": 96,
                "val_accuracy": accuracy,
            }, output)
            np.savetxt(output.with_name(output.stem + "_confusion_matrix.csv"), matrix, fmt="%d", delimiter=",")

    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_accuracy"])
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"best_val_accuracy={best_accuracy:.4%}")
    print(f"checkpoint={output.resolve()}")


if __name__ == "__main__":
    main()
