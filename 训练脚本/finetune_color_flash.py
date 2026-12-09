"""Fine-tune a deeper ResNet34 for flash photography using real and synthetic stickers."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "模型源码"))
from dual_cube.color_model import COLOR_NAMES, StickerColorResNet34, read_color_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def load_dataset(path, device):
    dataset = datasets.ImageFolder(path, transform=transforms.Compose([
        transforms.Resize((96, 96)), transforms.PILToTensor(),
    ]))
    if tuple(dataset.classes) != COLOR_NAMES:
        raise ValueError(f"Unexpected classes in {path}")
    images, labels = zip(*dataset)
    return torch.stack(images).to(device), torch.tensor(labels, device=device)


def glare(images, generator, level):
    """Wash out colors with varied flash hotspots and preserve some chroma."""
    count, _, height, width = images.shape

    def rand(*shape):
        return torch.rand(shape, device=images.device, generator=generator)

    horizontal = torch.linspace(-1, 1, width, device=images.device).view(1, 1, 1, width)
    vertical = torch.linspace(-1, 1, height, device=images.device).view(1, 1, height, 1)
    distance = (horizontal - (2 * rand(count, 1, 1, 1) - 1)).square()
    distance = distance + (vertical - (2 * rand(count, 1, 1, 1) - 1)).square()
    hotspot = (-distance / (0.3 + 3.0 * rand(count, 1, 1, 1))).exp()
    haze = (0.17 + level * 0.55 * rand(count, 1, 1, 1) + 0.43 * hotspot).clamp(max=0.87)
    white_balance = 0.91 + 0.12 * rand(count, 3, 1, 1)
    noise = (rand(*images.shape) - 0.5) * (0.07 * haze)
    return (images * (1 - haze) + white_balance * haze + noise).clamp(0, 1)


def normalize(images):
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (images - mean) / std


@torch.inference_mode()
def score(model, dataset, flash=False):
    model.eval()
    images, labels = dataset
    random = torch.Generator(device=images.device).manual_seed(1248)
    correct = 0
    for batch, target in zip(images.split(64), labels.split(64)):
        batch = batch.float().div(255)
        if flash:
            batch = glare(batch, random, level=1.15)
        correct += (model(normalize(batch)).argmax(1) == target).sum().item()
    return correct / len(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/color_resnet34_flash.pt")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    random = torch.Generator(device=device).manual_seed(args.seed)
    train_x, train_y = load_dataset(ROOT / "data/color/train", device)
    validation = load_dataset(ROOT / "data/color/val", device)
    synthetic_x, synthetic_y = load_dataset(ROOT / "data/color_flash_synthetic/train", device)
    baseline = StickerColorResNet34()
    ck = read_color_checkpoint(ROOT / "outputs/color_resnet34_scratch.pt")
    baseline.load_state_dict(ck["model_state_dict"])
    baseline.to(device)
    clean_before = score(baseline, validation)
    flash_before = score(baseline, validation, flash=True)
    print(f"device={device} real={len(train_x)} synthetic={len(synthetic_x)}")
    print(f"baseline val clean={clean_before:.4f} flash={flash_before:.4f}")
    del baseline

    model = StickerColorResNet34(flash_adapter=True).to(device)
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    assert not unexpected and missing and all(".flash_adapter." in key for key in missing)
    del ck
    adapter, backbone = [], []
    for name, parameter in model.named_parameters():
        (adapter if "flash_adapter" in name else backbone).append(parameter)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 8e-5},
                                  {"params": adapter, "lr": 8e-4}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    best = (-1, -1.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "clean_val_accuracy", "flash_val_accuracy"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for ids in torch.randperm(len(train_x), device=device, generator=random).split(48):
                original = train_x[ids].float().div(255)
                count = len(ids) // 2
                aug = glare(original[:count], random, level=1.15)
                generated = torch.randint(len(synthetic_x), (count,), device=device, generator=random)
                x = torch.cat([original[count:], aug, synthetic_x[generated].float().div(255)])
                y = torch.cat([train_y[ids[count:]], train_y[ids[:count]], synthetic_y[generated]])
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(normalize(x)), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(ids)
            schedule.step()
            clean, flash = score(model, validation), score(model, validation, flash=True)
            print(f"epoch={epoch} loss={total/len(train_x):.4f} val clean={clean:.4f} flash={flash:.4f}")
            writer.writerow([epoch, total / len(train_x), clean, flash])
            handle.flush()
            # Give preference to checkpoints within one validation patch of the baseline.
            selection = (int(clean >= clean_before - 1.01 / len(validation[1])), (clean + flash) / 2)
            if selection > best:
                best = selection
                torch.save(dict(model_state_dict=model.state_dict(), architecture="resnet34_flash",
                                classes=list(COLOR_NAMES), input_size=96, epoch=epoch,
                                val_accuracy=clean, flash_val_accuracy=flash), args.output)


if __name__ == "__main__":
    main()
