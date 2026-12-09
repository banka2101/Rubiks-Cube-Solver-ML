"""把已由 X-AnyLabeling 导出的图片与 YOLO-Pose TXT 整理成训练目录。"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", default="data/cube_face_pose")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    image_root = Path(args.images).resolve()
    label_root = Path(args.labels).resolve()
    output = Path(args.output).resolve()

    pairs = []
    for image in sorted(image_root.iterdir()):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = label_root / f"{image.stem}.txt"
        if not label.exists():
            continue
        lines = [line.strip() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"空标签文件：{label}")
        for line_number, line in enumerate(lines, start=1):
            fields = line.split()
            if len(fields) != 17:
                raise ValueError(
                    f"{label.name} 第 {line_number} 行应有 17 项，实际为 {len(fields)}"
                )
            class_id = int(float(fields[0]))
            if class_id not in (0, 1):
                raise ValueError(f"{label.name}: 非法类别 {class_id}")
            coordinates = [float(value) for value in fields[1:]]
            if any(value < 0.0 or value > 1.0 for index, value in enumerate(coordinates) if index not in (6, 9, 12, 15)):
                raise ValueError(f"{label.name}: 存在超出 0～1 的归一化坐标")
        pairs.append((image, label))

    if not pairs:
        raise FileNotFoundError("没有找到同名的图片/TXT 配对")

    random.Random(args.seed).shuffle(pairs)
    total = len(pairs)
    train_end = max(1, round(total * 0.70))
    val_end = min(total - 1, train_end + max(1, round(total * 0.15)))

    counts = {"train": 0, "val": 0, "test": 0}
    for index, (image, label) in enumerate(pairs):
        split = "train" if index < train_end else "val" if index < val_end else "test"
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_dir / image.name)
        shutil.copy2(label, label_dir / label.name)
        counts[split] += 1

    yaml_text = f"""path: {output.as_posix()}
train: images/train
val: images/val
test: images/test

kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]

names:
  0: face_2x2
  1: face_3x3
"""
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"成功整理 {total} 对图片/标签")
    print("划分：", counts)
    print("训练配置：", output / "data.yaml")


if __name__ == "__main__":
    main()
