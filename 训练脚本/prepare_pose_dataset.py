"""将 X-AnyLabeling JSON 自动转换为 Ultralytics YOLO Pose 数据集。

推荐从项目根目录运行：

    python scripts/prepare_pose_dataset.py ^
      --source-images "../二阶YOLO未标注" ^
      --output data/cube_face_pose

脚本会：
1. 读取每张 JPG 对应的 X-AnyLabeling JSON；
2. 检查每个实例是否恰好包含 1 个 rectangle 和 4 个同组 point；
3. 按 top_left、top_right、bottom_right、bottom_left 固定顺序导出；
4. 自动划分 train/val/test；
5. 复制图片并生成同名 YOLO Pose TXT；
6. 生成可直接训练的 data.yaml。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


CLASS_TO_ID = {"face_2x2": 0, "face_3x3": 1}
KEYPOINT_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def find_image(source: Path, image_path: str, json_path: Path) -> Path:
    """优先使用 JSON 的 imagePath，再尝试与 JSON 同名的常见扩展名。"""

    candidate = json_path.parent / image_path
    if candidate.exists():
        return candidate
    for extension in IMAGE_EXTENSIONS:
        candidate = source / f"{json_path.stem}{extension}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"找不到 {json_path.name} 对应的图片")


def convert_json(json_path: Path, source: Path) -> tuple[Path, list[str]]:
    """返回原图路径与该图片全部 YOLO Pose 标签行。"""

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    width = float(payload["imageWidth"])
    height = float(payload["imageHeight"])
    image_path = find_image(source, payload.get("imagePath", ""), json_path)

    # group_id 是 rectangle 和关键点之间的唯一绑定关系。
    groups: dict[int, list[dict]] = {}
    for shape in payload.get("shapes", []):
        group_id = shape.get("group_id")
        if group_id is None:
            raise ValueError(f"{json_path.name}: {shape.get('label')} 缺少 group_id")
        groups.setdefault(int(group_id), []).append(shape)

    lines: list[str] = []
    for group_id, shapes in groups.items():
        rectangles = [shape for shape in shapes if shape.get("shape_type") == "rectangle"]
        if len(rectangles) != 1:
            raise ValueError(
                f"{json_path.name}: group {group_id} 应有且仅有 1 个 rectangle，"
                f"实际为 {len(rectangles)}"
            )
        rectangle = rectangles[0]
        class_name = rectangle.get("label")
        if class_name not in CLASS_TO_ID:
            raise ValueError(
                f"{json_path.name}: rectangle 标签 {class_name!r} 非法，"
                f"只能是 {list(CLASS_TO_ID)}"
            )

        points_by_name = {
            shape.get("label"): shape
            for shape in shapes
            if shape.get("shape_type") == "point"
        }
        missing = [name for name in KEYPOINT_NAMES if name not in points_by_name]
        extra = [name for name in points_by_name if name not in KEYPOINT_NAMES]
        if missing or extra:
            raise ValueError(
                f"{json_path.name}: group {group_id} 关键点不匹配；"
                f"缺少={missing}，多余={extra}"
            )

        # X-AnyLabeling 不同版本可能用 2 个对角点或 4 个顶点保存 rectangle。
        # 统一取所有点的 min/max，转换为 YOLO 水平外接框。
        rectangle_points = rectangle["points"]
        if len(rectangle_points) not in (2, 4):
            raise ValueError(
                f"{json_path.name}: rectangle 应有 2 或 4 个点，"
                f"实际为 {len(rectangle_points)}"
            )
        x_values = [float(point[0]) for point in rectangle_points]
        y_values = [float(point[1]) for point in rectangle_points]
        left, right = min(x_values), max(x_values)
        top, bottom = min(y_values), max(y_values)
        cx = ((left + right) / 2.0) / width
        cy = ((top + bottom) / 2.0) / height
        box_width = (right - left) / width
        box_height = (bottom - top) / height

        values: list[float | int] = [
            CLASS_TO_ID[class_name], cx, cy, box_width, box_height
        ]
        for name in KEYPOINT_NAMES:
            point = points_by_name[name]
            x, y = point["points"][0]
            # Ultralytics visibility：2=可见，1=遮挡但标出，0=未标注。
            visibility = 1 if point.get("difficult", False) else 2
            values.extend((float(x) / width, float(y) / height, visibility))

        # 每行必须是 1 + 4 + 4×3 = 17 项。
        line = " ".join(
            str(value) if isinstance(value, int) else f"{value:.8f}"
            for value in values
        )
        if len(line.split()) != 17:
            raise AssertionError("内部错误：YOLO Pose 标签不为 17 项")
        lines.append(line)

    if not lines:
        raise ValueError(f"{json_path.name}: 没有可导出的姿态实例")
    return image_path, lines


def choose_split(index: int, total: int, train_ratio: float, val_ratio: float) -> str:
    train_count = max(1, round(total * train_ratio))
    val_count = max(1, round(total * val_ratio)) if total >= 3 else 0
    if train_count + val_count >= total:
        train_count = max(1, total - val_count - 1) if total >= 3 else total
    if index < train_count:
        return "train"
    if index < train_count + val_count:
        return "val"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-images", required=True, help="包含 JPG 和 X-AnyLabeling JSON 的目录")
    parser.add_argument("--output", default="data/cube_face_pose")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    source = Path(args.source_images).resolve()
    output = Path(args.output).resolve()
    # 最终数据推荐放在 source/train、source/val、source/test 中，脚本会沿用；
    # 当前少量平铺标注没有 split 时，才使用固定随机种子自动划分。
    json_files = sorted(source.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"{source} 中没有 X-AnyLabeling JSON")

    converted = []
    errors = []
    for json_path in json_files:
        try:
            image_path, lines = convert_json(json_path, source)
            relative_parts = json_path.relative_to(source).parts
            explicit_split = next(
                (part for part in relative_parts[:-1] if part in {"train", "val", "test"}),
                None,
            )
            converted.append((json_path, image_path, lines, explicit_split))
        except Exception as error:
            errors.append(f"{json_path.name}: {error}")

    if errors:
        print("以下标注必须先修复：")
        for error in errors:
            print(" -", error)
        raise SystemExit(1)

    has_explicit_splits = any(item[3] is not None for item in converted)
    if has_explicit_splits and not all(item[3] is not None for item in converted):
        raise ValueError("部分 JSON 位于 train/val/test，部分没有；请统一目录结构")
    if not has_explicit_splits:
        random.Random(args.seed).shuffle(converted)
    counts = {"train": 0, "val": 0, "test": 0}
    for index, (_, image_path, lines, explicit_split) in enumerate(converted):
        split = explicit_split or choose_split(
            index, len(converted), args.train_ratio, args.val_ratio
        )
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        destination_image = image_dir / image_path.name
        shutil.copy2(image_path, destination_image)
        (label_dir / f"{image_path.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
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

    print(f"成功转换 {len(converted)} 张已标注图片")
    print("划分：", counts)
    print("数据配置：", output / "data.yaml")
    if len(converted) < 30:
        print("警告：样本太少，只适合冒烟测试，不适合评估模型性能。")


if __name__ == "__main__":
    main()
