"""从人工 Pose JSON 生成颜色 CNN 用的贴纸小图。"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


KEYPOINT_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
CLASS_NAMES = {"2x2": "face_2x2", "3x3": "face_3x3"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"无法编码图片：{path}")
    encoded.tofile(str(path))


def find_image(source: Path, payload: dict, json_path: Path) -> Path:
    image_path = str(payload.get("imagePath", ""))
    candidate = json_path.parent / image_path
    if candidate.exists():
        return candidate
    for extension in IMAGE_EXTENSIONS:
        candidate = source / f"{json_path.stem}{extension}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"找不到 {json_path.name} 对应的原图")


def read_instances(json_path: Path, cube_type: str) -> tuple[Path, list[np.ndarray]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    source_image = find_image(json_path.parent, payload, json_path)
    groups: dict[int, list[dict]] = {}
    for shape in payload.get("shapes", []):
        group_id = shape.get("group_id")
        if group_id is not None:
            groups.setdefault(int(group_id), []).append(shape)

    expected_class = CLASS_NAMES[cube_type]
    instances: list[np.ndarray] = []
    errors: list[str] = []
    for group_id, shapes in groups.items():
        rectangles = [
            shape for shape in shapes
            if shape.get("shape_type") == "rectangle"
            and shape.get("label") == expected_class
        ]
        points = {
            shape.get("label"): shape
            for shape in shapes
            if shape.get("shape_type") == "point"
        }
        missing = [name for name in KEYPOINT_NAMES if name not in points]
        if len(rectangles) != 1 or missing:
            errors.append(
                f"group={group_id}: rectangle={len(rectangles)}, missing={missing}"
            )
            continue
        try:
            corners = np.array(
                [points[name]["points"][0] for name in KEYPOINT_NAMES],
                dtype=np.float32,
            )
        except (KeyError, IndexError, TypeError, ValueError):
            errors.append(f"group={group_id}: 关键点坐标无效")
            continue
        if not np.isfinite(corners).all() or np.allclose(corners, 0.0):
            errors.append(f"group={group_id}: 关键点全零或非有限")
            continue
        if cv2.contourArea(corners.reshape(-1, 1, 2)) < 100.0:
            errors.append(f"group={group_id}: 四角形成的面积过小")
            continue
        instances.append(corners)

    if errors:
        raise ValueError("；".join(errors))
    if not instances:
        raise ValueError("没有有效的 Pose 实例")
    return source_image, instances


def rectify(image: np.ndarray, corners: np.ndarray, size: int) -> np.ndarray:
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    return cv2.warpPerspective(image, matrix, (size, size))


def split_face(face: np.ndarray, grid_size: int, margin_ratio: float) -> list[tuple[int, int, np.ndarray]]:
    patches = []
    height, width = face.shape[:2]
    for row in range(grid_size):
        for col in range(grid_size):
            y1, y2 = round(row * height / grid_size), round((row + 1) * height / grid_size)
            x1, x2 = round(col * width / grid_size), round((col + 1) * width / grid_size)
            margin_y = round((y2 - y1) * margin_ratio)
            margin_x = round((x2 - x1) * margin_ratio)
            patch = face[y1 + margin_y:y2 - margin_y, x1 + margin_x:x2 - margin_x]
            patches.append((row, col, patch))
    return patches


def contact_sheet(items: list[tuple[str, np.ndarray]], columns: int, tile_size: int) -> np.ndarray:
    rows = max(1, (len(items) + columns - 1) // columns)
    sheet = np.full((rows * (tile_size + 26), columns * tile_size, 3), 245, dtype=np.uint8)
    for index, (label, image) in enumerate(items):
        row, col = divmod(index, columns)
        tile = cv2.resize(image, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        y = row * (tile_size + 26)
        x = col * tile_size
        sheet[y:y + tile_size, x:x + tile_size] = tile
        cv2.putText(sheet, label, (x + 3, y + tile_size + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-images", required=True)
    parser.add_argument("--source-json", default=None)
    parser.add_argument("--cube-type", choices=("2x2", "3x3"), required=True)
    parser.add_argument("--output", default="data/color_review")
    parser.add_argument("--rectified-size", type=int, default=384)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    source = Path(args.source_images).resolve()
    json_source = Path(args.source_json).resolve() if args.source_json else source
    output = Path(args.output).resolve()
    if args.clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    review_root = output / args.cube_type
    sheet_root = output / "contact_sheets"
    review_root.mkdir(parents=True, exist_ok=True)
    sheet_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.csv"
    write_header = not manifest_path.exists()
    manifest_file = manifest_path.open("a", newline="", encoding="utf-8-sig")
    manifest = csv.writer(manifest_file)
    if write_header:
        manifest.writerow(["patch_path", "source_image", "json_path", "cube_type", "group_id", "row", "col"])

    json_files = sorted(json_source.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"{json_source} 中没有 JSON")
    grid_size = int(args.cube_type[0])
    total = 0
    failures: list[str] = []
    for source_index, json_path in enumerate(json_files, start=1):
        try:
            image_path, instances = read_instances(json_path, args.cube_type)
            image = read_image(image_path)
            if image is None:
                raise ValueError("OpenCV 无法读取原图")
            for instance_index, corners in enumerate(instances, start=1):
                face = rectify(image, corners, args.rectified_size)
                source_folder = review_root / f"{json_path.stem}_g{instance_index:02d}"
                source_folder.mkdir(parents=True, exist_ok=True)
                write_image(source_folder / "rectified_face.jpg", face)
                sheet_items = []
                for row, col, patch in split_face(face, grid_size, args.margin):
                    patch_name = f"{args.cube_type}_{json_path.stem}_g{instance_index:02d}_r{row:02d}_c{col:02d}.jpg"
                    patch_path = source_folder / patch_name
                    write_image(patch_path, patch)
                    manifest.writerow([patch_path.relative_to(output).as_posix(), image_path.name, json_path.name, args.cube_type, instance_index, row, col])
                    sheet_items.append((f"r{row}c{col}", patch))
                    total += 1
                sheet = contact_sheet(sheet_items, grid_size, 150)
                write_image(sheet_root / f"{args.cube_type}_{json_path.stem}_g{instance_index:02d}.jpg", sheet)
        except Exception as error:
            failures.append(f"{json_path.name}: {error}")
    manifest_file.close()
    print(f"生成贴纸小图：{total} 张")
    print(f"输出目录：{output}")
    if failures:
        print("以下图片未生成，请修复后重跑：")
        for failure in failures:
            print(" -", failure)


if __name__ == "__main__":
    main()
