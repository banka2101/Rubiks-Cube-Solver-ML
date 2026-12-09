"""按原始照片分组，将人工分类的贴纸整理为 CNN 数据集。"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


COLORS = ("blue", "green", "orange", "red", "white", "yellow")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/color_review/manifest.csv")
    parser.add_argument("--pool", default="data/color_pool")
    parser.add_argument("--output", default="data/color")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    pool = Path(args.pool)
    output = Path(args.output)
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    by_name = {Path(record["patch_path"]).name: record for record in records}
    if len(by_name) != len(records):
        raise ValueError("manifest 中存在重复文件名")

    classified: dict[str, tuple[Path, dict, str]] = {}
    ignored: list[str] = []
    for color in COLORS:
        for image in sorted((pool / color).glob("*.jpg")):
            record = by_name.get(image.name)
            if record is None:
                ignored.append(str(image))
                continue
            if image.name in classified:
                raise ValueError(f"同一贴纸进入多个颜色目录：{image.name}")
            classified[image.name] = (image, record, color)
    if not classified:
        raise ValueError("没有找到与 manifest 精确匹配的已分类贴纸")

    groups: dict[tuple[str, str], list[tuple[Path, dict, str]]] = defaultdict(list)
    for image, record, color in classified.values():
        groups[(record["cube_type"], record["source_image"])].append((image, record, color))
    group_keys = sorted(groups)
    random.Random(args.seed).shuffle(group_keys)
    test_count = round(len(group_keys) * args.test_ratio)
    val_count = round(len(group_keys) * args.val_ratio)
    group_splits = {
        group: "test" if index < test_count else "val" if index < test_count + val_count else "train"
        for index, group in enumerate(group_keys)
    }

    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}；请使用新目录，避免覆盖人工分类结果")
    for split in ("train", "val", "test"):
        for color in COLORS:
            (output / split / color).mkdir(parents=True, exist_ok=True)

    counts: dict[str, Counter] = defaultdict(Counter)
    with (output / "split_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "color", "file", "cube_type", "source_image", "row", "col"])
        for group in group_keys:
            split = group_splits[group]
            for image, record, color in groups[group]:
                shutil.copy2(image, output / split / color / image.name)
                writer.writerow([split, color, image.name, record["cube_type"], record["source_image"], record["row"], record["col"]])
                counts[split][color] += 1

    print(f"分组照片：{len(groups)}；分类贴纸：{len(classified)}；未采用改名/副本文件：{len(ignored)}")
    for split in ("train", "val", "test"):
        print(f"{split}: {sum(counts[split].values())} 张 {dict(counts[split])}")
    print(f"输出：{output.resolve()}")


if __name__ == "__main__":
    main()
