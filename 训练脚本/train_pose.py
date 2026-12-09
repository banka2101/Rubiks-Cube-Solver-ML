"""训练 YOLO11/YOLO26 四角点 Pose 模型。"""

from __future__ import annotations

import argparse
from pathlib import Path


class SequentialThreadPool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def imap(self, function=None, iterable=None, **kwargs):
        function = function or kwargs["func"]
        iterable = iterable or kwargs["iterable"]
        for item in iterable:
            yield function(item)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/cube_face_pose_all_240/data.yaml")
    parser.add_argument("--model", default="yolo26s-pose.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--name", default="cube2_cube3_yolo26s_pose_300")
    args = parser.parse_args()

    data = Path(args.data)
    model_path = Path(args.model)
    if not data.exists():
        raise FileNotFoundError(f"找不到数据配置：{data.resolve()}")
    if not model_path.exists() and not str(args.model).startswith("yolo"):
        raise FileNotFoundError(f"找不到预训练权重：{model_path.resolve()}")

    from ultralytics import YOLO
    import ultralytics.data.dataset as dataset_module

    dataset_module.ThreadPool = SequentialThreadPool

    model = YOLO(args.model)
    # 使用绝对 project 路径，避免某些 Ultralytics 版本把相对路径再次拼到
    # 全局 runs/pose 目录下，形成 runs/pose/outputs/... 的嵌套目录。
    project_dir = (Path.cwd() / "outputs" / "yolo_pose").resolve()
    model.train(
        task="pose",
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        pretrained=True,
        project=str(project_dir),
        name=args.name,
        exist_ok=False,
        seed=2026,
        deterministic=True,
        # 小数据集只使用适度增强，避免透视和颜色被扭曲得不自然。
        degrees=10.0,
        translate=0.10,
        scale=0.35,
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        close_mosaic=10,
    )


if __name__ == "__main__":
    main()
