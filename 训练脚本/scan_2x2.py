"""六面照片 → YOLO Pose → OpenCV → 颜色 CNN → 二阶求解。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "模型源码"))

from dual_cube.checkpoint import load_2x2_checkpoint
from dual_cube.color_model import COLOR_NAMES, color_transform, default_color_checkpoint, load_color_model
from dual_cube.cube2 import apply_actions, is_solved, validate_state
from dual_cube.serialize import colors_to_face_ids_2x2_fixed_orientation
from dual_cube.solver2 import solve_2x2
from dual_cube.vision import split_face


FACE_NAMES = ("U", "R", "F", "D", "L", "B")


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def scan_face(model: YOLO, image_path: Path, device: str) -> tuple[np.ndarray, float]:
    return rectify(model, read_image(image_path), device, 2)


def rectify(model, image, device, order):
    image_path = "请正对镜头拍全四角，确认阶数正确"
    result = model.predict(image, imgsz=960, conf=0.25, iou=0.5, device=device, verbose=False)[0]
    if result.boxes is None or result.keypoints is None:
        raise ValueError(f"没有检测到目标面：{image_path}")
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    candidates = np.flatnonzero(class_ids == order - 2)
    if not len(candidates):
        raise ValueError(f"没有检测到 {order} 阶魔方：{image_path}")
    confidences = result.boxes.conf.cpu().numpy()
    index = int(candidates[np.argmax(confidences[candidates])])
    corners = result.keypoints.xy[index].cpu().numpy().astype(np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError(f"四角点无效：{image_path}")
    if cv2.contourArea(corners.reshape(-1, 1, 2)) < 100.0:
        raise ValueError(f"四角形成的面积过小：{image_path}")
    size = 384
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, matrix, (size, size)), float(confidences[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    for face in FACE_NAMES:
        parser.add_argument(f"--{face}", required=True, type=Path)
    parser.add_argument("--pose-model", default="outputs/yolo_pose/cube2_cube3_yolo26s_pose_300/weights/best.pt")
    parser.add_argument("--color-model", type=Path, default=default_color_checkpoint(Path("outputs")))
    parser.add_argument("--solver-model", default="outputs/2x2_policy_value.pt")
    parser.add_argument("--output", default="outputs/scan_2x2/result.json")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    torch_device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    pose = YOLO(args.pose_model)
    color_model = load_color_model(args.color_model, torch_device)
    solver, _ = load_2x2_checkpoint(args.solver_model, torch_device)
    transform = color_transform(False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    faces = {}
    colors = []
    for face_name in FACE_NAMES:
        image_path = getattr(args, face_name)
        rectified, detection_confidence = scan_face(pose, image_path, args.device)
        ok, encoded = cv2.imencode(".jpg", rectified)
        if ok:
            encoded.tofile(str(output.parent / f"{face_name}_rectified.jpg"))
        patches = split_face(rectified, 2)
        batch = torch.stack([
            transform(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)))
            for _, _, patch in patches
        ]).to(torch_device)
        with torch.inference_mode():
            probabilities = color_model(batch).softmax(dim=1).cpu().numpy()
        face_stickers = []
        for (row, col, _), probability in zip(patches, probabilities):
            color_index = int(probability.argmax())
            color = COLOR_NAMES[color_index]
            colors.append(color)
            face_stickers.append({"row": row, "col": col, "color": color, "confidence": float(probability[color_index])})
        faces[face_name] = {"image": str(image_path), "detection_confidence": detection_confidence, "stickers": face_stickers}

    state = validate_state(np.asarray(colors_to_face_ids_2x2_fixed_orientation(colors)))
    solution = solve_2x2(solver, state, torch_device)
    verified = solution.success and is_solved(apply_actions(state, solution.moves))
    payload = {
        "cube_type": "2x2",
        "face_order": FACE_NAMES,
        "faces": faces,
        "state": state.tolist(),
        "success": bool(verified),
        "moves": solution.moves if verified else [],
        "reason": solution.reason if verified else "solution_not_verified",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output.resolve()}")


if __name__ == "__main__":
    main()
