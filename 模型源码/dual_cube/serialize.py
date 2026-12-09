"""双模式状态 JSON 序列化和颜色映射辅助函数。"""

from __future__ import annotations

from collections import Counter


def validate_color_list(colors: list[str], cube_type: str) -> None:
    expected = 24 if cube_type == "2x2" else 54 if cube_type == "3x3" else 0
    if expected == 0:
        raise ValueError("cube_type 必须是 2x2 或 3x3")
    if len(colors) != expected:
        raise ValueError(f"{cube_type} 应有 {expected} 张贴纸，实际为 {len(colors)}")
    counts = Counter(colors)
    missing = [color for color in ("white", "yellow", "red", "orange", "blue", "green") if counts[color] != expected // 6]
    if missing:
        raise ValueError(f"颜色数量不满足每种 {expected // 6} 张：{missing}")


def colors_to_face_ids_3x3(colors: list[str]) -> list[int]:
    """三阶根据六个中心块建立现实颜色→URFDLB 身份映射。"""

    validate_color_list(colors, "3x3")
    face_names = ("U", "R", "F", "D", "L", "B")
    centers = [colors[4], colors[13], colors[22], colors[31], colors[40], colors[49]]
    if len(set(centers)) != 6:
        raise ValueError("三阶六个中心块必须互不相同")
    mapping = {color: index for index, color in enumerate(centers)}
    return [mapping[color] for color in colors]


def colors_to_face_ids_2x2_fixed_orientation(colors: list[str]) -> list[int]:
    """二阶没有中心块，要求采集时固定白 U、红 R、绿 F 的方向。"""

    validate_color_list(colors, "2x2")
    # 这里假设采集协议已经固定：U/R/F/D/L/B 的现实颜色分别为白/红/绿/黄/橙/蓝。
    expected_order = ("white", "red", "green", "yellow", "orange", "blue")
    mapping = {color: index for index, color in enumerate(expected_order)}
    return [mapping[color] for color in colors]
