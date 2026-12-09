"""二阶魔方的几何状态、动作和强化学习环境。

二阶只有 8 个角块、24 张贴纸，没有固定中心块。因此本项目要求采集时
固定整体方向（默认白色朝上、绿色朝前、红色朝右），状态使用 24 个贴纸
位置表示。每个贴纸由三维 position 和外法向量 normal 唯一确定；动作是
绕某一外层法向量旋转 90/180/270 度，程序自动生成置换表。

这份实现的目标是“可读、可测试、可作为 RL 环境”，不是声称替代成熟的
专业二阶求解器。训练完成后仍建议用双向 BFS 或 IDA* 做正确性回退。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


FACE_NAMES: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")
FACE_NORMALS: dict[str, tuple[int, int, int]] = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}
ACTION_NAMES: tuple[str, ...] = tuple(
    move for face in FACE_NAMES for move in (face, face + "'", face + "2")
)
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}


def _face_slots(face: str) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """返回二阶一个面的 2×2 贴纸槽位，顺序为左上到右下。"""

    normal = FACE_NORMALS[face]
    slots = []
    for row in range(2):
        for col in range(2):
            # 二阶坐标只有 -1 和 +1；row/col 顺序对应观察者画面。
            horizontal = -1 if col == 0 else 1
            vertical = 1 if row == 0 else -1
            if face == "F":
                position = (horizontal, vertical, 1)
            elif face == "B":
                position = (-horizontal, vertical, -1)
            elif face == "U":
                position = (horizontal, 1, -vertical)
            elif face == "D":
                position = (horizontal, -1, vertical)
            elif face == "R":
                position = (1, vertical, -horizontal)
            elif face == "L":
                position = (-1, vertical, horizontal)
            else:  # pragma: no cover
                raise ValueError(face)
            slots.append((position, normal))
    return slots


SLOTS = tuple(slot for face in FACE_NAMES for slot in _face_slots(face))
SLOT_TO_INDEX = {slot: index for index, slot in enumerate(SLOTS)}


def _dot(a: Sequence[int], b: Sequence[int]) -> int:
    return int(sum(x * y for x, y in zip(a, b)))


def _cross(a: Sequence[int], b: Sequence[int]) -> tuple[int, int, int]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate_clockwise_90(
    vector: Sequence[int], axis: Sequence[int]
) -> tuple[int, int, int]:
    """按照正对该面的观察方向，顺时针旋转一个向量 90°。"""

    cross = _cross(axis, vector)
    projection = _dot(axis, vector)
    return tuple(-cross[i] + axis[i] * projection for i in range(3))


def _build_gather(action: str) -> np.ndarray:
    """生成 ``new_state = old_state[gather]`` 所需的索引表。"""

    face = action[0]
    turns = 3 if action.endswith("'") else 2 if action.endswith("2") else 1
    axis = FACE_NORMALS[face]
    destination = np.arange(24, dtype=np.int64)

    for source, (position, normal) in enumerate(SLOTS):
        new_position, new_normal = position, normal
        if _dot(position, axis) == 1:
            for _ in range(turns):
                new_position = _rotate_clockwise_90(new_position, axis)
                new_normal = _rotate_clockwise_90(new_normal, axis)
            destination[source] = SLOT_TO_INDEX[(new_position, new_normal)]

    gather = np.empty(24, dtype=np.int64)
    gather[destination] = np.arange(24, dtype=np.int64)
    return gather


ACTION_GATHERS = np.stack([_build_gather(action) for action in ACTION_NAMES])
SOLVED_STATE = np.repeat(np.arange(6, dtype=np.uint8), 4)
CORNER_INDICES = tuple(
    tuple(index for index, (slot_position, _) in enumerate(SLOTS) if slot_position == position)
    for position in sorted({position for position, _ in SLOTS})
)
SOLVED_CUBIES = sorted(tuple(sorted(SOLVED_STATE[list(indices)].tolist())) for indices in CORNER_INDICES)


def validate_state(state: np.ndarray) -> np.ndarray:
    """检查贴纸数量和八个角块的颜色组合。"""

    state = np.asarray(state)
    if state.shape != (24,) or not np.issubdtype(state.dtype, np.integer) or np.any(state < 0) or np.any(state > 5):
        raise ValueError("二阶状态必须是 24 个 0～5 编号")
    state = state.astype(np.uint8)
    if not np.array_equal(np.bincount(state, minlength=6), np.repeat(4, 6)):
        raise ValueError("二阶每种颜色必须恰好出现 4 次")
    cubies = sorted(tuple(sorted(state[list(indices)].tolist())) for indices in CORNER_INDICES)
    if cubies != SOLVED_CUBIES:
        raise ValueError("贴纸颜色无法组成八个合法的角块")
    twist_sum = 0
    for indices in CORNER_INDICES:
        position = SLOTS[indices[0]][0]
        parity = position[0] * position[1] * position[2]
        up_down_index = next(index for index in indices if state[index] in (0, 3))
        normal = SLOTS[up_down_index][1]
        if normal[0]:
            twist_sum += 1 if parity == 1 else 2
        elif normal[2]:
            twist_sum += 2 if parity == 1 else 1
    if twist_sum % 3:
        raise ValueError("角块朝向不合法：单个角块被扭转")
    return state


def apply_action(state: np.ndarray, action: int | str) -> np.ndarray:
    """执行一次动作，不修改传入数组。"""

    index = ACTION_TO_INDEX[action] if isinstance(action, str) else int(action)
    state = np.asarray(state, dtype=np.uint8)
    if state.shape != (24,):
        raise ValueError(f"二阶状态必须是 (24,)，实际为 {state.shape}")
    return state[ACTION_GATHERS[index]]


def apply_actions(state: np.ndarray, actions: Iterable[int | str]) -> np.ndarray:
    result = np.asarray(state, dtype=np.uint8).copy()
    for action in actions:
        result = apply_action(result, action)
    return result


def is_solved(state: np.ndarray) -> bool:
    return bool(np.array_equal(np.asarray(state), SOLVED_STATE))


def inverse_action(action: str) -> str:
    if action.endswith("2"):
        return action
    return action[0] if action.endswith("'") else action + "'"


def random_scramble(
    depth: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[str]]:
    """生成不连续转同一面的随机打乱。"""

    rng = rng or np.random.default_rng()
    state = SOLVED_STATE.copy()
    moves: list[str] = []
    previous_face = None
    for _ in range(depth):
        candidates = [
            name for name in ACTION_NAMES if name[0] != previous_face
        ]
        move = str(rng.choice(candidates))
        state = apply_action(state, move)
        moves.append(move)
        previous_face = move[0]
    return state, moves


def encode_state(state: np.ndarray) -> np.ndarray:
    """把 uint8 状态转换为神经网络使用的 int64 数组。"""

    state = np.asarray(state, dtype=np.uint8)
    if state.shape != (24,) or np.any(state > 5):
        raise ValueError("二阶状态必须是 24 个 0～5 编号")
    return state.astype(np.int64)


@dataclass
class Cube2Env:
    """最小 Gym 风格二阶环境。

    RL 训练代码只依赖 reset/step，不依赖 Gymnasium，避免初学者需要同时
    理解额外框架。奖励包含成功奖励和步数惩罚；课程深度由训练脚本控制。
    """

    scramble_depth: int = 1
    max_steps: int = 20
    success_reward: float = 10.0
    step_penalty: float = -0.05
    timeout_penalty: float = -1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.state = SOLVED_STATE.copy()
        self.steps = 0
        self.scramble_moves: list[str] = []

    def reset(self, depth: int | None = None) -> np.ndarray:
        actual_depth = self.scramble_depth if depth is None else int(depth)
        self.state, self.scramble_moves = random_scramble(actual_depth, self.rng)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.state = apply_action(self.state, action)
        self.steps += 1
        terminated = is_solved(self.state)
        truncated = self.steps >= self.max_steps and not terminated
        reward = (
            self.success_reward
            if terminated
            else self.timeout_penalty
            if truncated
            else self.step_penalty
        )
        return self.state.copy(), reward, terminated, truncated, {
            "solved": terminated,
            "steps": self.steps,
            "scramble": self.scramble_moves,
        }
