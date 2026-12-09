"""二阶学习型求解和精确搜索回退。

纯 RL 策略不能从理论上保证每个状态成功，所以本模块明确提供：

1. policy/value 网络的贪心接口；
2. 网络引导的简单 beam search；
3. 深度限制双向 BFS，作为小深度正确性回退和训练验证工具。

正式工程可以将第三项替换成完整 IDA* 或预计算的二阶距离表。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .cube2 import ACTION_GATHERS, ACTION_NAMES, SOLVED_STATE, apply_action, inverse_action, is_solved, validate_state


@dataclass
class Solve2Result:
    success: bool
    moves: list[str]
    reason: str
    expanded_nodes: int = 0


def greedy_policy_solve(model, state: np.ndarray, device: torch.device, max_steps: int = 20) -> Solve2Result:
    """只用网络每一步选最高动作，适合测量策略本身的成功率。"""

    current = state.copy()
    moves: list[str] = []
    visited: set[bytes] = set()
    model.eval()
    for _ in range(max_steps):
        if is_solved(current):
            return Solve2Result(True, moves, "solved")
        key = current.tobytes()
        if key in visited:
            return Solve2Result(False, moves, "policy_loop")
        visited.add(key)
        tensor = torch.from_numpy(current).long().unsqueeze(0).to(device)
        with torch.inference_mode():
            output = model(tensor)
            # PolicyValue 网络约定返回 (policy_logits, value)。
            logits = output[0] if isinstance(output, tuple) else output
            action = int(logits.argmax(1).item())
        current = apply_action(current, action)
        moves.append(ACTION_NAMES[action])
    return Solve2Result(False, moves, "step_limit")


def beam_policy_solve(
    model,
    state: np.ndarray,
    device: torch.device,
    beam_width: int = 64,
    max_steps: int = 14,
) -> Solve2Result:
    """用价值网络估计剩余步数，逐层保留最有希望的状态。"""

    if is_solved(state):
        return Solve2Result(True, [], "already_solved")
    model.eval()
    frontier = [(np.asarray(state, dtype=np.uint8).copy(), ())]
    seen = {frontier[0][0].tobytes()}
    expanded = 0
    for _ in range(max_steps):
        candidates = []
        for current, path in frontier:
            previous_face = path[-1] // 3 if path else None
            for action in range(len(ACTION_NAMES)):
                if action // 3 == previous_face:
                    continue
                next_state = current[ACTION_GATHERS[action]]
                key = next_state.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                next_path = path + (action,)
                expanded += 1
                if np.array_equal(next_state, SOLVED_STATE):
                    return Solve2Result(True, [ACTION_NAMES[index] for index in next_path], "beam", expanded)
                candidates.append((next_state, next_path))
        if not candidates:
            break
        scores = []
        with torch.inference_mode():
            for start in range(0, len(candidates), 1024):
                batch = np.stack([item[0] for item in candidates[start:start + 1024]])
                _, values = model(torch.from_numpy(batch.astype(np.int64)).to(device))
                scores.extend(values.cpu().tolist())
        best_indices = np.argsort(scores)[:beam_width]
        frontier = [candidates[int(index)] for index in best_indices]
    return Solve2Result(False, [], "beam_exhausted", expanded)


def bidirectional_bfs(state: np.ndarray, max_depth: int = 11) -> Solve2Result:
    """深度限制双向 BFS；用于可靠回退和验证，不是完整数据库构建器。"""

    from .cube2 import SOLVED_STATE

    state_key = state.tobytes()
    if is_solved(state):
        return Solve2Result(True, [], "already_solved")

    # 先从目标状态建立到 max_depth//2 的反向层。
    backward: dict[bytes, list[str]] = {SOLVED_STATE.tobytes(): []}
    queue = deque([SOLVED_STATE.copy()])
    backward_depth = max_depth // 2
    while queue:
        current = queue.popleft()
        path = backward[current.tobytes()]
        if len(path) >= backward_depth:
            continue
        for action_name in ACTION_NAMES:
            next_state = apply_action(current, action_name)
            key = next_state.tobytes()
            if key in backward:
                continue
            # backward 中保存的是“从这个状态到 solved”的动作序列。
            backward[key] = [inverse_action(action_name)] + path
            queue.append(next_state)

    front = deque([(state.copy(), [])])
    seen = {state_key}
    expanded = 0
    forward_depth = max_depth - backward_depth
    while front:
        current, path = front.popleft()
        expanded += 1
        suffix = backward.get(current.tobytes())
        if suffix is not None:
            return Solve2Result(True, path + suffix, "bfs", expanded)
        if len(path) >= forward_depth:
            continue
        for action_name in ACTION_NAMES:
            next_state = apply_action(current, action_name)
            key = next_state.tobytes()
            if key in seen:
                continue
            seen.add(key)
            front.append((next_state, path + [action_name]))

    return Solve2Result(False, [], "bfs_depth_exhausted", expanded)


def solve_2x2(model, state: np.ndarray, device: torch.device, method: str = "policy") -> Solve2Result:
    """统一二阶入口；失败时调用可靠的深度回退。"""

    state = validate_state(state)
    if method == "policy":
        result = greedy_policy_solve(model, state, device)
        if result.success:
            return result
        for beam_width in (64, 256, 1024):
            result = beam_policy_solve(model, state, device, beam_width=beam_width, max_steps=16)
            if result.success:
                return result
    elif method != "bfs":
        raise ValueError("method 只能是 policy 或 bfs")
    return bidirectional_bfs(state, max_depth=11)
