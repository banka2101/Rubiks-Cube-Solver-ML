"""二阶动作表和状态编码的快速测试。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "模型源码"))

import numpy as np

from dual_cube.cube2 import ACTION_GATHERS, ACTION_NAMES, CORNER_INDICES, SOLVED_STATE, apply_action, apply_actions, is_solved, random_scramble, validate_state
from dual_cube.serialize import colors_to_face_ids_2x2_fixed_orientation


def main() -> None:
    for action in ACTION_NAMES:
        assert is_solved(apply_actions(SOLVED_STATE, [action] * 4)), action
        inverse = action if action.endswith("2") else action[0] if action.endswith("'") else action + "'"
        assert is_solved(apply_actions(SOLVED_STATE, [action, inverse])), action
    for index in range(len(ACTION_NAMES)):
        assert np.array_equal(SOLVED_STATE[ACTION_GATHERS[index]], apply_action(SOLVED_STATE, index))

    palette = ("white", "red", "green", "yellow", "orange", "blue")
    colors = [palette[int(value)] for value in SOLVED_STATE]
    assert colors_to_face_ids_2x2_fixed_orientation(colors) == SOLVED_STATE.tolist()

    rng = np.random.default_rng(2026)
    for _ in range(100):
        state, moves = random_scramble(11, rng)
        assert sorted(state.tolist()) == sorted(SOLVED_STATE.tolist())
        validate_state(state)
        assert not is_solved(state) or not moves
    impossible = SOLVED_STATE.copy()
    indices = CORNER_INDICES[0]
    impossible[list(indices)] = impossible[list(indices)][[1, 2, 0]]
    try:
        validate_state(impossible)
    except ValueError:
        pass
    else:
        raise AssertionError("单角扭转应被拒绝")
    print("二阶动作逆元、四次旋转、颜色守恒测试通过")


if __name__ == "__main__":
    main()
