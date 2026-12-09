"""二阶 Policy-Value 检查点工具。"""

from __future__ import annotations

from pathlib import Path

import torch

from .models2 import PolicyValueNet2


def save_2x2_checkpoint(path: str | Path, model: PolicyValueNet2, optimizer=None, **metadata) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config_dict,
        "cube_type": "2x2",
        "state_encoding": "24_facelets_uint8_fixed_orientation",
        "action_names": ["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2", "D", "D'", "D2", "L", "L'", "L2", "B", "B'", "B2"],
        **metadata,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_2x2_checkpoint(path: str | Path, device: torch.device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("cube_type") != "2x2":
        raise ValueError("这不是二阶 Policy-Value 检查点")
    model = PolicyValueNet2(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload
