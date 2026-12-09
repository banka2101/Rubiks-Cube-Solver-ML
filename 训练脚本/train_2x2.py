"""用模型驱动的价值迭代训练二阶魔方策略价值网络。

目标是剩余步数：完成态为 0，其余状态按 1 + min_a V(s') 更新。
策略头学习价值最低的动作；成功率始终用固定随机种子的打乱状态评估。
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "模型源码"))

from dual_cube.checkpoint import save_2x2_checkpoint
from dual_cube.cube2 import ACTION_GATHERS, SOLVED_STATE, random_scramble
from dual_cube.models2 import PolicyValueNet2


def sample_states(batch_size: int, max_depth: int, rng: np.random.Generator) -> np.ndarray:
    states = []
    for _ in range(batch_size):
        depth = int(rng.integers(0, max_depth + 1))
        state, _ = random_scramble(depth, rng)
        states.append(state)
    return np.stack(states)


def make_evaluation_states(depths: list[int], episodes: int, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        depth: np.stack([random_scramble(depth, rng)[0] for _ in range(episodes)])
        for depth in depths
    }


def evaluate_policy(
    model: PolicyValueNet2,
    states_by_depth: dict[int, np.ndarray],
    device: torch.device,
    max_steps: int = 20,
) -> dict[int, float]:
    model.eval()
    results = {}
    with torch.inference_mode():
        for depth, initial in states_by_depth.items():
            states = initial.copy()
            solved = np.all(states == SOLVED_STATE, axis=1)
            seen = [{state.tobytes()} for state in states]
            for _ in range(max_steps):
                active = np.flatnonzero(~solved)
                if not len(active):
                    break
                logits, _ = model(torch.from_numpy(states[active].astype(np.int64)).to(device))
                actions = logits.argmax(dim=1).cpu().numpy()
                next_states = states[active[:, None], ACTION_GATHERS[actions]]
                for index, next_state in zip(active, next_states):
                    key = next_state.tobytes()
                    if key in seen[index]:
                        continue
                    seen[index].add(key)
                    states[index] = next_state
                    solved[index] = np.array_equal(next_state, SOLVED_STATE)
            results[depth] = float(solved.mean())
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-depth", type=int, default=11)
    parser.add_argument("--warmup-depth", type=int, default=2)
    parser.add_argument("--depth-stage-updates", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target-interval", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--output", default="outputs/2x2_policy_value.pt")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    online = PolicyValueNet2().to(device)
    target = copy.deepcopy(online).to(device).eval()
    target.requires_grad_(False)
    optimizer = torch.optim.AdamW(online.parameters(), lr=args.lr, weight_decay=1e-5)
    start_update = 1
    if args.resume:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        online.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        target.load_state_dict(online.state_dict())
        start_update = int(payload["update"]) + 1
    value_loss_fn = nn.SmoothL1Loss()
    policy_loss_fn = nn.CrossEntropyLoss(reduction="none")
    eval_depths = [1, 2, 3, 5, 7, 9, 11]
    evaluation_states = make_evaluation_states(eval_depths, args.eval_episodes, args.seed + 1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".csv")
    best_score = -1.0
    if output.exists():
        best_payload = torch.load(output, map_location="cpu", weights_only=False)
        best_score = float(np.mean(list(best_payload.get("success_by_depth", {}).values())))
    print(f"device={device}, parameters={sum(parameter.numel() for parameter in online.parameters()):,}", flush=True)

    with log_path.open("a" if args.resume else "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not args.resume:
            writer.writerow(["update", "curriculum_depth", "value_loss", "policy_loss", *[f"success_depth_{depth}" for depth in eval_depths]])
        for update in range(start_update, args.updates + 1):
            current_depth = min(args.max_depth, args.warmup_depth + (update - 1) // args.depth_stage_updates)
            states = sample_states(args.batch_size, current_depth, rng)
            next_states = states[:, ACTION_GATHERS]
            solved = np.all(states == SOLVED_STATE, axis=1)
            next_solved = np.all(next_states == SOLVED_STATE, axis=2)
            state_tensor = torch.from_numpy(states.astype(np.int64)).to(device)
            next_tensor = torch.from_numpy(next_states.reshape(-1, 24).astype(np.int64)).to(device)

            online.train()
            policy_logits, values = online(state_tensor)
            with torch.no_grad():
                _, next_values = target(next_tensor)
                next_values = next_values.reshape(args.batch_size, -1)
                next_values.masked_fill_(torch.from_numpy(next_solved).to(device), 0.0)
                best_next_values, best_actions = next_values.min(dim=1)
                solved_mask = torch.from_numpy(solved).to(device)
                value_targets = torch.where(solved_mask, 0.0, 1.0 + best_next_values)

            value_loss = value_loss_fn(values, value_targets)
            policy_losses = policy_loss_fn(policy_logits, best_actions)
            policy_loss = policy_losses[~solved_mask].mean() if (~solved_mask).any() else policy_losses.mean() * 0.0
            loss = value_loss + 0.5 * policy_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 5.0)
            optimizer.step()

            if update % args.target_interval == 0:
                target.load_state_dict(online.state_dict())

            if update % args.eval_interval == 0 or update == args.updates:
                success = evaluate_policy(online, evaluation_states, device)
                score = float(np.mean(list(success.values())))
                value_loss_number = value_loss.detach().item()
                policy_loss_number = policy_loss.detach().item()
                writer.writerow([update, current_depth, value_loss_number, policy_loss_number, *[success[depth] for depth in eval_depths]])
                handle.flush()
                print(f"update={update} depth={current_depth} value_loss={value_loss_number:.3f} policy_loss={policy_loss_number:.3f} success={success}", flush=True)
                metadata = dict(
                    update=update,
                    curriculum_depth=current_depth,
                    success_by_depth=success,
                    training_stage="model_based_value_iteration",
                    seed=args.seed,
                )
                save_2x2_checkpoint(output.with_name(output.stem + "_last.pt"), online, optimizer, **metadata)
                if score > best_score:
                    best_score = score
                    save_2x2_checkpoint(output, online, optimizer, **metadata)
    print(f"best_score={best_score:.3f}; checkpoint={output.resolve()}")


if __name__ == "__main__":
    main()
