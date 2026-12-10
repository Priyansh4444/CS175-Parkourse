"""Modular PPO: frozen base, learned specialist, verified recovery training.
Uses the shared recovery and environment modules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from argparse import Namespace
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
from stable_baselines3 import PPO

from .ppo_environment import ACTIONS, ParkourEnv
from .ppo_recovery import act, env_for, signature, verify_recovery


def write(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf8")


def rollout(
    base: PPO,
    specialist: PPO | None,
    map_number: str | int,
    lo: int,
    hi: int,
    seed: int,
    stochastic: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = env_for(map_number)
    rows: list[dict[str, Any]] = []
    try:
        obs, info = env.reset(seed=seed)
        while True:
            j = info["target_jump"]
            use = specialist is not None and lo <= j <= hi
            a = act(
                specialist if specialist is not None and use else base, obs, stochastic
            )
            nxt, reward, term, trunc, end = env.step(a)
            rows.append(
                {
                    "obs": obs.tolist(),
                    "action": a,
                    "target": j,
                    "controller": "specialist" if use else "base",
                    "after": end,
                    "reward": reward,
                }
            )
            obs, info = nxt, end
            if term or trunc:
                return rows, end
    finally:
        env.close()


def evaluate(
    base: PPO,
    specialist: PPO | None,
    a: Namespace | SimpleNamespace,
    episodes: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = a.episodes if episodes is None else episodes
    with torch.random.fork_rng(devices=[]):  # pyright: ignore[reportUnknownMemberType]
        torch.manual_seed(a.seed)  # pyright: ignore[reportUnknownMemberType]
        rows, det = rollout(base, specialist, a.map, a.start, a.end, a.seed)
        samples = [
            rollout(base, specialist, a.map, a.start, a.end, a.seed + i + 1, True)[1]
            for i in range(n)
        ]
    result = {
        "deterministic_jumps": det["jumps_completed"],
        "deterministic_failure": det["failed_jump"],
        "stochastic_mean": float(np.mean([x["jumps_completed"] for x in samples])),
        "stochastic_success": float(np.mean([x["is_success"] for x in samples])),
        "stochastic_max": max(x["jumps_completed"] for x in samples),
        "failures": dict(Counter(str(x["failed_jump"]) for x in samples)),
    }
    return result, rows


def score(r: dict[str, Any]) -> tuple[int, float, float]:
    return (r["deterministic_jumps"], r["stochastic_success"], r["stochastic_mean"])


def load_recoveries(a: Namespace | SimpleNamespace) -> list[dict[str, Any]]:
    d = json.loads(a.dataset.read_text(encoding="utf8"))
    if d["map"] != a.map or d["platform_sha256"] != signature(a.map):
        raise ValueError("Recovery dataset map or platform hash mismatch")
    cs: list[dict[str, Any]] = []
    for c in d["corrections"]:
        if c["failed_jump"] != a.end or not a.start <= c["path"][0]["target"] <= a.end:
            continue
        if not verify_recovery(a.map, c):
            raise ValueError("Recovery failed replay verification")
        cs.append(c)
    if not cs:
        raise ValueError("No compatible verified corrections")
    return cs


def gather(
    a: Namespace | SimpleNamespace,
    cs: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Add actual prefix decisions in specialist interval, then verified labels.
    Prefix is replayed only during dataset generation, never during evaluation.
    """
    x: list[np.ndarray | list[float]] = []
    y: list[int] = []
    roots: list[dict[str, Any]] = []
    seen: set[tuple[tuple[float, ...], int]] = set()
    env = env_for(a.map)
    try:
        for c in cs:
            obs, info = env.reset(seed=17)
            prefix: list[int] = []
            for action in c["prefix"]:
                j = info["target_jump"]
                if a.start <= j <= a.end:
                    if (
                        j == a.start
                        and info.get("jump_steps", 0) == 0
                        and not any(r["prefix"] == prefix for r in roots)
                    ):
                        roots.append(
                            {
                                "prefix": prefix.copy(),
                                "root_obs": obs.tolist(),
                                "entry": True,
                            }
                        )
                    key = (tuple(obs.tolist()), int(action))
                    if key not in seen:
                        x.append(obs.copy())
                        y.append(int(action))
                        seen.add(key)
                obs, _, term, trunc, info = env.step(int(action))
                prefix.append(int(action))
                if term or trunc:
                    raise RuntimeError("Unexpected terminal prefix")
            if not np.allclose(obs, c["root_obs"], rtol=0, atol=1e-6):
                raise RuntimeError("Root mismatch")
            roots.append(
                {"prefix": c["prefix"], "root_obs": c["root_obs"], "entry": False}
            )
            for r in c["path"]:
                if a.start <= r["target"] <= a.end:
                    key = (tuple(r["obs"]), int(r["action"]))
                    if key not in seen:
                        x.append(r["obs"])
                        y.append(int(r["action"]))
                        seen.add(key)
    finally:
        env.close()
    return np.asarray(x, np.float32), np.asarray(y, np.int64), roots


class SpecialistEnv(ParkourEnv):
    def __init__(
        self,
        a: Namespace | SimpleNamespace,
        roots: list[dict[str, Any]],
    ) -> None:
        super().__init__(a.map, mode="course", center_heading=True)
        self.roots = roots
        self.end_jump_specialist = a.end
        self.entry_prob = a.entry_prob
        self.entries = [r for r in roots if r["entry"]]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, _info = super().reset(seed=seed, options=options)
        pool = (
            self.entries
            if self.entries and self.np_random.random() < self.entry_prob
            else self.roots
        )
        root = pool[int(self.np_random.integers(len(pool)))]
        for action in root["prefix"]:
            obs, _, term, trunc, _info = self.step(int(action))
            if term or trunc:
                raise RuntimeError("Terminal specialist prefix")
        if not np.allclose(obs, root["root_obs"], rtol=0, atol=1e-6):
            raise RuntimeError("Specialist root mismatch")
        # Preserve absolute indices and the V5 observation encoding.
        self._goal = self.end_jump_specialist
        self._episode_kind = "section"
        return obs, self._info()


def clone(
    model: PPO,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    policy = model.policy
    policy.set_training_mode(True)
    opt = torch.optim.Adam(
        [
            *policy.mlp_extractor.policy_net.parameters(),
            *policy.action_net.parameters(),
        ],
        lr=lr,
    )
    counts = np.bincount(y, minlength=len(ACTIONS))
    weights = np.sqrt(counts.max() / np.maximum(counts, 1)).clip(1, 4)
    loss = torch.tensor(0.0)
    for epoch in range(epochs):
        for ids in np.array_split(
            rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 64)))
        ):
            d = policy.get_distribution(torch.as_tensor(x[ids]))
            w = torch.tensor(weights[y[ids]], dtype=torch.float32)
            loss = -(d.log_prob(torch.as_tensor(y[ids])) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()  # pyright: ignore[reportUnknownMemberType]
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()  # pyright: ignore[reportUnknownMemberType]
        if (epoch + 1) % 10 == 0 or epoch == 0:
            with torch.no_grad():
                pred = (
                    cast(
                        torch.distributions.Categorical,
                        policy.get_distribution(torch.as_tensor(x)).distribution,
                    )
                    .probs.argmax(1)
                    .numpy()
                )
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "bc_loss": float(loss.detach()),
                            "accuracy": float(np.mean(pred == y)),  # pyright: ignore[reportUnknownArgumentType]
                        }
                    ),
                    flush=True,
                )
    policy.set_training_mode(False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["evaluate", "train", "audit"])
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--specialist", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--map", choices=["1", "2"], default="1")
    p.add_argument("--start", type=int, default=18)
    p.add_argument("--end", type=int, default=19)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bc-lr", type=float, default=0.0003)
    p.add_argument("--learning-rate", type=float, default=0.0001)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--timesteps", type=int, default=8192)
    p.add_argument("--entry-prob", type=float, default=0.5)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=170)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)  # pyright: ignore[reportUnknownMemberType]
    if (
        not 1 <= a.start <= a.end
        or a.episodes < 1
        or min(a.epochs, a.rounds, a.timesteps) < 0
        or not 0 <= a.entry_prob <= 1
    ):
        p.error("Invalid parameters")
    if a.command != "evaluate" and a.dataset is None:
        p.error("--dataset required")
    base = PPO.load(a.base, device="cpu")  # pyright: ignore[reportUnknownMemberType]
    base.policy.set_training_mode(False)
    if (
        base.observation_space.shape != (24,)  # pyright: ignore[reportUnknownMemberType]
        or getattr(base.action_space, "n", 0) != 10  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    ):
        p.error("Expected V5-compatible model")
    if a.command == "evaluate":
        specialist = PPO.load(a.specialist, device="cpu") if a.specialist else None  # pyright: ignore[reportUnknownMemberType]
        result, rows = evaluate(base, specialist, a)
        write(a.out, {"metrics": result, "trace": rows})
        print(json.dumps(result, indent=2))
        return
    cs = load_recoveries(a)
    x, y, roots = gather(a, cs)
    print(
        json.dumps(
            {
                "verified_recoveries": len(cs),
                "unique_labels": len(y),
                "entry_roots": sum(r["entry"] for r in roots),
                "action_counts": dict(Counter(map(int, y))),
            }
        ),
        flush=True,
    )
    baseline, _rows = evaluate(base, None, a)
    print("Baseline", json.dumps(baseline), flush=True)
    if a.command == "audit":
        write(
            a.out,
            {
                "baseline": baseline,
                "recoveries": len(cs),
                "labels": len(y),
                "entry_roots": sum(r["entry"] for r in roots),
            },
        )
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    best = a.out.with_name(a.out.stem + "-best.zip")
    history = a.out.with_suffix(".history.json")
    if best.exists() or a.out.exists():
        p.error("Choose a new output path")
    digest = hashlib.sha256(a.base.read_bytes()).hexdigest()
    model = PPO.load(a.specialist or a.base, device="cpu")  # pyright: ignore[reportUnknownMemberType]
    # Baseline specialist is identical to frozen base, so rollback is exact.
    base.save(best)
    best_score = score(baseline)
    records = [{"stage": "baseline", **baseline}]
    write(
        history,
        {
            "base_sha256": digest,
            "map": a.map,
            "start": a.start,
            "end": a.end,
            "records": records,
        },
    )

    def assess(stage: str) -> None:
        nonlocal best_score
        result, _ = evaluate(base, model, a)
        accepted = score(result) > best_score
        records.append({"stage": stage, "accepted": accepted, **result})
        print(json.dumps(records[-1]), flush=True)
        if accepted:
            model.save(best)
            best_score = score(result)
        write(
            history,
            {
                "base_sha256": digest,
                "map": a.map,
                "start": a.start,
                "end": a.end,
                "records": records,
            },
        )

    if a.epochs:
        # Test intermediate BC checkpoints: do not discard nonaccepted candidate
        # during the supervised phase, since later epochs may improve it.
        for i in range(0, a.epochs, 10):
            clone(model, x, y, min(10, a.epochs - i), a.bc_lr, a.seed + i)
            assess(f"bc-{min(i + 10, a.epochs)}")
    env = SpecialistEnv(a, roots)
    try:
        if a.rounds and a.timesteps:
            # Continue the locally trained candidate even if not yet accepted;
            # preserve best full-course policy independently.
            work = a.out.with_name(a.out.stem + "-working.zip")
            model.save(work)
            model = PPO.load(  # pyright: ignore[reportUnknownMemberType]
                work,
                env=env,
                device="cpu",
                learning_rate=a.learning_rate,
                n_epochs=5,
                ent_coef=0.003,
                seed=a.seed,
            )
            for rnd in range(a.rounds):
                model.learn(total_timesteps=a.timesteps, reset_num_timesteps=False)  # pyright: ignore[reportUnknownMemberType]
                assess(f"ppo-{rnd + 1}")
    finally:
        env.close()
    model.save(a.out)
    if hashlib.sha256(a.base.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Base checkpoint changed")
    print("Best specialist:", best, "; frozen base:", a.base, flush=True)


if __name__ == "__main__":
    main()
