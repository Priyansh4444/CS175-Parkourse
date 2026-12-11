"""Bounded simulator recovery search, dataset aggregation and PPO.
Run as python -m parkour.ppo_recovery from the repository root. Offline only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from stable_baselines3 import PPO

from .courses import DATA, jump_count
from .ppo_environment import ACTIONS, ParkourEnv


def env_for(map_number: str | int) -> ParkourEnv:
    return ParkourEnv(str(map_number), mode="course", center_heading=True)


def act(model: PPO, obs: np.ndarray, stochastic: bool = False) -> int:
    return int(np.asarray(model.predict(obs, deterministic=not stochastic)[0]).item())


def run(
    model: PPO,
    env: ParkourEnv,
    seed: int = 17,
    stochastic: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obs, info = env.reset(seed=seed)
    rows: list[dict[str, Any]] = []
    while True:
        a = act(model, obs, stochastic)
        nxt, r, term, trunc, end = env.step(a)
        rows.append(
            {
                "obs": obs.copy(),
                "action": a,
                "info": dict(info),
                "after": dict(end),
                "reward": r,
            }
        )
        obs, info = nxt, end
        if term or trunc:
            return rows, end


def evaluate(
    model: PPO,
    map_number: str | int,
    episodes: int = 10,
    seed: int = 170,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = env_for(map_number)
    try:
        with torch.random.fork_rng(devices=[]):  # pyright: ignore[reportUnknownMemberType]
            torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
            rows, det = run(model, env, seed)
            samples = [run(model, env, seed + i + 1, True)[1] for i in range(episodes)]
        return {
            "deterministic_jumps": det["jumps_completed"],
            "deterministic_failure": det["failed_jump"],
            "stochastic_mean": float(np.mean([r["jumps_completed"] for r in samples])),
            "stochastic_success": float(np.mean([r["is_success"] for r in samples])),
            "stochastic_max": max(r["jumps_completed"] for r in samples),
            "failures": dict(Counter(str(r["failed_jump"]) for r in samples)),
        }, rows
    finally:
        env.close()


def replay(
    env: ParkourEnv,
    prefix: list[int],
    expected: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    obs, info = env.reset(seed=17)
    for a in prefix:
        obs, _, term, trunc, info = env.step(int(a))
        if term or trunc:
            raise RuntimeError("Prefix terminated before recovery root")
    if expected is not None and not np.allclose(obs, expected, rtol=0, atol=1e-6):
        raise RuntimeError("Prefix replay did not reproduce the policy state")
    return obs, info


def demos(map_number: str | int) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    with (DATA / f"map{map_number}-demonstration.csv").open(
        newline="", encoding="utf8"
    ) as f:
        for row in csv.DictReader(f):
            if row["action"] in ACTIONS:
                groups.setdefault(int(row["platform"]) + 1, []).append(
                    ACTIONS.index(row["action"])
                )
    return groups


def signature(map_number: str | int) -> str:
    return hashlib.sha256(
        (DATA / f"map{map_number}-platforms.csv").read_bytes()
    ).hexdigest()


def recover(
    model: PPO,
    map_number: str | int,
    rows: list[dict[str, Any]],
    failed_jump: int,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Search from actual visited states, with exact action-prefix replay.
    Success means landing on the failed target, not a distance heuristic.
    Search is bounded and incomplete; no solution is a legitimate outcome.
    """
    rng = np.random.default_rng(seed)
    env = env_for(map_number)
    expert = demos(map_number)
    # Start at the failed jump's first decision, then grounded decisions in
    # that jump and in the preceding jump. Can change the preceding landing.
    roots = [i for i, r in enumerate(rows) if r["info"]["target_jump"] == failed_jump]
    if not roots:
        env.close()
        return []
    first = roots[0]
    previous = [
        i
        for i, r in enumerate(rows[:first])
        if r["info"]["target_jump"] == failed_jump - 1
    ]
    roots = list(
        dict.fromkeys(
            [
                first,
                *[i for i in roots[1:] if rows[i]["obs"][6] > 0.5][:4],
                *previous[-6:][::-1],
            ]
        )
    )
    # Only select actual pre-action states; the prefix includes every earlier action.
    successes: list[dict[str, Any]] = []
    try:
        for t in range(trials):
            root = roots[t % len(roots)]
            prefix = [r["action"] for r in rows[:root]]
            obs, info = replay(env, prefix, rows[root]["obs"])
            path: list[dict[str, Any]] = []
            # First round tests immediate run_jump at every root. Later rounds
            # try all actions and short macro sequences, then use policy/expert proposals.
            first_action = (
                ACTIONS.index("run_jump")
                if t < len(roots)
                else (t // len(roots) - 1) % len(ACTIONS)
            )
            strategy = (t // (len(roots) * len(ACTIONS))) % 4
            hold = int(rng.integers(1, 5)) if strategy else 1
            demo_offset = int(
                rng.integers(0, max(1, len(expert.get(info["target_jump"], []))))
            )
            current_jump = info["target_jump"]
            for k in range(100):
                j = info["target_jump"]
                if j != current_jump:
                    current_jump, demo_offset = j, 0
                seq = expert.get(j, [])
                if k < hold:
                    a = first_action
                elif strategy == 1 and seq and demo_offset < len(seq):
                    a = seq[demo_offset]
                    demo_offset += 1
                elif strategy == 2 and rng.random() < 0.35:
                    a = int(rng.integers(len(ACTIONS)))
                elif strategy == 3 and rng.random() < 0.5:
                    a = act(model, obs, True)
                else:
                    a = act(model, obs)
                nxt, _reward, term, trunc, end = env.step(a)
                path.append({"obs": obs.tolist(), "action": a, "target": j})
                if end["jumps_completed"] >= failed_jump:
                    successes.append(
                        {
                            "prefix": prefix,
                            "root_obs": rows[root]["obs"].tolist(),
                            "failed_jump": failed_jump,
                            "path": path,
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "search_trial": t + 1,
                                "root": root,
                                "recovered_jump": failed_jump,
                                "actions": len(path),
                            }
                        ),
                        flush=True,
                    )
                    break
                if term or trunc:
                    break
                obs, info = nxt, end
            if (t + 1) % 20 == 0:
                print(
                    f"Search {t + 1}/{trials}: {len(successes)} successful recoveries",
                    flush=True,
                )
            if len(successes) >= 8:
                break
    finally:
        env.close()
    return successes


def verify_recovery(map_number: str | int, correction: dict[str, Any]) -> bool:
    env = env_for(map_number)
    try:
        obs, info = replay(env, correction["prefix"], correction["root_obs"])
        for row in correction["path"]:
            if not np.allclose(obs, row["obs"], rtol=0, atol=1e-6):
                raise RuntimeError("Correction state mismatch")
            obs, _, term, trunc, info = env.step(row["action"])
            if term or trunc:
                break
        return info["jumps_completed"] >= correction["failed_jump"]
    finally:
        env.close()


class BranchEnv(ParkourEnv):
    """PPO sees only its own actions after a replayed recovery prefix."""

    def __init__(
        self,
        map_number: str | int,
        corrections: list[dict[str, Any]],
        branch_prob: float = 0.5,
    ) -> None:
        super().__init__(str(map_number), mode="course", center_heading=True)
        self.corrections = corrections
        self.branch_prob = branch_prob

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        if self.corrections and self.np_random.random() < self.branch_prob:
            c = self.corrections[int(self.np_random.integers(len(self.corrections)))]
            for a in c["prefix"]:
                obs, _, term, trunc, info = self.step(a)
                if term or trunc:
                    raise RuntimeError("Recovery prefix terminated")
            if not np.allclose(obs, c["root_obs"], rtol=0, atol=1e-6):
                raise RuntimeError("Recovery prefix mismatch")
            # Keep absolute target index and physics state; end after recovered
            # jump plus one, where possible. Prefix rewards are never collected.
            self._goal = min(self.total_jumps, c["failed_jump"] + 1)
            self._episode_kind = "section"
            # Info keeps absolute platform progress for consistency with V5.
            # Prefix rewards are discarded and never enter the PPO rollout.
            info = self._info()
        return obs, info


def clone_corrections(
    model: PPO,
    corrections: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    updates: int,
    lr: float,
    seed: int,
) -> None:
    """Train on verified recovery labels plus frozen baseline distribution.
    Anchors protect earlier skills; they are not labeled as expert successes.
    """
    if not corrections or updates <= 0:
        return
    rng = np.random.default_rng(seed)
    x = np.asarray([r["obs"] for c in corrections for r in c["path"]], np.float32)
    y = np.asarray([r["action"] for c in corrections for r in c["path"]], np.int64)
    ax = torch.as_tensor(np.asarray([r["obs"] for r in anchors], np.float32))
    policy = model.policy
    policy.set_training_mode(False)
    with torch.no_grad():
        old = (
            cast(
                torch.distributions.Categorical,
                policy.get_distribution(ax).distribution,
            )
            .probs.detach()
            .clone()
        )
    policy.set_training_mode(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_bc = torch.tensor(0.0)
    loss_anchor = torch.tensor(0.0)
    for _i in range(updates):
        idx = rng.integers(len(x), size=64)
        ai = rng.integers(len(ax), size=128)
        dist = policy.get_distribution(torch.as_tensor(x[idx]))
        loss_bc = -dist.log_prob(torch.as_tensor(y[idx])).mean()
        logp = cast(
            torch.distributions.Categorical,
            policy.get_distribution(ax[ai]).distribution,
        ).logits
        loss_anchor = torch.nn.functional.kl_div(logp, old[ai], reduction="batchmean")
        loss = loss_bc + 5.0 * loss_anchor
        optimizer.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]
    policy.set_training_mode(False)
    print(
        json.dumps(
            {
                "bc_loss": float(loss_bc.detach()),
                "anchor_kl": float(loss_anchor.detach()),
                "labels": len(x),
            }
        ),
        flush=True,
    )


def score(result: dict[str, Any]) -> tuple[int, float, float]:
    return (
        result["deterministic_jumps"],
        result["stochastic_mean"],
        result["stochastic_success"],
    )


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def save(model: PPO, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["evaluate", "search", "train"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--map", choices=["1", "2"], default="1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--trials", type=int, default=240)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument(
        "--timesteps", type=int, default=16384, help="PPO timesteps per round"
    )
    p.add_argument("--bc-updates", type=int, default=20)
    p.add_argument("--bc-lr", type=float, default=2e-5)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--branch-prob", type=float, default=0.5)
    p.add_argument(
        "--episodes", type=int, default=10, help="Stochastic evaluation episodes"
    )
    p.add_argument("--seed", type=int, default=170)
    a = p.parse_args()
    if (
        min(a.trials, a.rounds, a.episodes) < 1
        or a.timesteps < 0
        or a.bc_updates < 0
        or not 0 <= a.branch_prob <= 1
    ):
        p.error("Invalid training budget or probability")
    torch.set_num_threads(1)
    if (
        a.command == "train"
        and a.out.with_name(a.out.stem + "-course-best.zip").exists()
    ):
        p.error("Output best checkpoint already exists; choose a new --out name")
    model = PPO.load(a.model, device="cpu")  # pyright: ignore[reportUnknownMemberType]
    if (
        model.observation_space.shape != (24,)  # pyright: ignore[reportUnknownMemberType]
        or getattr(model.action_space, "n", 0) != 10  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    ):
        p.error("Use a V5 24-feature, 10-action PPO checkpoint")
    result, rows = evaluate(model, a.map, a.episodes, a.seed)
    print("Baseline:", json.dumps(result), flush=True)
    if a.command == "evaluate":
        write_json(a.out, result)
        return
    dataset = a.dataset or (
        a.out if a.command == "search" else a.out.with_suffix(".recoveries.json")
    )
    corrections: list[dict[str, Any]] = []
    if dataset.exists():
        data = json.loads(dataset.read_text(encoding="utf8"))
        if data["map"] != a.map or data["platform_sha256"] != signature(a.map):
            p.error("Dataset map/geometry mismatch")
        corrections = data["corrections"]
        if not all(verify_recovery(a.map, c) for c in corrections):
            p.error("Stored recovery no longer succeeds")

    def persist() -> None:
        write_json(
            dataset,
            {
                "map": a.map,
                "platform_sha256": signature(a.map),
                "corrections": corrections,
            },
        )

    def collect(rows: list[dict[str, Any]], result: dict[str, Any], seed: int) -> None:
        j = result["deterministic_failure"]
        if j is not None:
            corrections.extend(recover(model, a.map, rows, j, a.trials, seed))
        persist()

    if a.command == "search":
        collect(rows, result, a.seed)
        print(f"Verified recovery trajectories: {len(corrections)}; dataset: {dataset}")
        return
    best = a.out.with_name(a.out.stem + "-course-best.zip")
    save(model, best)
    best_score = score(result)
    history = [{"round": 0, "stage": "baseline", **result}]
    history_path = a.out.with_suffix(".history.json")
    write_json(history_path, history)

    def assess(stage: str, round_number: int) -> None:
        nonlocal best_score, result, rows
        candidate, trace = evaluate(model, a.map, a.episodes, a.seed)
        accepted = score(candidate) > best_score
        history.append(
            {"round": round_number, "stage": stage, "accepted": accepted, **candidate}
        )
        print(json.dumps(history[-1]), flush=True)
        if accepted:
            best_score = score(candidate)
            result, rows = candidate, trace
            save(model, best)
        write_json(history_path, history)

    for rnd in range(1, a.rounds + 1):
        if result["deterministic_jumps"] == jump_count(a.map):
            print("Deterministic course complete; stopping search.")
            break
        # Use stored search results on the first round, then aggregate fresh
        # corrections on states encountered by the current accepted policy.
        if rnd > 1 or not corrections:
            collect(rows, result, a.seed + rnd)
        if not corrections:
            print(
                "No verified recovery found; no imitation update performed. Increase search budget or inspect preceding landing."
            )
            break
        anchors = [
            r
            for r in rows
            if r["info"]["target_jump"] < result["deterministic_failure"]
        ]
        if not anchors:
            anchors = rows
        clone_corrections(
            model, corrections, anchors, a.bc_updates, a.bc_lr, a.seed + rnd
        )

        assess("imitation", rnd)
        if a.timesteps:
            env = BranchEnv(a.map, corrections, a.branch_prob)
            try:
                # Reload candidate with new learning schedule and optimizer;
                # keep exact V5 observation/action ordering.
                candidate_path = a.out.with_name(a.out.stem + "-working.zip")
                save(model, candidate_path)
                model = PPO.load(  # pyright: ignore[reportUnknownMemberType]
                    candidate_path,
                    env=env,
                    device="cpu",
                    learning_rate=a.learning_rate,
                    n_epochs=5,
                    ent_coef=0.003,
                    seed=a.seed + rnd,
                )
                model.learn(total_timesteps=a.timesteps, reset_num_timesteps=False)  # pyright: ignore[reportUnknownMemberType]
                assess("ppo", rnd)
            finally:
                env.close()
        # Never continue a regressed model. Restart from accepted checkpoint.
        model = PPO.load(best, device="cpu")  # pyright: ignore[reportUnknownMemberType]
    save(model, a.out)
    print("Best accepted checkpoint:", best, flush=True)


if __name__ == "__main__":
    main()
