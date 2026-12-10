"""Multi-specialist PPO with simulator-verified recovery search.
Requires existing parkour.ppo_recovery, ppo_environment and ppo_specialist modules.
All paths in registry are relative to repository working directory (or absolute).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from argparse import Namespace
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO

from .ppo_environment import ACTIONS, ParkourEnv
from .ppo_recovery import act, demos, env_for, replay, signature, verify_recovery
from .ppo_specialist import SpecialistEnv, clone


def read(p: str | Path) -> dict[str, Any]:
    return json.loads(Path(p).read_text(encoding="utf8"))


def write(p: str | Path, obj: object) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    temp.replace(p)


def digest(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def record(path: Path, lo: int | None = None, hi: int | None = None) -> dict[str, Any]:
    path = Path(path)
    r: dict[str, Any] = {"path": str(path), "sha256": digest(path)}
    if lo is not None:
        r.update(start=lo, end=hi)
    return r


def model_load(r: dict[str, Any]) -> PPO:
    if digest(r["path"]) != r["sha256"]:
        raise ValueError("Checkpoint hash mismatch: " + r["path"])
    m = PPO.load(r["path"], device="cpu")  # pyright: ignore[reportUnknownMemberType]
    if (
        m.observation_space.shape != (24,)  # pyright: ignore[reportUnknownMemberType]
        or getattr(m.action_space, "n", 0) != len(ACTIONS)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    ):
        raise ValueError("Expected V5-compatible model")
    m.policy.set_training_mode(False)
    return m


class Router:
    def __init__(self, reg: dict[str, Any]) -> None:
        self.reg = reg
        self.map = reg["map"]
        if signature(self.map) != reg["platform_sha256"]:
            raise ValueError("Map hash mismatch")
        self.base = model_load(reg["base"])
        self.specialists: list[tuple[int, int, PPO]] = []
        for r in reg["specialists"]:
            self.specialists.append((r["start"], r["end"], model_load(r)))
        covered: set[int] = set()
        for lo, hi, _ in self.specialists:
            if lo < 1 or lo > hi or covered.intersection(range(lo, hi + 1)):
                raise ValueError("Invalid overlapping specialist ranges")
            covered.update(range(lo, hi + 1))
        self.candidate: tuple[int, int, PPO] | None = None

    def pick(self, j: int) -> PPO:
        if self.candidate is not None:
            lo, hi, m = self.candidate
            if lo <= j <= hi:
                return m
        for lo, hi, m in self.specialists:
            if lo <= j <= hi:
                return m
        return self.base

    def act(self, obs: np.ndarray, j: int, stochastic: bool = False) -> int:
        return act(self.pick(j), obs, stochastic)


def rollout(
    router: Router,
    env: ParkourEnv,
    seed: int = 17,
    stochastic: bool = False,
    trace: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obs, info = env.reset(seed=seed)
    rows: list[dict[str, Any]] = []
    while True:
        j = info["target_jump"]
        a = router.act(obs, j, stochastic)
        nxt, r, term, trunc, end = env.step(a)
        if trace:
            rows.append(
                {
                    "obs": obs.tolist(),
                    "action": a,
                    "target": j,
                    "after": dict(end),
                    "reward": r,
                }
            )
        obs, info = nxt, end
        if term or trunc:
            return rows, end


def evaluate(
    router: Router,
    episodes: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = env_for(router.map)
    try:
        with torch.random.fork_rng(devices=[]):  # pyright: ignore[reportUnknownMemberType]
            torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
            rows, det = rollout(router, env, seed)
            samples: list[dict[str, Any]] = []
            for i in range(episodes):
                # Independent RNG per episode prevents changes in one episode's
                # length from shifting the random stream for the next episode.
                torch.manual_seed(seed + i + 1)  # pyright: ignore[reportUnknownMemberType]
                samples.append(rollout(router, env, seed + i + 1, True, False)[1])
        return {
            "deterministic_jumps": det["jumps_completed"],
            "deterministic_failure": det["failed_jump"],
            "stochastic_mean": float(np.mean([s["jumps_completed"] for s in samples])),
            "stochastic_max": max(s["jumps_completed"] for s in samples),
            "stochastic_success": float(np.mean([s["is_success"] for s in samples])),
            "failures": dict(Counter(str(s["failed_jump"]) for s in samples)),
        }, rows
    finally:
        env.close()


def score(m: dict[str, Any]) -> tuple[int, float, float]:
    return (m["deterministic_jumps"], m["stochastic_success"], m["stochastic_mean"])


def target_range(
    router: Router,
    _rows: list[dict[str, Any]],
    det: dict[str, Any],
) -> tuple[int, int]:
    fail = det["failed_jump"]
    if fail is None:
        raise ValueError("Deterministic course already complete")
    lo = max(1, fail - 1)
    # Never overwrite an accepted specialist automatically.
    for a, b, _ in router.specialists:
        if a <= fail <= b:
            raise ValueError(
                "Failure inside existing specialist; use a separate refinement experiment"
            )
        if a <= lo <= b:
            lo = b + 1
    return lo, fail


def search(
    router: Router,
    lo: int,
    hi: int,
    trials: int,
    seed: int,
    max_recoveries: int = 16,
    stochastic_roots: int = 4,
) -> list[dict[str, Any]]:
    """Search from actual routed-policy states. No simulator guesses are labeled."""
    env = env_for(router.map)
    rng = np.random.default_rng(seed)
    expert = demos(router.map)
    corrections: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    try:
        with torch.random.fork_rng(devices=[]):  # pyright: ignore[reportUnknownMemberType]
            torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
            trace, _end = rollout(router, env)
            traces = [trace]
            for i in range(stochastic_roots):
                torch.manual_seed(seed + i + 1)  # pyright: ignore[reportUnknownMemberType]
                rows, _ = rollout(router, env, seed + i + 1, True)
                traces.append(rows)
            roots: list[tuple[list[int], list[float]]] = []
            for rows in traces:
                prev = [
                    i
                    for i, r in enumerate(rows)
                    if r["target"] == hi - 1 and r["target"] >= lo
                ]
                fail = [i for i, r in enumerate(rows) if r["target"] == hi]
                if not fail:
                    continue
                entry = [i for i, r in enumerate(rows) if r["target"] == lo]
                ids = list(
                    dict.fromkeys(
                        [
                            fail[0],
                            *[i for i in fail[1:] if rows[i]["obs"][6] > 0.5][:4],
                            *prev[-6:][::-1],
                            *entry[:1],
                        ]
                    )
                )
                for i in ids:
                    prefix = [r["action"] for r in rows[:i]]
                    k = tuple(prefix)
                    if k not in seen:
                        roots.append((prefix, rows[i]["obs"]))
                        seen.add(k)
            if not roots:
                return []
            unique: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
            for t in range(trials):
                root = t % len(roots)
                cycle = t // len(roots)
                prefix, expected = roots[root]
                obs, info = replay(env, prefix, expected)
                path: list[dict[str, Any]] = []
                last_j = info["target_jump"]
                first = (
                    ACTIONS.index("run_jump")
                    if cycle == 0
                    else (
                        (cycle - 1) % len(ACTIONS)
                        if cycle <= len(ACTIONS)
                        else int(rng.integers(len(ACTIONS)))
                    )
                )
                strategy = 0 if cycle == 0 else (cycle - 1) % 5
                hold = 1 if strategy == 0 else int(rng.integers(1, 5))
                # Later trials use demonstration suffixes and random proposals.
                offset = (
                    0
                    if strategy == 1
                    else int(rng.integers(max(1, len(expert.get(last_j, [])))))
                )
                for k in range(100):
                    j = info["target_jump"]
                    if j != last_j:
                        last_j = j
                        offset = 0
                    seq = expert.get(j, [])
                    if k < hold:
                        a = first
                    elif strategy in (1, 2) and offset < len(seq):
                        a = seq[offset]
                        offset += 1
                    elif strategy == 3 and rng.random() < 0.35:
                        a = int(rng.integers(len(ACTIONS)))
                    elif strategy == 4 and rng.random() < 0.65:
                        a = router.act(obs, j, True)
                    else:
                        a = router.act(obs, j)
                    nxt, _, term, trunc, end = env.step(a)
                    path.append({"obs": obs.tolist(), "action": a, "target": j})
                    if end["jumps_completed"] >= hi:
                        key = (tuple(prefix), tuple(r["action"] for r in path))
                        if key not in unique:
                            unique.add(key)
                            corrections.append(
                                {
                                    "prefix": prefix,
                                    "root_obs": expected,
                                    "failed_jump": hi,
                                    "path": path,
                                }
                            )
                            print(
                                json.dumps(
                                    {
                                        "trial": t + 1,
                                        "recovered_jump": hi,
                                        "root_target": path[0]["target"],
                                        "actions": len(path),
                                    }
                                ),
                                flush=True,
                            )
                        break
                    if term or trunc:
                        break
                    obs, info = nxt, end
                if (t + 1) % 40 == 0:
                    print(
                        f"Search {t + 1}/{trials}: {len(corrections)} recoveries",
                        flush=True,
                    )
                if len(corrections) >= max_recoveries:
                    break
    finally:
        env.close()
    return corrections


def dataset_for(
    router: Router,
    lo: int,
    hi: int,
    cs: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Reconstruct successful prefixes; include entry roots even if root==entry."""
    env = env_for(router.map)
    labels: dict[tuple[tuple[float, ...], int], tuple[np.ndarray, int]] = {}
    roots: dict[tuple[int, ...], dict[str, Any]] = {}

    def add(obs: np.ndarray, a: int) -> None:
        k = (tuple(float(v) for v in obs), int(a))
        labels[k] = (np.asarray(obs, np.float32), int(a))

    def root(prefix: list[int], obs: np.ndarray, entry: bool) -> None:
        key = tuple(prefix)
        if key not in roots or entry:
            roots[key] = {
                "prefix": list(prefix),
                "root_obs": list(map(float, obs)),
                "entry": entry,
            }

    try:
        for c in cs:
            if c["failed_jump"] != hi or not lo <= c["path"][0]["target"] <= hi:
                raise ValueError("Correction range mismatch")
            obs, info = env.reset(seed=17)
            prefix: list[int] = []
            full = [
                *((int(a), None) for a in c["prefix"]),
                *((r["action"], r) for r in c["path"]),
            ]
            for index, (action, row) in enumerate(full):
                if index == len(c["prefix"]):
                    if not np.allclose(obs, c["root_obs"], rtol=0, atol=1e-6):
                        raise ValueError("Root mismatch")
                    root(prefix, obs, False)
                j = info["target_jump"]
                if row is not None and (
                    j != row["target"]
                    or not np.allclose(obs, row["obs"], rtol=0, atol=1e-6)
                ):
                    raise ValueError("Correction replay mismatch")
                if lo <= j <= hi:
                    if j == lo and info.get("jump_steps", 0) == 0:
                        root(prefix, obs, True)
                    add(obs, action)
                obs, _, term, trunc, info = env.step(action)
                prefix.append(action)
                if term or trunc:
                    if index != len(full) - 1:
                        raise ValueError("Premature termination")
                    break
            if info["jumps_completed"] < hi:
                raise ValueError("Unsuccessful recovery")
    finally:
        env.close()
    if not labels or not roots:
        raise ValueError("Empty specialist dataset")
    x = [label[0] for label in labels.values()]
    y = [label[1] for label in labels.values()]
    return np.stack(x), np.array(y, np.int64), list(roots.values())


def load_dataset(router: Router, path: Path, lo: int, hi: int) -> list[dict[str, Any]]:
    d = read(path)
    if (
        d["map"] != router.map
        or d["platform_sha256"] != signature(router.map)
        or (d["start"], d["end"]) != (lo, hi)
    ):
        raise ValueError("Dataset map or range mismatch")
    if not d["corrections"]:
        raise ValueError("No successful recoveries; increase search budget")
    return d["corrections"]


def save_dataset(
    router: Router,
    lo: int,
    hi: int,
    path: Path,
    cs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if Path(path).exists():
        old = read(path)
        if (
            old["map"] != router.map
            or old["platform_sha256"] != signature(router.map)
            or (old["start"], old["end"]) != (lo, hi)
        ):
            raise ValueError("Existing dataset mismatch")
        cs = old["corrections"] + cs
    unique: dict[tuple[tuple[int, ...], tuple[int, ...]], dict[str, Any]] = {}
    for c in cs:
        k = (tuple(c["prefix"]), tuple(r["action"] for r in c["path"]))
        unique[k] = c
    cs = list(unique.values())
    # Validate all trajectories before persistence.
    for c in cs:
        if not verify_recovery(router.map, c):
            raise ValueError("Recovery failed validation")
    write(
        path,
        {
            "map": router.map,
            "platform_sha256": signature(router.map),
            "start": lo,
            "end": hi,
            "corrections": cs,
        },
    )
    return cs


def train(
    router: Router,
    a: Namespace | SimpleNamespace,
    lo: int,
    hi: int,
    cs: list[dict[str, Any]],
    out: Path,
    reg_path: Path,
) -> bool:
    for x, y, _ in router.specialists:
        if not (hi < x or lo > y):
            raise ValueError("Range overlaps frozen specialist")
    x, y, roots = dataset_for(router, lo, hi, cs)
    print(
        json.dumps(
            {
                "labels": len(y),
                "roots": len(roots),
                "entry_roots": sum(r["entry"] for r in roots),
                "counts": dict(Counter(map(int, y))),
            }
        ),
        flush=True,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    best = out / "specialist-best.zip"
    final = out / "specialist-final.zip"
    if best.exists() or final.exists():
        raise ValueError("Use a fresh output directory")
    baseline, _ = evaluate(router, a.episodes, a.seed)
    history = [{"stage": "baseline", **baseline}]
    best_score = score(baseline)
    print(json.dumps(history[-1]), flush=True)
    write(out / "history.json", history)
    model = PPO.load(router.reg["base"]["path"], device="cpu")  # pyright: ignore[reportUnknownMemberType]

    def assess(stage: str) -> None:
        nonlocal best_score
        router.candidate = (lo, hi, model)
        try:
            m, _ = evaluate(router, a.episodes, a.seed)
        finally:
            router.candidate = None
        accepted = score(m) > best_score
        history.append({"stage": stage, "accepted": accepted, **m})
        if accepted:
            model.save(best)
            best_score = score(m)
        print(json.dumps(history[-1]), flush=True)
        write(out / "history.json", history)

    for i in range(0, a.epochs, 10):
        clone(model, x, y, min(10, a.epochs - i), a.bc_lr, a.seed + i)
        assess(f"bc-{min(i + 10, a.epochs)}")
    env = SpecialistEnv(
        SimpleNamespace(map=router.map, end=hi, entry_prob=a.entry_prob), roots
    )
    try:
        if a.rounds:
            work = out / "working.zip"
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
    model.save(final)
    if not best.exists():
        print("No accepted specialist; registry unchanged", flush=True)
        return False
    # Validate saved candidate on a separate seed. Require deterministic
    # improvement for automatic registration; stochastic-only gains are archived.
    router.candidate = (lo, hi, PPO.load(best, device="cpu"))  # pyright: ignore[reportUnknownMemberType]
    try:
        confirm, trace = evaluate(router, a.confirm_episodes, a.confirm_seed)
    finally:
        router.candidate = None
    control, _ = evaluate(router, a.confirm_episodes, a.confirm_seed)
    write(
        out / "confirmation.json",
        {"baseline": control, "candidate": confirm, "trace": trace},
    )
    if confirm["deterministic_jumps"] <= control["deterministic_jumps"]:
        print("No deterministic improvement; registry unchanged", flush=True)
        return False
    for r in [router.reg["base"], *router.reg["specialists"]]:
        if digest(r["path"]) != r["sha256"]:
            raise RuntimeError("Frozen checkpoint changed")
    updated = dict(router.reg)
    updated["specialists"] = [*router.reg["specialists"], record(best, lo, hi)]
    write(reg_path, updated)
    print("Accepted specialist registered:", str(best), flush=True)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["init", "evaluate", "search", "train", "advance"]
    )
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--specialist", type=Path)
    p.add_argument("--map", choices=["1", "2", "3"], default="1")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--trials", type=int, default=800)
    p.add_argument("--max-recoveries", type=int, default=16)
    p.add_argument("--stochastic-roots", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--timesteps", type=int, default=8192)
    p.add_argument("--bc-lr", type=float, default=0.0003)
    p.add_argument("--learning-rate", type=float, default=0.0001)
    p.add_argument("--entry-prob", type=float, default=0.5)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=170)
    p.add_argument("--confirm-episodes", type=int, default=100)
    p.add_argument("--confirm-seed", type=int, default=999)
    p.add_argument("--max-stages", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)  # pyright: ignore[reportUnknownMemberType]
    if (
        min(
            a.episodes,
            a.confirm_episodes,
            a.trials,
            a.max_recoveries,
            a.timesteps,
            a.max_stages,
        )
        <= 0
        or min(a.epochs, a.rounds, a.stochastic_roots) < 0
        or not 0 <= a.entry_prob <= 1
    ):
        p.error("Invalid settings")
    if a.command == "init":
        if not a.base or a.registry.exists():
            p.error("Provide --base and a new registry path")
        reg: dict[str, Any] = {
            "map": a.map,
            "platform_sha256": signature(a.map),
            "base": record(a.base),
            "specialists": [],
        }
        if a.specialist:
            reg["specialists"].append(record(a.specialist, a.start or 18, a.end or 19))
        Router(reg)
        write(a.registry, reg)
        print(json.dumps(reg, indent=2))
        return
    router = Router(read(a.registry))
    if a.command == "evaluate":
        m, rows = evaluate(router, a.episodes, a.seed)
        if a.out:
            write(a.out, {"metrics": m, "trace": rows, "registry": router.reg})
        print(json.dumps(m, indent=2))
        return

    def bounds(router: Router) -> tuple[int, int] | None:
        env = env_for(router.map)
        try:
            rows, det = rollout(router, env)
            total = env.total_jumps
        finally:
            env.close()
        if det["is_success"]:
            return None
        lo, hi = target_range(router, rows, det)
        lo = a.start if a.start is not None else lo
        hi = a.end if a.end is not None else hi
        if not 1 <= lo <= hi <= total or hi != det["failed_jump"]:
            p.error("Range must end at current deterministic failure")
        if any(not (hi < x or lo > y) for x, y, _ in router.specialists):
            p.error("Range overlaps existing specialist")
        return lo, hi

    if a.command == "advance":
        if not a.out:
            p.error("--out directory required")
        if a.start is not None or a.end is not None:
            p.error("advance automatically selects ranges")
        for stage in range(a.max_stages):
            router = Router(read(a.registry))
            b = bounds(router)
            if b is None:
                print("Deterministic course complete")
                break
            lo, hi = b
            folder = a.out / f"j{lo}-{hi}"
            path = folder / "recoveries.json"
            if (folder / "specialist-final.zip").exists():
                raise ValueError("Stage directory already trained; use new --out")
            cs = save_dataset(
                router,
                lo,
                hi,
                path,
                search(
                    router,
                    lo,
                    hi,
                    a.trials,
                    a.seed + stage,
                    a.max_recoveries,
                    a.stochastic_roots,
                ),
            )
            if not cs:
                print("No recovery found; stopping")
                break
            if not train(router, a, lo, hi, cs, folder, a.registry):
                break
        return
    b = bounds(router)
    if b is None:
        print("Deterministic course complete")
        return
    lo, hi = b
    if a.command == "search":
        if not a.out:
            p.error("--out JSON required")
        cs = save_dataset(
            router,
            lo,
            hi,
            a.out,
            search(
                router, lo, hi, a.trials, a.seed, a.max_recoveries, a.stochastic_roots
            ),
        )
        print(json.dumps({"start": lo, "end": hi, "recoveries": len(cs)}, indent=2))
        return
    if not a.dataset or not a.out:
        p.error("--dataset and --out directory required")
    train(router, a, lo, hi, load_dataset(router, a.dataset, lo, hi), a.out, a.registry)


if __name__ == "__main__":
    main()
