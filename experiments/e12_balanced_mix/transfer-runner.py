"""e09 on the balanced mix: tables, DQNs, ceilings, scores, with at most SLOTS CPUs busy."""

import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict

R = Path("/home/pronsh/School/parkour-runs/balanced-20261209/transfer")
REPO = Path("/home/pronsh/School/CS175-Parkourse-merge")
M = [
    "uv",
    "run",
    "--locked",
    "--group",
    "deep",
    "python",
    "-m",
    "experiments.e09_geometry_transfer.transfer",
]
SLOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
GROUPS = ("control", "flat", "flat4", "gap3", "gap4", "drop3", "up1")
LEARNERS = ("table-base", "dqn", "dqn-final")


class Job(TypedDict):
    name: str
    args: list[str]
    weight: int
    needs: list[Path]
    done: Path


jobs: list[Job] = []


def add(name: str, args: list[str], weight: int, needs: list[Path], done: Path) -> None:
    jobs.append(Job(name=name, args=args, weight=weight, needs=needs, done=done))


for g in GROUPS:
    add(
        f"dqn-{g}",
        ["dqn", "--group", g, "--steps", "300000", "--out", str(R / f"dqn-{g}")],
        4,
        [],
        R / f"dqn-{g}/meta.json",
    )
for g in GROUPS:
    add(
        f"table-base-{g}",
        [
            "table",
            "--variant",
            "base",
            "--group",
            g,
            "--runs",
            "120000",
            "--log-runs",
            "0",
            "--out",
            str(R / f"table-base-{g}"),
        ],
        1,
        [],
        R / f"table-base-{g}/meta.json",
    )
for seed, parts in ((999, 3), (5151, 3)):
    for p in range(parts):
        add(
            f"ceiling-{seed}-{p}",
            [
                "ceiling",
                "--seed",
                str(seed),
                "--part",
                str(p),
                "--parts",
                str(parts),
                "--out",
                str(R / f"ceiling-{seed}-{p}.json"),
            ],
            1,
            [],
            R / f"ceiling-{seed}-{p}.json",
        )
for seed in (999, 5151):
    for g in GROUPS:
        for learner in LEARNERS:
            run = learner.removesuffix("-final")
            out = R / f"score-{seed}/{learner}-{g}.json"
            add(
                f"score-{seed}-{learner}-{g}",
                [
                    "score",
                    "--learner",
                    learner,
                    "--path",
                    str(R / f"{run}-{g}"),
                    "--seed",
                    str(seed),
                    "--out",
                    str(out),
                ],
                1,
                [R / f"{run}-{g}/meta.json"],
                out,
            )

(R / "logs").mkdir(parents=True, exist_ok=True)
for s in (999, 5151):
    (R / f"score-{s}").mkdir(exist_ok=True)
adopted = set(sys.argv[2:])  # jobs an earlier runner started that are still going
running: dict[str, tuple[subprocess.Popen[bytes] | None, Job, float]] = {
    j["name"]: (None, j, time.time()) for j in jobs if j["name"] in adopted
}
pending: list[Job] = [
    j for j in jobs if not j["done"].exists() and j["name"] not in adopted
]
failed: list[str] = []
while pending or running:
    for name, (proc, job, began) in list(running.items()):
        if proc is None:
            if job["done"].exists():
                del running[name]
                print(f"{time.strftime('%H:%M:%S')} done {name} (adopted)", flush=True)
            continue
        if proc.poll() is not None:
            del running[name]
            ok = proc.returncode == 0 and job["done"].exists()
            print(
                f"{time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED'} {name} ({time.time() - began:.0f}s)",
                flush=True,
            )
            if not ok:
                failed.append(name)
    used = sum(job["weight"] for _, job, _ in running.values())
    dead = {j["done"] for j in jobs if j["name"] in failed}
    for job in list(pending):
        if any(n in dead for n in job["needs"]):
            pending.remove(job)
            failed.append(job["name"])
            continue
        if not all(n.exists() for n in job["needs"]) or used + job["weight"] > SLOTS:
            continue
        # Keep the log open when handing it to Popen for subprocess output.
        log = open(R / "logs" / f"{job['name']}.log", "w")  # noqa: SIM115
        proc = subprocess.Popen(
            M + job["args"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT
        )
        running[job["name"]] = (proc, job, time.time())
        pending.remove(job)
        used += job["weight"]
        print(
            f"{time.strftime('%H:%M:%S')} start {job['name']} (busy {used})", flush=True
        )
    time.sleep(5)
print("all finished; failed:", failed, flush=True)
