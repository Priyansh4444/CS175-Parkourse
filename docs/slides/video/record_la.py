"""Record the 2-jump lookahead planner playing a map on the live server, off-screen.

Before each jump it copies the live bot's state into the simulator, tries the
Q-table's plans best-first, and takes the first that lands *and* leaves some
plan that lands the next jump. Recording pauses while it thinks.

A separate viewer client (CourseViewer, spectator) runs on a virtual Hyprland
monitor; the server console moves its camera to a side view of each jump
before the bot takes it. Frames are grabbed from the virtual monitor with grim.

Run from the CS175-Parkourse-deep checkout:
  PYTHONPATH=. uv run --group deep python /path/record_best.py MAP MODEL.pkl OUT.mp4
"""

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from random import Random

from parkour.jumpgym.results.ceiling import restore
from parkour.jumpgym.results.gap import planner
from parkour.jumpgym.results.hill import Learner, Variant

from parkour.jumpgym.env import map_env
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS, PlanEnv

LIVE = Path(__file__).resolve().parent
CMD = LIVE / "cmd"
CLIENT_ROOT = Path("/home/pronsh/School/CS175/final-project/minecraft/client")
GAME = Path("/home/pronsh/School/parkour-runs/visible-final-20261109/game")
MONITOR, FPS = "PARKOUR", 30
WORKSPACE = next(
    m["activeWorkspace"]["name"]
    for m in json.loads(
        subprocess.check_output(["hyprctl", "monitors", "-j"], text=True)
    )
    if m["name"] == MONITOR
)

map_number, table_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SERVER_LOG = LIVE / f"server-map{map_number}.log"


def console(*lines: str) -> None:
    with CMD.open("w") as pipe:
        pipe.write("".join(line + "\n" for line in lines))


def wait_log(text: str, timeout: float = 120) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if text in SERVER_LOG.read_text(errors="ignore"):
            return
        time.sleep(0.5)
    raise TimeoutError(text)


def hypr(lua: str) -> None:
    subprocess.run(["hyprctl", "dispatch", lua], check=False, capture_output=True)


def viewer_cmd(game_dir: Path) -> list[str]:
    base = json.loads(
        Path(
            "/home/pronsh/School/parkour-runs/visible-final-20261109/viewer-command.json"
        ).read_text()
    )
    jars = [
        str(CLIENT_ROOT / "client.jar") if j.endswith("/client.jar") else j
        for j in base[6].split(":")
    ]
    return [
        str(CLIENT_ROOT / "runtime/jdk-25.0.5+8/bin/java"),
        "-Xms512M",
        "-Xmx2G",
        "--enable-native-access=ALL-UNNAMED",
        f"-Djava.library.path={CLIENT_ROOT / 'natives'}",
        "-cp",
        ":".join(jars),
        "net.minecraft.client.main.Main",
        "--username", "CourseViewer", "--version", "26.1.2",
        "--gameDir", str(game_dir),
        "--assetsDir", str(CLIENT_ROOT / "assets"), "--assetIndex", "30",
        "--uuid", "3ec4375e-b667-3a8d-b15a-bbca139aa6d8",
        "--accessToken", "0", "--clientId", "0", "--xuid", "0",
        "--userType", "legacy", "--versionType", "release",
        "--width", "1920", "--height", "1080",
        "--quickPlayMultiplayer", "127.0.0.1:25566",
    ]  # fmt: skip


def set_option(opts: str, key: str, value: str) -> str:
    if re.search(rf"^{key}:", opts, re.M):
        return re.sub(rf"^{key}:.*$", f"{key}:{value}", opts, flags=re.M)
    return opts + f"\n{key}:{value}"


def centre(p) -> tuple[float, float, float]:
    return ((p.min_x + p.max_x) / 2, p.top_y, (p.min_z + p.max_z) / 2)


def side_camera(a, b) -> str:
    """Stand off to the side of the jump from a to b, looking at its middle."""
    (ax, ay, az), (bx, by, bz) = centre(a), centre(b)
    dx, dz = bx - ax, bz - az
    length = math.hypot(dx, dz) or 1.0
    px, pz = -dz / length, dx / length
    back = 0.25  # a little behind the middle, so the run-up is in view
    mx, mz = ax + dx * (0.5 - back * 0.4), az + dz * (0.5 - back * 0.4)
    my = max(ay, by) + 1.0
    dist = max(6.5, 1.4 * length)
    cx, cy, cz = mx + px * dist, my + 2.2, mz + pz * dist
    return (
        f"tp CourseViewer {cx:.2f} {cy:.2f} {cz:.2f} facing {mx:.2f} {my:.2f} {mz:.2f}"
    )


class Recorder(threading.Thread):
    def __init__(self, path: Path) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE,
        )  # fmt: skip
        self.t0 = 0.0
        self.paused = threading.Event()
        self.n = 0

    def pause(self) -> None:
        self.paused.set()

    def resume(self) -> None:
        self.t0 = time.monotonic() - self.n / FPS  # the video skips the thinking time
        self.paused.clear()

    def run(self) -> None:
        assert self.ffmpeg.stdin is not None
        self.t0 = time.monotonic()
        n = 0
        while not self.stop_flag.is_set():
            if self.paused.is_set():
                time.sleep(0.01)
                continue
            frame = subprocess.run(
                ["grim", "-o", MONITOR, "-t", "ppm", "-"], capture_output=True
            ).stdout
            # Keep the clock: repeat a frame if a grab ran late.
            due = int((time.monotonic() - self.t0) * FPS) + 1
            if self.paused.is_set():
                continue
            while n < due:
                self.ffmpeg.stdin.write(frame)
                n += 1
            self.n = n
            wait = self.t0 + n / FPS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()

    def now(self) -> float:
        return self.n / FPS if self.paused.is_set() else time.monotonic() - self.t0


def main() -> None:
    table = Learner(Variant.parse("base"), Random(0))
    table.table = load(table_path)
    sim = PlanEnv(map_env(map_number))
    sim.reset(options={"jump": 1})
    think = planner(sim, table, 2)

    def act(obs, live) -> int:
        bot = live.parkour
        restore(sim, 0, bot.jump, dict(bot.frame))
        return think(obs)

    with tempfile.TemporaryDirectory(prefix="viewer-") as tmp:
        game_dir = Path(tmp) / "game"
        shutil.copytree(GAME, game_dir)
        opts = (game_dir / "options.txt").read_text()
        for key, value in {
            "pauseOnLostFocus": "false",
            "chatVisibility": "2",
            "soundCategory_master": "0.0",
            "tutorialStep": "none",
            "renderDistance": "12",
            "fov": "0.25",
            "onboardAccessibility": "false",
            "skipMultiplayerWarning": "true",
        }.items():
            opts = set_option(opts, key, value)
        (game_dir / "options.txt").write_text(opts)

        console(
            "time set noon", "weather clear", "gamerule send_command_feedback false"
        )
        viewer = subprocess.Popen(
            viewer_cmd(game_dir),
            stdout=(LIVE / "viewer.log").open("w"),
            stderr=subprocess.STDOUT,
        )
        try:
            wait_log("CourseViewer joined the game")
            console("gamemode spectator CourseViewer")
            # Find the viewer window and park it, fullscreen, on the virtual monitor.
            address = None
            for _ in range(60):
                clients = json.loads(
                    subprocess.check_output(["hyprctl", "clients", "-j"], text=True)
                )
                address = next(
                    (c["address"] for c in clients if c.get("pid") == viewer.pid), None
                )
                if address:
                    break
                time.sleep(0.5)
            if address is None:
                raise RuntimeError("viewer window not found")
            hypr(
                f"hl.dsp.window.move({{ workspace = '{WORKSPACE}', "
                f"window = 'address:{address}', follow = false }})"
            )
            time.sleep(1.0)
            hypr(f"hl.dsp.window.fullscreen({{ window = 'address:{address}' }})")

            env = PlanEnv(map_env(map_number, live=True))
            course = env.parkour.courses[0]
            last = len(course) - 1
            _rng, events = Random(0), []
            try:
                obs, _ = env.reset(options={"jump": 1})
                # Opening shot: high behind the start, looking down the course.
                (sx, sy, sz), (nx, ny, nz) = centre(course[0]), centre(course[3])
                console(
                    f"tp CourseViewer {sx - (nx - sx) * 1.2:.2f} {sy + 9:.2f} "
                    f"{sz - (nz - sz) * 1.2:.2f} facing {nx:.2f} {ny:.2f} {nz:.2f}"
                )
                time.sleep(6.0)  # chunks load, join toasts fade
                rec = Recorder(out)
                rec.start()
                time.sleep(2.5)
                jump = 1
                while jump <= last:
                    console(side_camera(course[jump - 1], course[jump]))
                    time.sleep(0.6)
                    rec.pause()
                    t0 = time.perf_counter()
                    plan = act(obs, env)
                    think_s = time.perf_counter() - t0
                    rec.resume()
                    start = rec.now()
                    obs, _, terminated, _, info = env.step(plan)
                    events.append(
                        {"jump": jump, "landed": bool(info["landed"]),
                         "t_start": round(start, 2), "t_end": round(rec.now(), 2),
                         "think_s": round(think_s, 3),
                         "plan": vars(PLANS[plan])}
                    )  # fmt: skip
                    print(json.dumps(events[-1]), flush=True)
                    time.sleep(0.5)
                    jump += 1
                    if jump <= last and (not info["landed"] or terminated):
                        # Catch the bot before a fall into the void can kill it.
                        cx, cy, cz = centre(course[jump - 1])
                        console(f"tp ParkourseBot {cx:.2f} {cy + 0.2:.2f} {cz:.2f}")
                        time.sleep(0.4)
                        for attempt in range(
                            4
                        ):  # a far teleport can outrun chunk loading
                            try:
                                obs, _ = env.reset(options={"jump": jump})
                                break
                            except RuntimeError:
                                # A fall into the void kills the bot; log it in again.
                                if attempt == 3:
                                    raise
                                env.close()
                                console("gamerule immediate_respawn true")
                                time.sleep(4.0)
                                env = PlanEnv(map_env(map_number, live=True))
                                console(side_camera(course[jump - 1], course[jump]))
                # Closing shot: above the finish, looking back.
                (fx, fy, fz), (px, _py, pz) = (
                    centre(course[last]),
                    centre(course[last - 3]),
                )
                console(
                    f"tp CourseViewer {fx + (fx - px) * 0.8:.2f} {fy + 7:.2f} "
                    f"{fz + (fz - pz) * 0.8:.2f} facing {fx:.2f} {fy:.2f} {fz:.2f}"
                )
                time.sleep(3.0)
                rec.stop_flag.set()
                rec.join()
            finally:
                env.close()
                sim.close()
            (out.with_suffix(".json")).write_text(json.dumps(events, indent=1))
            print(json.dumps({"landed": sum(e["landed"] for e in events),
                              "jumps": len(events)}))  # fmt: skip
        finally:
            viewer.terminate()
            viewer.wait(timeout=15)


if __name__ == "__main__":
    main()
