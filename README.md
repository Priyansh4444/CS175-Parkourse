# Parkourse

A CS 175 project on learning Minecraft parkour jumps with tabular Q-learning.

The main learner makes **one decision per jump, while the bot is on the ground**. It faces the target, so every jump reads as a straight jump. A Q-table maps what the bot sees along that line to a jump routine timed in ticks: back up, sprint, sprint-jump, then sprint in the air. The policy is never asked again until the bot lands, so there are no midair decisions.

| First jump of each map, learned policy only | Map 1 | Map 2 | Map 3 |
| --- | ---: | ---: | ---: |
| Grounded table, 100 starts shifted up to 0.2 blocks (simulator) | 100/100 | 100/100 | 100/100 |
| Grounded table, nominal + 49 shifted starts (live Minecraft) | 50/50 | 50/50 | 50/50 |
| Per-step table trained from the nominal start (simulator, same 100 starts) | 27/100 | 7/100 | 1/100 |
| mineflayer-pathfinder 2.4.5 with parkour enabled (live, nominal start) | 20/20 | no path found | no path found |

See [results/README.md](results/README.md) for how each number was produced, the decision-time benchmark, the rotation test, and the encyclopedia benchmark. Shifted starts change the per-step table's results, while the grounded table's results are unchanged under rotation and move (see results).

## Setup

Use Bash on Linux or macOS, or Git Bash on Windows. Install these tools.

- [Node.js 22.18+ with npm](https://nodejs.org/en/download)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for Python tools and the smoke test
- Java 25 and the [Minecraft Java 26.1.2 server JAR](https://www.minecraft.net/en-us/article/minecraft-java-edition-26-1-2)

From the repo root, install the locked dependencies.

```sh
npm ci
uv sync --locked --python 3.11
```

## Run a course map

Get the shared `maps.zip` from the project team and unzip it outside the repo. Pass the closed world folder containing `level.dat` to the server.

```sh
unzip /path/to/maps.zip -d "$HOME/parkourse-maps"
MINECRAFT_EULA=true ./scripts/headless /path/to/server.jar "$HOME/parkourse-maps/Map 1"
```

Wait for `Done`, then run `node src/minecraft.ts` in another terminal. Paste the reset request for the world you loaded.

| World folder | Reset request |
| --- | --- |
| `Map 1` | `{"op":"reset","start":[19.5,-7,10.5],"yaw":0}` |
| `map 2` | `{"op":"reset","start":[4.5,-5,-8.5],"yaw":0}` |
| `MAP 3` | `{"op":"reset","start":[-1.5,50,5.5],"yaw":0}` |

Paste `{"op":"step","action":"run_jump"}` to test one action. The bot takes actions you send it. Routing is a TODO.

Each action returns two client physics frames by default with position in blocks, velocity in blocks per tick, and ground contact. Replies are JSON lines on stdout with either a `result` or an `error`. Reset settles within 0.15 blocks of the start. The actions are `idle`, `walk`, `run`, `walk_jump`, `run_jump`, `back`, `sneak`, `left`, `right`, and `run_left`. Set `"ticks":1` on a step to request one frame.

The headless server runs without a game window and plays on a copy of the map. Set `JAVA` to your Java 25 binary if needed. Set `PARKOURSE_RUN_DIR` to an unused folder for a fresh copy. Set `PARKOURSE_PORT` in each terminal to change the default port. Type `stop` in the server console before switching maps.

## Learn first jumps: grounded tabular Q-learning

```sh
uv run --locked python -m parkour.grounded train
uv run --locked python -m parkour.grounded evaluate checkpoints/grounded-maps.json
```

Training fills the table in the offline simulator from starts shifted up to 0.25 blocks around each map's start, which takes about 7 minutes. Each episode picks a routine epsilon-greedily for the binned start, plays it, and averages the return into `Q[state][routine]`. With one decision per jump there is no next state, so the Q-learning target is the return itself.

Evaluation freezes the greedy policy and plays 100 starts per map. To run the same checkpoint in Minecraft, start that map's server as shown above and add `--live --map N`.

```sh
uv run --locked python -m parkour.grounded evaluate checkpoints/grounded-maps.json --live --map 3
```

The state bins the room to the takeoff edge (0.0125 blocks, the finest because it decides the jump tick), room behind the bot, the gap, the landing depth, and the height change, all measured along the line from the bot to the target center. Rotating, mirroring, or moving a jump leaves both the state and every simulated outcome unchanged (`parkour/test_invariance.py`).

## Encyclopedia benchmark

`parkour/maps/encyclopedia-jumps.csv` lists the 65 block-to-block jumps from Maxaraxa's [Minecraft Parkour Encyclopedia](https://docs.google.com/spreadsheets/d/1hQzEFG6RBvlly71WHPX-Ly1etf7neel8GPU-Xs30-IM/edit?gid=0). To test generalization, train on generated jumps that never appear in it, then evaluate on all 65. The evaluator also reports how many starts any routine can land from.

```sh
uv run --locked python -m parkour.grounded train --set grid
uv run --locked python -m parkour.grounded evaluate checkpoints/grounded-grid.json --set encyclopedia --starts 30
```

Training takes about 7 minutes and evaluation about 20. Packaged result: 278 landed out of 1,052 reachable starts (26%). See `results/README.md` for the comparison with earlier runs.

## Per-step baseline

```sh
uv run --locked python -m parkour.train
uv run --locked python -m parkour.evaluate
```

This table decides every two ticks, including in the air, from the nominal start of each map. It lands 40/40 per map from those starts in the simulator and live, but it memorizes one trajectory, so it misses most shifted starts.

## Run a full course headless

Use the original course folders from `maps.zip`. This command starts and stops its own server on a temporary copy of the map. It disables fall damage on that copy to match the demonstration.

```sh
MINECRAFT_EULA=true uv run --locked python -m parkour.full_course /path/to/server.jar "$HOME/parkourse-maps/Map 1"
MINECRAFT_EULA=true uv run --locked python -m parkour.full_course --map 2 /path/to/server.jar "$HOME/parkourse-maps/map 2"
MINECRAFT_EULA=true uv run --locked python -m parkour.full_course --map 3 /path/to/server.jar "$HOME/parkourse-maps/MAP 3"
```

Map 1 covers 28 jumps, Map 2 covers 24, and Map 3 covers 28. Jump 21 on Map 3 is a five-block gap, past the estimated reach of a normal jump. The Map 3 command lowers that landing and its sign by one block on the temporary copy, then runs the full recording. The folder from `maps.zip` is left as it is.

The runner fits a course-specific policy from a recorded demonstration. Each course or variant has two CSVs in `parkour/maps/`. One lists the landings in order. The other records the demonstrated states, actions, and headings. The bot turns automatically, resets once, and reports each landing as it runs. This run measures completion on the demonstrated course. Use the training command above to learn a first jump without a recording.

## Watch in Minecraft

Join `127.0.0.1:25566` in Minecraft Java 26.1.2, or launch a configured [Prism instance](https://prismlauncher.org/wiki/getting-started/command-line-interface/) with `./scripts/headful YOUR_INSTANCE_ID`.

Keep the bot terminal open. In the server console, run `gamemode spectator YourName` to fly around, then `spectate ParkourseBot YourName` to follow the bot.

## Test it

```sh
npm run check
MINECRAFT_EULA=true uv run --locked python scripts/smoke.py /path/to/server.jar
```

The first command runs lint, type checks, and the bot protocol test. The second starts a disposable Minecraft server, tests a jump, and checks that reset restores the starting position. CI runs the smoke test on Linux, macOS, and Windows.

## Code map

- `parkour/grounded.py` is the grounded learner: state encoding, routines, training, and evaluation.
- `parkour/layouts.py` builds two-platform layouts for the maps, the encyclopedia, and the generated grid.
- `src/routines.ts` plays one routine in the offline simulator per request.
- `src/offline-player.ts` runs Mineflayer's physics on a set of solid blocks, with no server.
- `parkour/q_learning.py`, `parkour/train.py`, and `parkour/evaluate.py` are the per-step baseline.
- `parkour/rewards.py` holds the shared landing and fall rewards.
- `parkour/full_course.py` replays a recorded demonstration of a whole course. It is not a learned result.
- `parkour/routing.py` is the TODO for choosing the next platform.

## Limits

- Learning covers single jumps. Whole courses are only run by demonstration replay.
- Jumps that need a bunny-hop, a midair turn, or ladders are outside the routine set.
- The table only answers for states it visited, so it can't extrapolate to gaps or drops beyond its training range.

## Scripts

| Entry point | What it does |
| --- | --- |
| `scripts/headless` | Starts the local server and optionally copies in a map |
| `scripts/headful` | Opens a Prism client on that server |
| `node src/minecraft.ts` | Reads reset and movement requests and returns raw player state |
| `python -m parkour.grounded` | Trains and evaluates the grounded learner |
| `python -m parkour.full_course` | Replays a demonstration of a whole course headless |
| `scripts/smoke.py` | Checks the world copy, jump, and reset in a disposable server |
| `npm run check` | Runs lint, strict type checks, and the protocol test |
