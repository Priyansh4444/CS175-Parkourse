# Parkourse

A CS 175 project on learning to time Minecraft parkour jumps.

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

## Train and evaluate Maps 1–3

```sh
uv run --locked python -m parkour.train
uv run --locked python -m parkour.evaluate
```

Training updates one Q-table across the first jumps of Maps 1, 2, and 3 in the offline Minecraft simulator. Once all three pass greedy checks with the final table, it saves `checkpoints/shared.json`. Evaluation loads it once and runs 40 attempts per map with exploration and learning disabled.

To check the same checkpoint on a running Minecraft server, load that map's world as shown above and specify its number.

```sh
uv run --locked python -m parkour.evaluate --map 1 --live
```

The default seed (17) took 3,947 training episodes. Exploration holds actions for several steps to build speed, and training replays successful jumps backward to propagate the landing reward.

Pass `--map N` to train a separate single-map checkpoint when debugging. Add `--live` to train that map on a running server. Existing single-map checkpoints still work when supplied as the evaluator's positional argument.

### Recover from a shifted launch

```sh
uv run --locked python -m parkour.evaluate --map 3 --offset-x 0.2 --offset-z -0.2 --assist
```

Add `--live` with that map's server running to execute the same evaluation in Minecraft. Offsets are limited to ±0.2 blocks on each horizontal axis. Assisted mode checks the frozen table in the simulator first. If it predicts a miss, it finds a verified movement sequence before the live attempt. Each live jump still has one initial reset. The logs label `learned` and `planned` attempts separately.

### Choose one routine at a grounded start

```sh
uv run --locked python -m parkour.train_routines
uv run --locked python -m parkour.evaluate_routines
```

This is a second learned policy, separate from the Q-table above and from assisted recovery. Each routine backs up, runs, jumps, runs in the air, and then idles. The policy picks one routine after reset and plays it open-loop, so it is never queried in midair. Each routine is treated as a single terminal action, which makes this a contextual bandit. The routine's measured return in the simulator is its Q value.

Training plays all 600 routines in the offline simulator. It starts from 100 grounded launches per map, shifted from the course start on a 0.05-block grid at ±0.025 to ±0.225 blocks. The grid never includes the original start or any point on the 0.1-block evaluation grid. Maps 1, 2, and 3 share one table in `checkpoints/routines.json`, keyed by yaw, target rise, and target size. A new start averages each routine's return over the 4 nearest training rows with the same key, then takes the best routine. No planner runs during evaluation.

Evaluation covers three sets of starts. `original` is the course start, `grid` is a fixed 5×5 grid of offsets at ±0.2, ±0.1, and 0 blocks, and `random` draws `--count` fresh offsets within ±0.2 blocks from `Random(90731 + map number)`. Pass `--map N --suite grid` to run one set, and add `--live` with that map's server running. Every attempt is logged with `"controller": "learned_routine"`. There is no fallback, so a miss is reported as a miss.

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

## Learning code

- `parkour/courses.py` holds the starting poses and first landing platforms.
- `parkour/rewards.py` scores each action and decides when an attempt ends.
- `parkour/q_learning.py` bins observations and updates the Q-table.
- `parkour/train.py` drives the Minecraft bot and runs the training loop.
- `parkour/routines.py` scores whole routines and picks one per grounded start.
- `parkour/routing.py` is the TODO for choosing the next platform (try a DQN).

## Scripts

| Entry point | What it does |
| --- | --- |
| `scripts/headless` | Starts the local server and optionally copies in a map |
| `scripts/headful` | Opens a Prism client on that server |
| `node src/minecraft.ts` | Reads reset and movement requests and returns raw player state |
| `python -m parkour.train_routines` | Fits the grounded routine table offline |
| `python -m parkour.evaluate_routines` | Runs that table with one routine per attempt |
| `python -m parkour.full_course` | Fits a demonstration policy and runs the course headless |
| `scripts/smoke.py` | Checks the world copy, jump, and reset in a disposable server |
| `npm run check` | Runs lint, strict type checks, and the protocol test |
