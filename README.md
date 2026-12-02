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

| World folder | Reset request                                   |
| ------------ | ----------------------------------------------- |
| `Map 1`      | `{"op":"reset","start":[19.5,-7,10.5],"yaw":0}` |
| `map 2`      | `{"op":"reset","start":[4.5,-5,-8.5],"yaw":0}`  |
| `MAP 3`      | `{"op":"reset","start":[-1.5,50,5.5],"yaw":0}`  |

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

### Train every jump

```sh
uv run --locked python -m parkour.train --map 1 --jump all
uv run --locked python -m parkour.train --map 3 --jump 12
```

`--jump N` builds jump N from `parkour/maps/mapN-platforms.csv`. Each attempt starts standing in the middle of platform N−1, facing the center of platform N. `--jump all` trains a fresh table for each jump, saves the ones that pass to `checkpoints/map-M-jump-N.json`, and prints which jumps it learned. Jumps are learned one at a time, so no momentum carries over from the previous jump.

With seed 17 in the offline simulator, it learned 28/28 jumps on Map 1, 23/24 on Map 2, and 25/28 on Map 3. Every failure is a gap of 6 to 6.5 blocks center to center with a drop, attempted from a standstill: Map 2 jump 15 and Map 3 jumps 12, 15, and 21.

### Chain the jump tables into a course

```sh
uv run --locked python -m parkour.chain --map 1
```

This loads every `checkpoints/map-M-jump-N.json` and runs the course from the beginning. After it lands it switches to the next jump's table without resetting, retaining position and speed. A failed or missing jump resets onto the following take off platform, so one run reports every jump, the longest unbroken chain, and the number of resets.

With the seed 17 tables in the offline simulator, it landed 15/28 on Map 1, 13/24 on Map 2, and 14/28 on Map 3, with a longest chain of 2, 3, and 1 jumps. The jump after a landing usually fails. The bot lands near the edge of the platform while still moving, and the next table only trained from a standing start in the middle, so it has no values for that state.

### Train jumps from mixed starts

```sh
uv run --locked python -m parkour.momentum --map 1
uv run --locked python -m parkour.chain --map 1 --tables mixed
```

This trains jumps in order in the offline simulator. After jump N−1 is learned, the bot replays it and records where it lands and how fast it moves. Episodes for jump N alternate between that moving arrival and a standing start in the middle of the previous platform, and the greedy check must land from both. Only the offline simulator can reset to a speed; the live bot rejects it. Jump 1 reuses the standalone table.

Seed 17, offline, totals over all 80 jumps on Maps 1–3:

| Tables | Jumps learned | Chained run landings | Longest chain (Maps 1/2/3) |
| --- | --- | --- | --- |
| standalone | 76 | 42 | 2 / 3 / 1 |
| mixed | 64 | 52 | 5 / 4 / 3 |

Mixed tables chain better because they practice both states the runner produces: a moving landing and the standing reset after a failure. They learn fewer jumps in isolation, since each must pass from both starts. Some learned jumps still fail in the chained run when the previous jump started from a reset, because it then lands with a different speed than the one the next table trained on.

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
- `parkour/routing.py` is the TODO for choosing the next platform (try a DQN).

## Scripts

| Entry point                     | What it does                                                   |
| ------------------------------- | -------------------------------------------------------------- |
| `scripts/headless`              | Starts the local server and optionally copies in a map         |
| `scripts/headful`               | Opens a Prism client on that server                            |
| `node src/minecraft.ts`         | Reads reset and movement requests and returns raw player state |
| `python -m parkour.full_course` | Fits a demonstration policy and runs the course headless       |
| `scripts/smoke.py`              | Checks the world copy, jump, and reset in a disposable server  |
| `npm run check`                 | Runs lint, strict type checks, and the protocol test           |
