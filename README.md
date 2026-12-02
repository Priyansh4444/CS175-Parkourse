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

## Train a shared jump policy

```sh
node src/jumps.ts train shared-q.json
node src/jumps.ts evaluate shared-q.json
```

One table scores backup, run-up, and airborne sprint durations from relative jump geometry. The evaluator loads it once, then tries six unseen jump shapes without updating it. This covers single-block jumps from rest, including flat and one-block rises.

## Train on a course map

Training uses tabular Q-learning from an empty table, with no demonstrations. It learns each map's first jump from the course start. By default it trains offline. `src/offline.ts` runs the same physics engine Mineflayer uses on the live bot, with blocks taken from `parkour/maps/mapN-platforms.csv`, so no server is needed.

```sh
uv run --locked python -m parkour.train --map 1
uv run --locked python -m parkour.evaluate checkpoints/map-1.json
```

Use `--map 2` or `--map 3` for the other courses. Training stops when three greedy attempts in a row land, then saves the table to `checkpoints/map-N.json`. With the default seed it stops after 15 episodes on Map 1, 574 on Map 2, and 3,358 on Map 3. The default cap is 10,000 episodes. Change the seed with `--seed`.

To check a saved table in Minecraft, start the server with that map's world as shown above, wait for `Done`, then add `--live`.

```sh
uv run --locked python -m parkour.evaluate checkpoints/map-1.json --live
```

`parkour.train --live` trains on the running server instead. With the default seed, live training took 32 seconds on Map 1 and 9 minutes on Map 2, and saved the same tables as offline training. Map 3 needs thousands of episodes, so train it offline.

What makes these jumps learnable:

- Exploratory actions repeat for 1 to 4 steps, so random runs build sprint speed.
- When an episode lands, its updates are replayed backward twice, so the landing reward reaches the run-up quickly.
- Positions are binned to a quarter block and velocities to 0.05 blocks per tick. Half-block bins put Map 3's back-up and run-up in the same state.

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

| Entry point | What it does |
| --- | --- |
| `scripts/headless` | Starts the local server and optionally copies in a map |
| `scripts/headful` | Opens a Prism client on that server |
| `node src/minecraft.ts` | Reads reset and movement requests and returns raw player state |
| `python -m parkour.full_course` | Fits a demonstration policy and runs the course headless |
| `scripts/smoke.py` | Checks the world copy, jump, and reset in a disposable server |
| `npm run check` | Runs lint, strict type checks, and the protocol test |
