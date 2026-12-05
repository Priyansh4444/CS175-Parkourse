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

Paste `{"op":"step","action":"run_jump"}` to test one action.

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

`--jump N` builds jump N from `parkour/maps/mapN-platforms.csv`. Each attempt starts standing in the middle of platform N−1, facing the center of platform N. `--jump all` trains a fresh table for each jump and saves the ones that pass to `checkpoints/map-M-jump-N.json`. Retraining replaces the selected standalone tables and clears that map's mixed tables, which were trained using the old standalones. A partial run exits with an error and leaves the newly saved tables ready to use.

With seed 17 in the offline simulator, it learned 28/28 jumps on Map 1, 23/24 on Map 2, and 25/28 on Map 3. Every failure is a gap of 6 to 6.5 blocks center to center with a drop, attempted from a standstill: Map 2 jump 15 and Map 3 jumps 12, 15, and 21.

### Chain the jump tables into a course

```sh
uv run --locked python -m parkour.chain --map 1
```

This loads the saved per-jump tables and runs the course from the beginning. The bot switches tables on the landing tick, keeping its position and speed. A failed or missing jump resets onto the next takeoff platform. The summary separates failed attempts from missing tables and reports the longest unbroken chain and the number of resets.

With the seed 17 tables in the offline simulator, it landed 15/28 on Map 1, 13/24 on Map 2, and 14/28 on Map 3, with a longest chain of 2, 3, and 1 jumps. The jump after a landing usually fails. The bot lands near the edge of the platform while still moving, and the next table only trained from a standing start in the middle, so it has no values for that state.

### Train jumps from mixed starts

```sh
uv run --locked python -m parkour.momentum --map 1
uv run --locked python -m parkour.chain --map 1 --tables mixed
```

Train the standalone tables for the map first. Jump 1 reuses its standalone table. For each later jump, training starts from the standalone table if one exists. The bot replays the previous policy from its standing and moving starts and records up to two distinct arrivals. It practices from rest and from each recorded position at the observed horizontal speed and at 90% and 110% of that speed.

For a jump with moving starts, training must land from each sampled start. Then the course runner tests each start with three seeds for breaking ties between equally valued actions. Each rerun replaces the map's mixed tables and exits with an error if some jumps fail, while keeping the newly saved tables available.

Add `--live` to the chain command to use the saved tables on a running Minecraft server. The simulator can reset to a specified velocity. On the server, the bot gets moving starts by actually landing the previous jump.

Each table is trained for one jump geometry. Long gaps and arrivals outside the sampled range can still break a chain.

## Learn every jump with one table

```sh
uv run --locked python -m parkour.general train --seed 17
uv run --locked python -m parkour.general evaluate checkpoints/general-seed17.json
uv run --locked python -m parkour.general run checkpoints/general-seed17.json --map 1
```

This trains one Q-table for all 80 jumps of Maps 1–3 instead of one table per jump. It uses the same seven buttons, the same reward (+100 land, −100 fall, −1 per decision) and the same 50-decision limit. Two things make one table work on every jump:

- **The jump's own frame** (`parkour/jumps.py`). The state is measured along the heading toward the target, not in world x and z. It holds the distance to the target's near edge and to the takeoff edge, the height, the forward, vertical and sideways speed, and the sideways margin. A rotated or mirrored copy of a jump gives the same state.
- **Tile coding** (`parkour/tiles.py`). Each decision reads three coarse, overlapping grids, and an action's value is the mean of its three rows. Nearby states share rows, so an unvisited state still gets its neighbors' values.

The jumps are split by geometry. Training uses 55 jumps, and 16 validation and 9 held-out jumps have shapes the table never trains on. `evaluate` scores validation and held-out jumps from 12 starts each. It then runs each course from 12 starts without resets: start 0 is the spawn, odd starts are at rest and even starts are moving. A run ends at its first miss. `run` prints how many jumps each start lands in a row. Add `--live --map N` to use a running server with that map's world loaded. The table is never updated outside training.

`train` runs 24,000 episodes from isolated starts on random training jumps, which takes about 75 seconds. With seed 17 the offline simulator scores 61/192 on validation, 42/108 on held-out jumps, and 80 route landings over 36 runs. Training keeps the heading fixed at each jump's first frame, matching how the stored research tables were made. Evaluation re-aims every grounded decision and hands over on the landing tick.

### Practice on the states the course hands each jump

```sh
uv run --locked python -m parkour.general chain-train checkpoints/general-seed17.json
uv run --locked python -m parkour.general evaluate checkpoints/general-seed17-chained-r0.json
```

A jump inside a course starts wherever and however fast the previous landing left the bot, and isolated starts rarely look like that. `chain-train` continues the base table on chained practice runs. Each run starts on a random training jump and keeps playing with the current table, carrying each landing frame unchanged into the next jump, exactly as a course run does. A run stops at a miss, at a jump outside the training set, at the end of the course, or after 8 jumps, so validation and held-out jumps are never played or updated. It runs 18,000 updated jumps with exploration falling from 0.30 to 0.08, re-aims every grounded decision, and hands over on the landing tick.

It also adds a fourth, very coarse "backbone" tile. That tile reads the distance to the edge, the speed and height, clipped to the range the base table visited, so a state far outside training still reads a populated row. The clip ranges are saved with the table.

Training takes about 55 seconds. For seed 17, replicate 0, the offline simulator scores 92/192 on validation, 78/108 on held-out jumps, and 239 route landings, up from 80. Map 1 reaches 21 jumps in a row. Under Python 3.13 the table reproduces the research table `bbD2long` r0 bit for bit.

### Fill unseen states from their neighbors

`evaluate` and `run` fill rows the table has never seen. An unseen key takes the mean row of the populated keys in the same tile that differ only in the height bin, at the smallest height difference. If none exists, it takes the nearest populated key by distance over all bins. Without this, a decision whose keys are all unseen scores every action 0 and presses a random button. That random choice caused every miss on validation jump 1:8. Training never fills rows, and `--no-fallback` turns the fill off.

The same seed 17 replicate 0 table then scores 158/192 on validation, 101/108 on held-out jumps, and 419 route landings, up from 239. It lands all 28 jumps of Map 1 in a row from one start, 14 on Map 2, and 11 on Map 3. Over ten research tables (seeds 17 and 43, five replicates each), the fill raised route landings from 268 to 316 on average, with 9 of 10 tables improving. It changed held-out scores by under one landing.

### Average several tables

```sh
for r in 0 1 2 3 4; do
  uv run --locked python -m parkour.general chain-train checkpoints/general-seed17.json --replicate $r
done
uv run --locked python -m parkour.general merge checkpoints/general-seed17-averaged.json checkpoints/general-seed17-chained-r*.json
uv run --locked python -m parkour.general run checkpoints/general-seed17-averaged.json
```

Each replicate practices with its own random stream, and single tables vary a lot. Over 36 routes, the five seed 17 tables score 292 to 419 route landings, and the five seed 43 tables 221 to 328. `merge` takes the key-wise mean of tables trained from the same base, counting a missing key as zeros. The averaged table's values are then the mean of the five tables' values. The five trainings take about 70 seconds in parallel.

The seed 17 average scores 166/192 on validation, 93/108 on held-out jumps, and 357 route landings: Map 1 207, Map 2 90, Map 3 60. In research runs, averaging improved validation over the left-out single table in 10 of 10 comparisons (+12 landings on average). The route gain (+22) was not significant. A single table such as replicate 0 can score more route landings, but picking it by its route score uses the evaluation to choose the table. In headless Minecraft, the averaged table landed 347 of its 357 simulator landings, and 32 of 36 routes ended on the same jump.

Some jumps stay out of reach. Map 3 jumps 12, 15 and 21 are long drops that need backing up while facing away from the target, which the seven forward buttons cannot do. Map 2 jump 15 can be landed with the seven buttons (a hop, then a sprint-jump), but no training run has found it.

Python 3.12 and later sum floats with compensated rounding. Under Python 3.13, `train --seed 17` reproduces the research table bit for bit. Under Python 3.11 the visited states are the same, and the values differ by at most 2e-13.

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
- `parkour/jumps.py` lists every jump, splits them by shape, and measures the state in the jump's frame.
- `parkour/tiles.py` is the tile-coded table shared by every jump.
- `parkour/general.py` trains, evaluates, and runs that table along whole courses.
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
