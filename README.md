# Parkourse

A CS 175 project on learning to time Minecraft parkour jumps.

[Final report (PDF)](docs/report/FinalReport.pdf) · [Experiments and results](experiments/README.md)

## Submission

| Item | Where |
| ---- | ----- |
| Final report | [`docs/report/FinalReport.pdf`](docs/report/FinalReport.pdf) |
| Demo notebook (runs in about 15 seconds, no Minecraft needed) | [`project.ipynb`](project.ipynb), with its outputs saved in [`project.html`](project.html) |
| Data used by the notebook | [`data/qtable-seed17.json.gz`](data) (1.4 MB): the final jump-plan Q-table |
| Individual contributions | [`IndividualContribution_41265012.pdf`](IndividualContribution_41265012.pdf) (Xavier Chung), [`IndividualContribution_44564800.pdf`](IndividualContribution_44564800.pdf) (Priyansh Shah) |
| Source code | `src/` (TypeScript bot and simulator), `parkour/` (Python learners), `experiments/` (one folder per experiment) |
| Every file, one line each | [Files](#files) below |

To run the notebook, install the tools in [Setup](#setup), then run `uv run --locked --with jupyter jupyter lab project.ipynb` from the repo root.

The three Minecraft worlds (`maps.zip`) are not stored here because of their size. The notebook and all simulator experiments use the platform lists in `parkour/maps/` instead, so they run without them.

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
- `parkour/jumpgym/` practises on generated jumps and uses Maps 1–3 only for validation and testing. See its [README](parkour/jumpgym/README.md).

## Scripts

| Entry point                     | What it does                                                   |
| ------------------------------- | -------------------------------------------------------------- |
| `scripts/headless`              | Starts the local server and optionally copies in a map         |
| `scripts/headful`               | Opens a Prism client on that server                            |
| `node src/minecraft.ts`         | Reads reset and movement requests and returns raw player state |
| `python -m parkour.full_course` | Fits a demonstration policy and runs the course headless       |
| `scripts/smoke.py`              | Checks the world copy, jump, and reset in a disposable server  |
| `npm run check`                 | Runs lint, strict type checks, and the protocol test           |

## Files

Code written by others is listed in Section 5(b) of the report. Everything else below was written by the team.

### Top level

| File | What it is |
| ---- | ---------- |
| `project.ipynb`, `project.html` | Demo notebook: replays the final Q-table on Maps 1–3 and on fresh courses, and checks the report's numbers |
| `IndividualContribution_<ID>.pdf` | Each member's own half-page on what they did and what was joint work |
| `data/qtable-seed17.json.gz` | Final jump-plan Q-table (seed 17, balanced practice mix) loaded by the notebook |
| `package.json`, `package-lock.json` | Node dependencies (Mineflayer, prismarine-physics) and the `npm run check` script |
| `pyproject.toml`, `uv.lock` | Python dependencies, locked; the `deep` group adds PyTorch and scikit-learn |
| `tsconfig.json`, `biome.json`, `pyrightconfig.json` | TypeScript, lint and Python type-check settings |
| `.github/workflows/` | CI: lint, type checks, unit tests and the Minecraft smoke test on Linux, macOS and Windows |

### `src/`: the bot (TypeScript)

| File | What it is |
| ---- | ---------- |
| `src/controls.ts` | JSON-lines protocol shared by the live bot and the simulator: reset, step, and the ten actions |
| `src/minecraft.ts` | Live bot: joins a Minecraft server with Mineflayer and answers reset and step requests |
| `src/offline.ts` | Offline simulator: the same protocol, stepping Mineflayer's own physics without a server |
| `src/controls.test.ts` | Protocol tests |

### `parkour/`: first learners (Python)

| File | What it is |
| ---- | ---------- |
| `parkour/courses.py` | Starting poses and landing platforms in the three course worlds |
| `parkour/rewards.py` | Reward and episode-ending rules |
| `parkour/q_learning.py` | Tabular Q-learning over button presses for one jump |
| `parkour/train.py` | Trains the button-level Q-tables (first jumps, or every jump of a map) |
| `parkour/evaluate.py` | Runs a saved first-jump Q-table with exploring and learning off |
| `parkour/momentum.py` | Trains per-jump Q-tables from standing and moving starts |
| `parkour/chain.py` | Chains the per-jump tables into a full-course run |
| `parkour/full_course.py` | Fits a course policy from a recorded demonstration and runs it headless |
| `parkour/routing.py` | Placeholder for choosing the next platform (not used in the final method) |
| `parkour/ppo_environment.py` | Gymnasium wrapper around the bot for button-level PPO |
| `parkour/ppo_specialist.py`, `parkour/ppo_modular.py` | Button-level PPO with a frozen base policy and per-jump specialists |
| `parkour/ppo_recovery.py` | Simulator-checked recovery search and data aggregation for PPO |
| `parkour/ppo_replay.py` | Checks recorded trajectories against the unmodified simulator physics |
| `parkour/maps/mapN-platforms.csv` | Landing platforms of Map N in order (used by every simulator run) |
| `parkour/maps/mapN-demonstration.csv` | Recorded demonstration states, actions and headings for Map N |
| `parkour/test_*.py` | Unit tests for the modules above |

### `parkour/jumpgym/`: the final method (Python)

| File | What it is |
| ---- | ---------- |
| `env.py` | A parkour course as a Gymnasium environment; an observation is the jump along the takeoff-to-landing line |
| `jumps.py` | Describes any jump with three numbers (gap, side, rise) and generates practice courses |
| `plans.py` | The 150 jump plans and `PlanEnv`, where one step is one whole jump |
| `plan_learn.py` | Q-learning over plans: one table row per rounded takeoff situation; save and load |
| `hill.py` | Training harness for plan-table variants, judged on validation seed 999 |
| `qtable.py`, `train.py`, `evaluate.py` | The button-level baseline table on the same courses |
| `deep.py`, `deep_train.py` | DQN and PPO (Stable-Baselines3) on the same courses and maps |
| `fqi.py` | Fitted Q-iteration with extra-trees over plans |
| `ceiling.py` | Search for the best any choice of plans can do (the ceiling) |
| `test_*.py` | Unit tests |
| `README.md`, `figures/` | Design notes and figures for the gym |

### Other folders

| Folder | What it is |
| ------ | ---------- |
| `experiments/eNN_*/` | One folder per experiment (e01–e12): scripts, run commands and JSON results; [index](experiments/README.md) |
| `scripts/headless`, `scripts/headful` | Start a local Minecraft server on a copy of a map; open a client on it |
| `scripts/smoke.py` | Starts a disposable server and checks a jump and a reset |
| `docs/report/` | Final report (`FinalReport.tex`, `FinalReport.pdf`), its figures and `figures.py` that draws them |
| `docs/slides/` | Presentation: chart and deck builders, data files, and the live-run recording scripts and videos |
| `docs/research/` | Project history and the search-ceiling comparison |
| `docs/explainer/` | A one-page visual explainer of the project |
| `logs/ppo/` | Button-level PPO training logs |

