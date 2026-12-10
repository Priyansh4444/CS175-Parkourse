// Same JSON-lines protocol as minecraft.ts, but simulates the bot offline.
// Mineflayer predicts its own movement with prismarine-physics. This file runs
// that physics engine against the course platforms, so no server is needed.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { type ActionFrames, type Frame, serve } from "./controls.ts";

type Vec = readonly [x: number, y: number, z: number];
interface Point {
  x: number;
  y: number;
  z: number;
  toArray(): number[];
}
interface Entity {
  position: Point;
  velocity: Point;
  onGround: boolean;
  yaw: number;
  [key: string]: unknown;
}
interface Bot {
  entity: Entity;
  jumpQueued: boolean;
  [key: string]: unknown;
}
type Controls = Record<
  "forward" | "back" | "left" | "right" | "jump" | "sprint" | "sneak",
  boolean
>;

// A map number loads that map. A CSV path loads that file instead, which is
// how parkour/jumpgym hands the simulator its generated practice courses.
const map = process.argv[2] ?? "";
const platformsFile = ["1", "2", "3"].includes(map)
  ? new URL(`../parkour/maps/map${map}-platforms.csv`, import.meta.url)
  : map.endsWith(".csv")
    ? map
    : undefined;
if (platformsFile === undefined) {
  throw new Error("Usage: node src/offline.ts 1|2|3|platforms.csv");
}

// Mineflayer installs these packages. Load the same versions it uses.
const require = createRequire(
  new URL("../node_modules/mineflayer/package.json", import.meta.url),
);
const registry = require("minecraft-data")("26.1.2");
const Block = require("prismarine-block")(registry);
const { Physics, PlayerState } = require("prismarine-physics");
const { Vec3 } = require("vec3");

// Each platform row is the top face of solid blocks one level below top_y.
const solid = new Set<string>();
const rows = readFileSync(platformsFile, "utf8").trim().split("\n").slice(1);
for (const row of rows) {
  const [, minX, maxX, minZ, maxZ, topY] = row.split(",").map(Number);
  if ([minX, maxX, minZ, maxZ, topY].some((n) => !Number.isFinite(n))) {
    throw new Error(`Bad platform row: ${row}`);
  }
  for (let x = Number(minX); x < Number(maxX); x++) {
    for (let z = Number(minZ); z < Number(maxZ); z++) {
      solid.add(`${x},${Number(topY) - 1},${z}`);
    }
  }
}

const blocks = new Map<string, unknown>();
const world = {
  getBlock(position: { floored(): Point }) {
    const { x, y, z } = position.floored();
    const key = `${x},${y},${z}`;
    let block = blocks.get(key);
    if (block === undefined) {
      const name = solid.has(key) ? "white_wool" : "air";
      block = Block.fromStateId(registry.blocksByName[name].defaultState, 0);
      (block as { position: Point }).position = new Vec3(x, y, z);
      blocks.set(key, block);
    }
    return block;
  },
};
const physics = Physics(registry, world);

const released = (): Controls => ({
  forward: false,
  back: false,
  left: false,
  right: false,
  jump: false,
  sprint: false,
  sneak: false,
});
let controls = released();
let bot: Bot | undefined;

function tick(player: Bot): Frame {
  physics
    .simulatePlayer(new PlayerState(player, controls), world)
    .apply(player);
  const { position, velocity, onGround } = player.entity;
  return {
    position: position.toArray() as unknown as Vec,
    velocity: velocity.toArray() as unknown as Vec,
    on_ground: onGround,
  };
}

// Matches the yaw convention minecraft.ts passes to bot.look.
const radians = (yaw: number) => Math.PI - ((yaw % 360) * Math.PI) / 180;

console.error("Offline ParkourseBot ready");
await serve({
  async reset(start, yaw, velocity) {
    controls = released();
    bot = {
      version: "26.1.2",
      entity: {
        position: new Vec3(...start),
        velocity: new Vec3(...(velocity ?? [0, 0, 0])),
        onGround: true,
        isInWater: false,
        isInLava: false,
        isInWeb: false,
        isCollidedHorizontally: false,
        isCollidedVertically: true,
        elytraFlying: false,
        yaw: radians(yaw),
        pitch: 0,
        attributes: {},
        effects: {},
      },
      jumpTicks: 0,
      jumpQueued: false,
      fireworkRocketDuration: 0,
      inventory: { slots: Array(46).fill(null) },
    };
    // A moving start resumes from the given state, as if a jump just landed.
    if (velocity !== undefined) {
      return { position: start, velocity, on_ground: true };
    }
    // Let the player settle on the platform, like the live reset does.
    tick(bot);
    return tick(bot);
  },

  async step(buttons, yaw, ticks): Promise<ActionFrames> {
    if (bot === undefined) throw new Error("Reset before the first step");
    if (yaw !== undefined) bot.entity.yaw = radians(yaw);
    for (const button of buttons) controls[button] = true;
    if (controls.jump) bot.jumpQueued = true;
    const first = tick(bot);
    const frames: ActionFrames = ticks === 1 ? [first] : [first, tick(bot)];
    controls = released();
    return frames;
  },
});
