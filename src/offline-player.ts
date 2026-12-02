import { createRequire } from "node:module";
import type { Frame } from "./controls.ts";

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

// Mineflayer installs these packages. Load the same versions it uses.
const require = createRequire(
  new URL("../node_modules/mineflayer/package.json", import.meta.url),
);
const registry = require("minecraft-data")("26.1.2");
const Block = require("prismarine-block")(registry);
const { Physics, PlayerState } = require("prismarine-physics");
const { Vec3 } = require("vec3");

export function createOfflinePlayer(solid: ReadonlySet<string>) {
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

  return {
    reset(start: Vec, yaw: number): Frame {
      controls = released();
      bot = {
        version: "26.1.2",
        entity: {
          position: new Vec3(...start),
          velocity: new Vec3(0, 0, 0),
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
      // Let the player settle on the platform, like the live reset does.
      tick(bot);
      return tick(bot);
    },

    step(
      buttons: readonly (keyof Controls)[],
      yaw: number | undefined,
      ticks: number,
    ): Frame[] {
      if (bot === undefined) throw new Error("Reset before the first step");
      if (yaw !== undefined) bot.entity.yaw = radians(yaw);
      for (const button of buttons) controls[button] = true;
      if (controls.jump) bot.jumpQueued = true;
      const player = bot;
      const frames = Array.from({ length: ticks }, () => tick(player));
      controls = released();
      return frames;
    },
  };
}
