// Offline physics driver: replays actions through prismarine-physics without a server.
import { createRequire } from 'node:module'
import type { Vec3 } from 'vec3'

const require = createRequire(new URL('../package.json', import.meta.url))
const { Vec3: Vec3Ctor } = require('vec3')
const { Physics, PlayerState } = require('prismarine-physics')
const registry = require('minecraft-data')('26.1.2')
const conversions = require('mineflayer/lib/conversions')
const Block = require('prismarine-block')(registry)

export type BlockPos = { x: number; y: number; z: number }
export type Frame = {
  position: [number, number, number]
  velocity: [number, number, number]
  on_ground: boolean
  tick_frames: Frame[]
}

const solid = new Set<string>()
const cache = new Map<string, unknown>()
const world = {
  getBlock(position: { floored(): { x: number; y: number; z: number } }) {
    const point = position.floored()
    const key = `${point.x},${point.y},${point.z}`
    if (!cache.has(key)) {
      const name = solid.has(key) ? 'green_wool' : 'air'
      const block = Block.fromStateId(registry.blocksByName[name].defaultState, 0)
      block.position = point
      cache.set(key, block)
    }
    return cache.get(key)
  },
}
const physics = Physics(registry, world)

let tick = 0
let yaw = 0
let player: {
  version: string
  entity: Record<string, unknown>
  jumpTicks: number
  jumpQueued: boolean
  fireworkRocketDuration: number
  inventory: { slots: unknown[] }
}
let controls: Record<string, boolean> = {}

function advance() {
  physics.simulatePlayer(new PlayerState(player, controls), world).apply(player)
  tick++
}

function frame(startTick: number): Frame {
  const entity = player.entity as {
    position: Vec3
    velocity: Vec3
    onGround: boolean
  }
  return {
    position: entity.position.toArray() as [number, number, number],
    velocity: entity.velocity.toArray() as [number, number, number],
    on_ground: Boolean(entity.onGround),
    tick_frames: [],
  }
}

export function request(input: { op: string } & Record<string, unknown>): unknown {
  switch (input.op) {
    case 'world': {
      solid.clear()
      cache.clear()
      for (const block of input.blocks as BlockPos[]) {
        solid.add(`${block.x},${block.y},${block.z}`)
      }
      return true
    }
    case 'parkour_reset': {
      yaw = input.yaw as number
      controls = Object.fromEntries(
        ['forward', 'back', 'left', 'right', 'jump', 'sprint', 'sneak'].map((key) => [
          key,
          false,
        ]),
      )
      player = {
        version: '26.1.2',
        entity: {
          position: new Vec3Ctor(...(input.start as [number, number, number])),
          velocity: new Vec3Ctor(0, 0, 0),
          onGround: true,
          isInWater: false,
          isInLava: false,
          isInWeb: false,
          isCollidedHorizontally: false,
          isCollidedVertically: true,
          elytraFlying: false,
          yaw: conversions.fromNotchianYaw(yaw),
          pitch: 0,
          attributes: {},
          effects: {},
        },
        jumpTicks: 0,
        jumpQueued: false,
        fireworkRocketDuration: 0,
        inventory: { slots: Array(46).fill(null) },
      }
      const start = tick
      advance()
      advance()
      return frame(start)
    }
    case 'parkour_step': {
      const [longitudinal, strafe, jump, sprint] = input.action as number[]
      controls = {
        forward: longitudinal === 1,
        back: longitudinal === 2,
        left: strafe === 1,
        right: strafe === 2,
        jump: Boolean(jump),
        sprint: Boolean(sprint),
        sneak: false,
      }
      const entity = player.entity as { yaw: number }
      const currentYaw = ((180 - (entity.yaw * 180) / Math.PI + 540) % 360) - 180
      const desiredYaw = Math.PI - ((input.yaw as number) ?? currentYaw) * (Math.PI / 180)
      const sensitivity = conversions.fromNotchianPitch(0.15)
      entity.yaw += Math.round((desiredYaw - entity.yaw) / sensitivity) * sensitivity
      if (jump) player.jumpQueued = true
      const start = tick
      const tick_frames: Frame[] = []
      for (let i = 0; i < (input.ticks as number); i++) {
        advance()
        tick_frames.push(frame(start))
      }
      const result = { ...frame(start), tick_frames }
      controls = Object.fromEntries(Object.keys(controls).map((key) => [key, false]))
      return result
    }
    default:
      throw new Error(`Unsupported offline operation ${input.op}`)
  }
}
