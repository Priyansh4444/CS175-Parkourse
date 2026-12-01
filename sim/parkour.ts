// Unguided parkour jump learning on the offline physics sim.
// A "layout" is one jump: takeoff block at the origin, landing block at
// (dx, rise, dz). The learner picks whole-jump routines — heading offset,
// back-steps, approach ticks, airborne run ticks — per takeoff-position bin,
// using landing outcomes only. No demonstrations.
import { request, type BlockPos, type Frame } from './physics.ts'

export type V3 = [number, number, number]
export type Layout = { id: string; dx: number; rise: number; dz: number; heading: number }
export type Plan = [yawOffset: number, back: number, approach: number, air: number]
export type JumpTable = { layout: string; bins: number; tables: Plan[] }
export type Platform = { x: number; z: number; top: number; id: string }

export const MOVES = [
  [0, 0, 0, 0, 0],
  [1, 0, 0, 1, 0],
  [1, 0, 1, 1, 0],
  [2, 0, 0, 0, 0],
] as const

export function rng(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

export function layout(dx: number, rise: number, dz: number): Layout {
  return {
    id: `${dx},${rise},${dz}`,
    dx,
    rise,
    dz,
    heading: (((Math.atan2(-dx, dz) * 180) / Math.PI) + 360) % 360,
  }
}

export function layoutFromId(id: string): Layout {
  const [dx, rise, dz] = id.split(',').map(Number) as [number, number, number]
  return layout(dx, rise, dz)
}

function blocksFor(lay: Layout): BlockPos[] {
  return [
    { x: 0, y: 63, z: 0 },
    { x: lay.dx, y: 63 + lay.rise, z: lay.dz },
  ]
}

// One routine attempt. Returns 1 on landing, 0 on fall or timeout.
function trial(
  blocks: BlockPos[],
  target: V3,
  takeoffTop: number,
  plan: Plan,
  start: [number, number],
): number {
  const [yaw, back, approach, air] = plan
  request({ op: 'world', blocks })
  request({ op: 'parkour_reset', start: [start[0], takeoffTop, start[1]], yaw: 0 })
  for (const [move, ticks] of [
    [3, back],
    [1, approach],
    [2, 1],
    [1, air],
    [0, 10],
  ] as const) {
    if (!ticks) continue
    const advance = request({
      op: 'parkour_step',
      action: MOVES[move],
      ticks,
      yaw,
    }) as Frame
    for (const frame of advance.tick_frames) {
      const [x, y, z] = frame.position
      if (
        frame.on_ground &&
        Math.abs(y - target[1]) < 0.1 &&
        Math.abs(x - target[0]) <= 0.5 &&
        Math.abs(z - target[2]) <= 0.5
      )
        return 1
      if (y < takeoffTop - 0.85) return 0
    }
  }
  return 0
}

const OFFSETS: number[] = []
for (let o = -25; o <= 25; o += 5) OFFSETS.push(o)

// Learn a per-position-bin plan table for one jump geometry.
// Plans store yaw as an offset from the layout heading.
export function learnLayout(
  lay: Layout,
  seed: number,
  bins = 12,
): { table: JumpTable; landings: number; attempts: number } {
  const blocks = blocksFor(lay)
  const target: V3 = [lay.dx + 0.5, 64 + lay.rise, lay.dz + 0.5]
  const rand = rng(seed)
  const starts = (count: number, bx: number, bz: number, size: number) =>
    Array.from(
      { length: count },
      () => [bx + rand() * size, bz + rand() * size] as [number, number],
    )
  let attempts = 0
  const score = (offset: number, back: number, approach: number, air: number, samples: [number, number][]) => {
    attempts += samples.length
    return samples.reduce(
      (v, s) =>
        v +
        trial(
          blocks,
          target,
          64,
          [lay.heading + offset, back, approach, air],
          s,
        ),
      0,
    )
  }
  const shared = starts(12, 0.25, 0.25, 0.5)
  const candidates: [number, number, number, number][] = []
  for (const offset of OFFSETS)
    for (const back of [0, 1, 2])
      for (let approach = 0; approach <= 8; approach++)
        for (const air of [4, 6, 8, 10, 12])
          candidates.push([offset, back, approach, air])
  const ranked = candidates
    .map((c) => ({ c, score: score(...c, shared), tie: rand() }))
    .sort((a, b) => b.score - a.score || a.tie - b.tie)
    .map((row) => row.c)
  const tables: Plan[] = []
  for (let i = 0; i < bins * bins; i++) {
    const side = 0.5 / bins
    const samples = starts(
      9,
      0.25 + (i % bins) * side,
      0.25 + Math.floor(i / bins) * side,
      side,
    )
    let best = ranked[0] as [number, number, number, number]
    let high = -1
    for (const c of ranked) {
      const hits = score(...c, samples)
      if (hits > high) {
        high = hits
        best = c
      }
      if (hits === samples.length) break
    }
    tables.push(best as Plan)
  }
  const evalRand = rng(seed + 8100)
  const evalStarts = starts(100, 0.25, 0.25, 0.5)
  const landings = evalStarts.reduce((count, [x, z]) => {
    const bx = Math.floor((x - 0.25) * 2 * bins)
    const bz = Math.floor((z - 0.25) * 2 * bins)
    const plan = tables[Math.min(bins * bins - 1, bx + bz * bins)] as Plan
    return (
      count +
      trial(blocks, target, 64, [lay.heading + plan[0], ...plan.slice(1)] as Plan, [x, z])
    )
  }, 0)
  return { table: { layout: lay.id, bins, tables }, landings, attempts }
}

// ---- courses ----

function segDist(px: number, pz: number, x1: number, z1: number, x2: number, z2: number) {
  const dx = x2 - x1
  const dz = z2 - z1
  const len2 = dx * dx + dz * dz
  const t = len2 ? Math.max(0, Math.min(1, ((px - x1) * dx + (pz - z1) * dz) / len2)) : 0
  return Math.hypot(px - (x1 + t * dx), pz - (z1 + t * dz))
}

// A foreign platform blocks jump j if its footprint intersects the corridor
// (run-up extension + arc segment) at a height the arc can reach.
function corridorClear(platforms: Platform[], j: number, p: Platform) {
  const a = platforms[j] as Platform
  const b = platforms[j + 1] as Platform
  const ax = a.x + 0.5
  const az = a.z + 0.5
  const ex = b.x + 0.5
  const ez = b.z + 0.5
  const dx = ex - ax
  const dz = ez - az
  const len = Math.hypot(dx, dz) || 1
  const sx = ax - (dx / len) * 1.2
  const sz = az - (dz / len) * 1.2
  let best = Infinity
  for (const [px, pz] of [
    [p.x + 0.5, p.z + 0.5],
    [p.x + 0.5, p.z + 1.5],
    [p.x + 1.5, p.z + 0.5],
    [p.x + 1.5, p.z + 1.5],
    [p.x, p.z + 0.5],
    [p.x + 1, p.z + 0.5],
    [p.x + 0.5, p.z],
    [p.x + 0.5, p.z + 1],
  ] as const)
    best = Math.min(best, segDist(px, pz, sx, sz, ex, ez))
  return !(best < 0.9 && p.top >= Math.min(a.top, b.top) - 1)
}

function jumpBlocked(platforms: Platform[], j: number) {
  return platforms.some((p, k) => k !== j && k !== j + 1 && !corridorClear(platforms, j, p))
}

// Generate an n-jump course where no platform blocks another jump's corridor.
export function genCourse(jumps: number, seed: number): Platform[] {
  const rand = rng(seed)
  for (let attempt = 0; attempt < 200; attempt++) {
    const platforms: Platform[] = [{ x: 0, z: 0, top: 64, id: '' }]
    let ok = true
    for (let i = 0; i < jumps && ok; i++) {
      let placed = false
      for (let t = 0; t < 60 && !placed; t++) {
        let dx = 0
        let dz = 0
        let rise = 0
        for (;;) {
          dx = Math.floor(rand() * 9) - 4
          dz = Math.floor(rand() * 9) - 4
          rise = rand() < 0.2 ? 1 : 0
          if (Math.hypot(dx, dz) >= 2 && Math.hypot(dx, dz) <= 4.25) break
        }
        const prev = platforms[i] as Platform
        const cand = {
          x: prev.x + dx,
          z: prev.z + dz,
          top: prev.top + rise,
          id: `${dx},${rise},${dz}`,
        }
        platforms.push(cand)
        const blocked =
          platforms.slice(0, i).some((_, j) => jumpBlocked(platforms, j)) ||
          jumpBlocked(platforms, i)
        if (blocked) platforms.pop()
        else placed = true
      }
      if (!placed) ok = false
    }
    if (ok) return platforms
  }
  throw new Error('could not generate a clear course')
}

// Attempt one course jump up to `tries` times from random start positions.
function attemptJump(
  blocks: BlockPos[],
  from: Platform,
  to: Platform,
  table: JumpTable,
  tries: number,
  seed: number,
): boolean {
  const lay = layoutFromId(to.id)
  const target: V3 = [to.x + 0.5, to.top, to.z + 0.5]
  const rand = rng(seed)
  for (let a = 0; a < tries; a++) {
    const sx = from.x + 0.25 + rand() * 0.5
    const sz = from.z + 0.25 + rand() * 0.5
    const lx = sx - from.x
    const lz = sz - from.z
    const bins = table.bins
    const bx = Math.max(0, Math.min(bins - 1, Math.floor((lx - 0.25) * 2 * bins)))
    const bz = Math.max(0, Math.min(bins - 1, Math.floor((lz - 0.25) * 2 * bins)))
    const plan = table.tables[bx + bz * bins] as Plan
    const yaw = (lay.heading + plan[0] + 360) % 360
    request({ op: 'world', blocks })
    request({ op: 'parkour_reset', start: [sx, from.top, sz], yaw: 0 })
    const seq: [number, number][] = [
      [3, plan[1]],
      [1, plan[2]],
      [2, 1],
      [1, plan[3]],
      [0, 10],
    ]
    let landed = false
    let fell = false
    for (const [move, ticks] of seq) {
      if (!ticks || landed || fell) continue
      const advance = request({
        op: 'parkour_step',
        action: MOVES[move],
        ticks,
        yaw,
      }) as Frame
      for (const frame of advance.tick_frames) {
        const [x, y, z] = frame.position
        if (
          frame.on_ground &&
          Math.abs(y - target[1]) < 0.1 &&
          Math.abs(x - target[0]) <= 0.5 &&
          Math.abs(z - target[2]) <= 0.5
        ) {
          landed = true
          break
        }
        if (y < from.top - 0.85) {
          fell = true
          break
        }
      }
    }
    if (landed) return true
  }
  return false
}

// Learn isolated tables for each jump id in the course, then run it with
// reset-on-fall. Returns jumps cleared.
export function runCourse(
  platforms: Platform[],
  seed: number,
  triesPerJump = 30,
): { cleared: number; jumps: number } {
  const tables = new Map<string, JumpTable>()
  for (const p of platforms) {
    if (p.id && !tables.has(p.id)) {
      tables.set(p.id, learnLayout(layoutFromId(p.id), seed).table)
    }
  }
  const blocks = platforms.map((p) => ({ x: p.x, y: p.top - 1, z: p.z }))
  let cleared = 0
  for (let j = 0; j < platforms.length - 1; j++) {
    const from = platforms[j] as Platform
    const to = platforms[j + 1] as Platform
    if (!attemptJump(blocks, from, to, tables.get(to.id) as JumpTable, triesPerJump, seed + j))
      break
    cleared++
  }
  return { cleared, jumps: platforms.length - 1 }
}
