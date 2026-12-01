// Smoke test: learn one hard jump, then generate and run an 8-jump course.
// Usage: node sim/demo.ts [seed]
import { genCourse, layout, learnLayout, runCourse } from './parkour.ts'

const seed = Number(process.argv[2] ?? 7)

// The raised diagonal that defeated every earlier controller.
const hard = learnLayout(layout(-1, 1, 4), seed)
console.log(
  `learn -1,1,4: ${hard.landings}/100 landings in ${hard.attempts} attempts`,
)

const platforms = genCourse(8, seed)
console.log(`course: ${platforms.map((p) => p.id || 'start').join(' -> ')}`)
const result = runCourse(platforms, seed)
console.log(`course result: ${result.cleared}/${result.jumps} jumps cleared`)
