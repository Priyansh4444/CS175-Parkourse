// mineflayer-pathfinder on a map's first jump: time the plan, then try to execute it.
import mineflayer from "mineflayer";
import pf from "mineflayer-pathfinder";
const { pathfinder, Movements, goals } = pf;
const [x, y, z, tx, ty, tz, attempts] = process.argv.slice(2).map(Number);
const bot = mineflayer.createBot({ host: "127.0.0.1", port: Number(process.env.PARKOURSE_PORT), username: "ParkourseBot", version: "26.1.2", auth: "offline" });
bot.loadPlugin(pathfinder);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
bot.once("spawn", async () => {
  await bot.waitForChunksToLoad();
  const mv = new Movements(bot);
  bot.pathfinder.setMovements(mv);
  const goal = new goals.GoalBlock(tx, ty, tz);
  for (let i = 0; i < attempts; i++) {
    bot.chat(`/tp @s ${x} ${y} ${z} 0 0`);
    await sleep(1500);
    const t0 = performance.now();
    const r = bot.pathfinder.getPathTo(mv, goal, 5000);
    const planMs = performance.now() - t0;
    let outcome = "no path";
    if (r.status === "success") {
      try {
        await Promise.race([bot.pathfinder.goto(goal), sleep(15000).then(() => { throw new Error("timeout"); })]);
        const p = bot.entity.position;
        outcome = Math.floor(p.x) === tx && Math.floor(p.z) === tz && Math.abs(p.y - ty) < 0.1 ? "landed" : `ended at ${p.x.toFixed(2)},${p.y.toFixed(2)},${p.z.toFixed(2)}`;
      } catch (e) { outcome = `failed: ${e.message}`; }
      bot.pathfinder.setGoal(null);
      await sleep(300);
    }
    console.log(JSON.stringify({ attempt: i + 1, status: r.status, planMs: +planMs.toFixed(3), nodes: r.visitedNodes, pathLength: r.path.length, outcome }));
  }
  bot.quit();
});
bot.on("kicked", (r) => { console.error("kicked", r); process.exit(1); });
