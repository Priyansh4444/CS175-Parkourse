import assert from "node:assert/strict";
import { Readable, Writable } from "node:stream";
import { test } from "node:test";
import { type Frame, serve } from "./controls.ts";

test("validates requests and keeps serving in order after errors", async () => {
  const reset: Frame = {
    position: [1, 2, 3],
    velocity: [0, 0, 0],
    on_ground: true,
  };
  const airborne: Frame = {
    position: [1, 3, 3],
    velocity: [0, 1, 0],
    on_ground: false,
  };
  const input = Readable.from([
    'null\n{"op":"reset","start":[1,2,"3"],"yaw":0}\n',
    '{"op":"step","action":"__proto__"}\n{"op":"reset","start":[1,2,3],"yaw":90}\n',
    '{"op":"step","action":"run_left","yaw":315,"ticks":1}\n{"op":"step","action":"run_left","ticks":0}\n',
    '{"op":"step","action":"idle"}\n{"op":"step","action":"run_jump","yaw":null}\n{"op":"step","action":"run_jump","yaw":90}',
  ]);
  const replies: unknown[] = [];
  const output = new Writable({
    write(chunk: Buffer, _encoding, done) {
      replies.push(JSON.parse(chunk.toString()));
      done();
    },
  });

  await serve(
    {
      async reset(start, yaw) {
        assert.deepEqual(start, [1, 2, 3]);
        assert.equal(yaw, 90);
        return reset;
      },
      async step(buttons, yaw, ticks) {
        if (ticks === 1) {
          assert.deepEqual(buttons, ["forward", "left", "sprint"]);
          assert.equal(yaw, 315);
          return [reset];
        }
        assert.equal(ticks, 2);
        if (buttons.length === 0) throw new Error("Physics timed out");
        assert.deepEqual(buttons, ["forward", "sprint", "jump"]);
        assert.equal(yaw, 90);
        return [reset, airborne];
      },
    },
    input,
    output,
  );

  assert.deepEqual(replies, [
    { error: "Expected a JSON object" },
    { error: "reset requires a finite [x, y, z] start and yaw" },
    { error: "Unknown action: __proto__" },
    { result: reset },
    { result: [reset] },
    { error: "step ticks must be 1 or 2" },
    { error: "Physics timed out" },
    { error: "step yaw must be a finite number" },
    { result: [reset, airborne] },
  ]);
});

test("passes an optional starting speed to reset", async () => {
  const moving: Frame = {
    position: [1, 2, 3],
    velocity: [0, -0.08, 0.2],
    on_ground: true,
  };
  const input = Readable.from([
    '{"op":"reset","start":[1,2,3],"yaw":0,"velocity":[0,-0.08,0.2]}\n',
    '{"op":"reset","start":[1,2,3],"yaw":0,"velocity":[0,"x",0]}\n',
  ]);
  const replies: unknown[] = [];
  const output = new Writable({
    write(chunk: Buffer, _encoding, done) {
      replies.push(JSON.parse(chunk.toString()));
      done();
    },
  });

  await serve(
    {
      async reset(start, _yaw, velocity) {
        assert.deepEqual(velocity, [0, -0.08, 0.2]);
        return { ...moving, position: start };
      },
      async step() {
        throw new Error("no steps in this test");
      },
    },
    input,
    output,
  );

  assert.deepEqual(replies, [
    { result: moving },
    { error: "reset velocity must be a finite [x, y, z]" },
  ]);
});
