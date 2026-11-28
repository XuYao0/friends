import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Registry } from '../src/core/registry.js';
import type { GenerateArgs, Observation, Runtime } from '../src/core/types.js';
import { BlockMemory, registerMemory } from '../src/plugins/memory.js';

function runtime(overrides: Record<string, string> = {}): Runtime & { calls: GenerateArgs[] } {
  const calls: GenerateArgs[] = [];
  return {
    calls,
    async generate(args) {
      calls.push(structuredClone(args));
      const input = args.input as { sources?: Observation[]; children?: { text: string }[] };
      const text = overrides[args.key] ?? (input.sources
        ? input.sources.map(s => s.text).join(',')
        : `(${input.children!.map(c => c.text).join('+')})`);
      return { value: { text }, callIds: [`call:${args.key}`] };
    },
    async emit() {},
  };
}
function observation(i: number): Observation { return { id: `s${i}`, order: i, speaker: 'A', text: String(i) }; }
async function fill(memory: BlockMemory, count: number, rt: Runtime): Promise<void> {
  for (let i = 1; i <= count; i++) await memory.observe(observation(i), rt);
}

test('plugins are registered and options fail before processing data', () => {
  const registry = new Registry(); registerMemory(registry);
  for (const id of ['none', 'raw', 'independent', 'tree']) assert.equal(registry.create('memory', id).id, id);
  for (const options of [{ blockSize: 0 }, { blockSize: 1.5 }, { maxRecordChars: '10' }, { nonsense: true }]) {
    assert.throws(() => registry.create('memory', 'tree', options));
  }
});

test('none/raw never call a model; unfinished blocks stay as exact local source', async () => {
  const rt = runtime(); const none = new BlockMemory('none'); const raw = new BlockMemory('raw', { blockSize: 2 });
  await fill(none, 3, rt); await fill(raw, 3, rt);
  assert.deepEqual(none.view(), []); assert.equal(rt.calls.length, 0);
  assert.deepEqual(raw.view().map(r => [r.kind, r.text]), [['raw', 'A: 1\nA: 2'], ['pending', 'A: 3']]);
  assert.deepEqual(raw.viewAt(2).map(r => r.text), ['A: 1']);
});

test('independent writes only the current block and never reads previous records', async () => {
  const rt = runtime(); const memory = new BlockMemory('independent', { blockSize: 2 });
  await fill(memory, 5, rt);
  assert.equal(rt.calls.length, 2);
  assert.deepEqual(rt.calls.map(c => (c.input as { sources: Observation[] }).sources.map(s => s.id)), [['s1', 's2'], ['s3', 's4']]);
  assert.ok(rt.calls.every(c => c.role === 'writer' && c.records!.length === 0));
  assert.deepEqual(memory.view().map(r => r.text), ['1,2', '3,4', 'A: 5']);
});

test('source writers drop accidental evaluation fields before model input or archive', async () => {
  const rt = runtime(); const memory = new BlockMemory('tree', { blockSize: 1 });
  await memory.observe({ ...observation(1), gold: 'anger', futureTarget: 'not visible' } as Observation, rt);
  const sources = (rt.calls[0]!.input as { sources: unknown[] }).sources;
  assert.deepEqual(sources, [observation(1)]);
  assert.deepEqual(memory.snapshot().observations, [observation(1)]);
});

test('tree follows fixed binary intervals and historical views exclude future merges', async () => {
  const rt = runtime(); const memory = new BlockMemory('tree', { blockSize: 1 });
  await fill(memory, 13, rt);
  assert.deepEqual(memory.view().map(r => [r.from, r.to]), [[1, 8], [9, 12], [13, 13]]);
  assert.deepEqual(memory.viewAt(8).map(r => [r.from, r.to]), [[1, 4], [5, 6], [7, 7]]);
  assert.equal(rt.calls.length, 13 + 10);
  for (const call of rt.calls.filter(c => c.role === 'merger')) {
    const children = (call.input as { children: { from: number; to: number }[] }).children;
    assert.equal(children.length, 2);
    assert.equal(children[0]!.to + 1, children[1]!.from);
    assert.equal(call.at, children[1]!.to);
    assert.deepEqual(call.records?.map(({ id, text, from, to, kind }) => ({ id, text, from, to, kind })), children);
    assert.ok(children.every(child => !('sourceIds' in child)));
    assert.ok(call.records!.every(record => record.sourceIds.length > 0));
    assert.equal('sources' in (call.input as object), false);
  }
});

test('source replacement recomputes only ancestors and equals complete replay at every target', async () => {
  const memory = new BlockMemory('tree', { blockSize: 1 }); await fill(memory, 13, runtime());
  const before = memory.snapshot(); const partialRuntime = runtime();
  const branch = await memory.replaceNode('tree:1-1', 'candidate', partialRuntime);
  assert.deepEqual(partialRuntime.calls.map(c => c.key), ['memory:tree:merge:1-2', 'memory:tree:merge:1-4', 'memory:tree:merge:1-8']);
  const complete = new BlockMemory('tree', { blockSize: 1 });
  await fill(complete, 13, runtime({ 'memory:tree:leaf:1-1': 'candidate' }));
  for (let target = 1; target <= 14; target++) assert.deepEqual(branch.viewAt(target), complete.viewAt(target));
  assert.deepEqual(memory.snapshot(), before);
  const second = await memory.replaceNode('tree:1-1', 'other', runtime());
  assert.notDeepEqual(branch.view(), second.view());
});

test('merged source replacement preserves earlier targets and matches whole replay', async () => {
  const memory = new BlockMemory('tree', { blockSize: 1 }); await fill(memory, 8, runtime());
  const rt = runtime(); const branch = await memory.replaceNode('tree:1-4', 'merged candidate', rt);
  const complete = new BlockMemory('tree', { blockSize: 1 });
  await fill(complete, 8, runtime({ 'memory:tree:merge:1-4': 'merged candidate' }));
  assert.deepEqual(rt.calls.map(c => c.key), ['memory:tree:merge:1-8']);
  assert.deepEqual(branch.viewAt(4), memory.viewAt(4));
  for (let target = 1; target <= 9; target++) assert.deepEqual(branch.viewAt(target), complete.viewAt(target));
});

test('snapshots and views are detached, version-checked, and permit exact continuation', async () => {
  const memory = new BlockMemory('tree', { blockSize: 2 }); await fill(memory, 3, runtime());
  const saved = memory.snapshot(); const restored = new BlockMemory('tree', { blockSize: 2 }); restored.restore(saved);
  saved.observations[0]!.text = 'mutated'; saved.nodes[0]!.text = 'mutated';
  assert.deepEqual(restored.view(), memory.view());
  const view = restored.view(); view[0]!.sourceIds.push('future');
  assert.deepEqual(restored.view(), memory.view());
  await memory.observe(observation(4), runtime()); await restored.observe(observation(4), runtime());
  assert.deepEqual(restored.snapshot(), memory.snapshot());
  assert.throws(() => restored.restore({ ...memory.snapshot(), version: '999' }));
  assert.throws(() => new BlockMemory('tree', { blockSize: 1 }).restore(memory.snapshot()));
});

test('invalid model output or failed merge does not partially commit an observation', async () => {
  const memory = new BlockMemory('tree', { blockSize: 1, maxRecordChars: 10 });
  await memory.observe(observation(1), runtime()); const before = memory.snapshot();
  await assert.rejects(memory.observe(observation(2), runtime({ 'memory:tree:merge:1-2': 'x'.repeat(11) })), /at most/);
  assert.deepEqual(memory.snapshot(), before);
  await memory.observe(observation(2), runtime());
  await assert.rejects(memory.observe(observation(2), runtime()), /strictly increasing/);
});
