import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CardMemory, registerCards } from '../src/plugins/cards.js';
import { Registry } from '../src/core/registry.js';
import type { GenerateArgs, Observation, Runtime } from '../src/core/types.js';

const source = (n: number): Observation => ({ id: `s${n}`, order: n * 10, speaker: 'Alice', text: `source ${n}` });
const upsert = (id: string, sourceIds: string[], text = 'observed fact', kind = 'event') => ({ op: 'upsert', id, kind, sourceIds, text });
const remove = (id: string) => ({ op: 'delete', id, kind: 'event', text: '', sourceIds: [] });
function rt(actions: unknown[]): Runtime & { calls: GenerateArgs[] } {
  const calls: GenerateArgs[] = [];
  return { calls, async generate(args) { calls.push(structuredClone(args)); return { value: { actions }, callIds: ['c1'] }; }, async emit() {} };
}

test('card factories and budgets are explicit', () => {
  const registry = new Registry(); registerCards(registry);
  assert.equal(registry.create('memory', 'cards').id, 'cards'); assert.equal(registry.create('memory', 'generic').id, 'generic');
  for (const options of [{ maxCards: 0 }, { maxRecordChars: 1.1 }, { maxCards: '2' }, { unknown: true }]) assert.throws(() => new CardMemory('cards', options));
});

test('writer sees current source plus recursive cards, without evaluation fields', async () => {
  const memory = new CardMemory('cards'); await memory.observe(source(1), rt([upsert('event:meeting', ['s1'])]));
  const runtime = rt([upsert('character:alice', ['s1', 's2'], 'Alice knows the news', 'character')]);
  await memory.observe({ ...source(2), gold: 'anger', target: 'future' } as Observation, runtime);
  const input = runtime.calls[0]!.input as { source: Observation; cards: unknown[] };
  assert.equal(input.cards.length, 1); assert.equal('gold' in input.source, false); assert.equal('target' in input.source, false);
  assert.deepEqual(memory.view()[1], { id: 'character:alice', text: 'Alice knows the news', kind: 'character', sourceIds: ['s1', 's2'], from: 10, to: 20 });
});

test('future or forgotten sources fail atomically, including preceding valid actions', async () => {
  const memory = new CardMemory('cards'); await memory.observe(source(1), rt([upsert('old', ['s1'])]));
  const before = memory.snapshot();
  await assert.rejects(memory.observe(source(2), rt([remove('old'), upsert('bad', ['s3'])])), /unavailable source/);
  assert.deepEqual(memory.snapshot(), before);
  await memory.observe(source(2), rt([remove('old')]));
  await assert.rejects(memory.observe(source(3), rt([upsert('revived', ['s1'])])), /unavailable source/);
});

test('capacity requires explicit deletion and does not silently discard cards', async () => {
  const memory = new CardMemory('cards', { maxCards: 1 }); await memory.observe(source(1), rt([upsert('old', ['s1'])]));
  const before = memory.snapshot();
  await assert.rejects(memory.observe(source(2), rt([upsert('new', ['s2'])])), /maxCards/);
  assert.deepEqual(memory.snapshot(), before);
  await memory.observe(source(2), rt([upsert('new', ['s2']), remove('old')]));
  assert.deepEqual(memory.view().map(card => card.id), ['new']);
});

test('empty actions, generic kind, and record length are enforced', async () => {
  const memory = new CardMemory('generic', { maxRecordChars: 4 }); await memory.observe(source(1), rt([]));
  assert.deepEqual(memory.view(), []);
  await assert.rejects(memory.observe(source(2), rt([upsert('g', ['s2'], 'ok')])), /kind/);
  await assert.rejects(memory.observe(source(2), rt([upsert('g', ['s2'], '12345', 'generic')])), /maxRecordChars/);
  await memory.observe(source(2), rt([upsert('g', ['s2'], '😀😀😀😀', 'generic')]));
  assert.equal(memory.view()[0]!.text, '😀😀😀😀');
});

test('snapshots restore isolated exact state and reject version/order corruption', async () => {
  const memory = new CardMemory('cards'); await memory.observe(source(1), rt([upsert('e', ['s1'])]));
  const snapshot = memory.snapshot(); const restored = new CardMemory('cards'); restored.restore(snapshot);
  snapshot.cards[0]!.text = 'changed'; snapshot.sources[0]![1] = 999;
  assert.deepEqual(restored.snapshot(), memory.snapshot());
  restored.view()[0]!.sourceIds.push('future'); assert.deepEqual(restored.view(), memory.view());
  assert.throws(() => restored.restore({ ...memory.snapshot(), version: '2' }));
  assert.throws(() => restored.restore({ ...memory.snapshot(), lastOrder: 99 }));
  const broken = memory.snapshot(); broken.cards[0]!.to = 999; assert.throws(() => restored.restore(broken), /real source/);
  assert.throws(() => new CardMemory('cards', { maxCards: 2 }).restore(memory.snapshot()));
});
