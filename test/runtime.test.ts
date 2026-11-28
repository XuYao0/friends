import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { Registry } from '../src/core/registry.js';
import { AgentRuntime } from '../src/core/runtime.js';
import { runDataset } from '../src/core/runner.js';
import { ArraySink } from '../src/core/storage.js';
import { registerMemory } from '../src/plugins/memory.js';
import { predictionSchema, registerTask } from '../src/plugins/task.js';
import type { Dataset, ExperimentConfig, ModelRequest, ModelResponse, Prediction, TraceEvent } from '../src/core/types.js';

const config = (): ExperimentConfig => ({
  name: 'runtime-fixture', data: { plugin: 'fixture' }, memory: { plugin: 'independent', options: { blockSize: 1 } },
  retrieval: { plugin: 'recent' }, reader: { plugin: 'meld' }, prompt: { plugin: 'meld' },
  policies: { fixed: { provider: 'fixture', version: 'fixed-1' } }, roles: { writer: 'fixed', merger: 'fixed', reader: 'fixed' },
  trainableRoles: [], localWindow: 12, seed: 42,
  budget: { maxCalls: 30, maxTokens: 10000, maxToolRounds: 2, maxEvidenceChars: 1000 },
});
const dataset = (): Dataset => ({
  observations: [
    { id: 'old', order: 1, speaker: 'A', text: 'The job interview went badly.' },
    { id: 'current', order: 2, speaker: 'B', text: '🙂前Hello世界Bye尾声' },
    { id: 'future', order: 3, speaker: 'A', text: 'Later, everyone celebrates.' },
  ],
  targets: [
    { id: 't1', observationId: 'current', start: 2, end: 7, speaker: 'B', text: 'Hello' },
    { id: 't2', observationId: 'current', start: 9, end: 12, speaker: 'B', text: 'Bye' },
  ], labels: { t1: 'neutral', t2: 'neutral' }, provenance: { fixture: true },
});
const neutral: Prediction = { emotion: 'neutral', reason: 'Fixture response', evidenceIds: [] };
const answer = (value: unknown): ModelResponse => ({ text: JSON.stringify(value), model: 'fixture', usage: { inputTokens: 2, outputTokens: 1 } });
type Handler = (request: ModelRequest, index: number) => ModelResponse | Promise<ModelResponse>;
function harness(cfg = config(), handler: Handler = request => {
  if (request.role === 'reader') return answer(neutral);
  const input = JSON.parse(request.messages[0]!.content);
  return answer({ text: (input.sources ?? input.children).map((row: { text: string }) => row.text).join(' | ') });
}) {
  const registry = new Registry(), sink = new ArraySink(), requests: ModelRequest[] = [];
  registerMemory(registry); registerTask(registry);
  registry.register('provider', 'fixture', () => ({ id: 'fixture', version: '1', async complete(request) {
    requests.push(structuredClone(request)); return handler(request, requests.length - 1);
  } }));
  const runtime = new AgentRuntime(cfg, registry, sink);
  return { registry, sink, requests, runtime,
    run: (data: Dataset) => runDataset(cfg, data, registry, runtime, { fingerprint: 'fixture' }),
  };
}
const payload = (event: TraceEvent): Record<string, any> => event.data as Record<string, any>;

test('changing gold labels changes evaluation only, not any model request or memory', async () => {
  const firstData = dataset(), otherData = dataset();
  otherData.labels = { t1: 'joy', t2: 'anger' };
  // Extra actor-side properties are discarded even if an upstream caller casts a wider object.
  Object.assign(otherData.observations[0]!, { emotion: 'fear', gold: 'disgust', evaluation_only: { label: 'sadness' } });
  Object.assign(otherData.targets[0]!, { gold: 'fear', reason: 'GOLD-ONLY-SECRET' });
  const first = harness(), other = harness();
  const a = await first.run(firstData), b = await other.run(otherData);
  assert.deepEqual(other.requests, first.requests);
  assert.deepEqual(b.memory.snapshot(), a.memory.snapshot());
  assert.deepEqual(a.results.map(r => r.correct), [true, true]);
  assert.deepEqual(b.results.map(r => r.correct), [false, false]);
  assert.ok(other.sink.events.some(e => e.type === 'evaluation' && payload(e).gold === 'joy'));
});

test('future observations and the unspoken suffix cannot change the current prediction request', async () => {
  const original = dataset(), changed = dataset();
  changed.observations[1]!.text = '🙂前Hello世界ByeA completely different future ending';
  changed.observations[2]!.text = 'FUTURE SECRET: they are all furious instead.';
  const first = harness(), second = harness();
  await first.run(original); await second.run(changed);
  assert.deepEqual(second.requests.filter(r => r.role === 'reader'), first.requests.filter(r => r.role === 'reader'));
  const readers = JSON.stringify(second.requests.filter(r => r.role === 'reader'));
  assert.ok(!readers.includes('FUTURE SECRET'));
  assert.ok(!readers.includes('different future ending'));
});

test('multiple Unicode fragments see only their own prior prefix and are predicted before the whole utterance is written', async () => {
  const run = harness(); await run.run(dataset());
  const readers = run.requests.filter(r => r.role === 'reader').map(r => JSON.parse(r.messages[0]!.content));
  assert.equal(readers[0].local.at(-1).text, '🙂前');
  assert.equal(readers[1].local.at(-1).text, '🙂前Hello世界');
  assert.equal(readers[0].target.text, 'Hello'); assert.equal(readers[1].target.text, 'Bye');
  assert.ok(readers.every(input => input.evidence.every((r: { to: number }) => r.to < 2)));
  const current = run.sink.events.filter(e => e.at === 2);
  const predictions = current.map((e, index) => e.type === 'prediction' ? index : -1).filter(i => i >= 0);
  const write = current.findIndex(e => e.type === 'model.request' && payload(e).request.role === 'writer');
  assert.equal(predictions.length, 2); assert.ok(write > Math.max(...predictions));
  const writer = run.requests.find(r => r.role === 'writer' && r.messages[0]!.content.includes('🙂前Hello世界Bye尾声'));
  assert.ok(writer, 'The complete source should become observable only after both target predictions');
});

test('actual tool success and validation failure are both returned to the next model request', async () => {
  const cfg = config(); cfg.tools = ['memory_get']; cfg.memory = { plugin: 'raw', options: { blockSize: 1 } };
  let readers = 0;
  const run = harness(cfg, request => {
    readers++;
    if (readers === 1) {
      const input = JSON.parse(request.messages[0]!.content);
      return { ...answer(null), text: '', toolCalls: [
        { id: 'good', name: 'memory_get', arguments: { id: input.evidence[0].id } },
        { id: 'bad', name: 'memory_get', arguments: { id: 99 } },
      ] };
    }
    if (readers === 2) {
      const results = request.messages.filter(m => m.role === 'tool');
      assert.equal(results.length, 2); assert.deepEqual(results.map(m => m.toolCallId), ['good', 'bad']);
      assert.match(JSON.parse(results[0]!.content).text, /interview went badly/);
      assert.match(JSON.parse(results[1]!.content).error, /must be string/);
    }
    return answer(neutral);
  });
  await run.run(dataset());
  const tools = run.sink.events.filter(e => e.type === 'tool.result').map(payload);
  assert.deepEqual(tools.map(t => t.ok), [true, false]);
  assert.match(tools[0]!.result.text, /interview went badly/);
  assert.equal(run.requests.length, 3);
});

test('call and token budgets stop before a further provider request', async () => {
  for (const kind of ['maxCalls', 'maxTokens'] as const) {
    const cfg = config(); cfg.tools = ['memory_get']; cfg.budget[kind] = kind === 'maxCalls' ? 1 : 3;
    const run = harness(cfg, () => ({ ...answer(null), text: '', toolCalls: [{ id: 'lookup', name: 'memory_get', arguments: { id: 'absent' } }] }));
    await assert.rejects(run.runtime.generate({ role: 'reader', input: {}, schema: predictionSchema, key: 'budget', at: 1 }), /budget exhausted/);
    assert.equal(run.requests.length, 1, `No second request after ${kind} is exhausted`);
  }
});

test('invalid emotion labels fail explicitly and never become neutral predictions', async () => {
  const cfg = config(); cfg.memory = { plugin: 'none' };
  const run = harness(cfg, () => answer({ ...neutral, emotion: 'confused' }));
  await assert.rejects(run.run(dataset()), /Invalid structured value/);
  assert.equal(run.sink.events.filter(e => e.type === 'prediction').length, 0);
  assert.ok(run.sink.events.some(e => e.type === 'model.invalid'));
});

test('a module loaded from configuration can replace the reader without changing the runner', async t => {
  const { createRegistry, validateConfig } = await import('../src/core/config.js');
  const directory = await mkdtemp(join(tmpdir(), 'friends-runtime-plugin-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  await writeFile(join(directory, 'custom-reader.mjs'), `export function register(registry) {
    registry.register('reader', 'custom-reader', options => ({ id: 'custom-reader', version: 'test-1',
      async predict() { return { emotion: options.emotion, reason: 'Plugin supplied answer', evidenceIds: [] }; }
    }));
  }`);
  const cfg = config(); cfg.plugins = ['./custom-reader.mjs']; cfg.reader = { plugin: 'custom-reader', options: { emotion: 'joy' } };
  cfg.memory = { plugin: 'none' }; cfg.policies.fixed!.provider = 'mock';
  const checkConfig: (value: unknown) => void = validateConfig;
  checkConfig(cfg);
  const registry = await createRegistry(cfg, directory), sink = new ArraySink(), runtime = new AgentRuntime(cfg, registry, sink);
  const result = await runDataset(cfg, dataset(), registry, runtime, { fingerprint: 'custom' });
  assert.deepEqual(result.results.map(r => r.prediction.emotion), ['joy', 'joy']);
  assert.equal(runtime.calls, 0);
  assert.deepEqual(payload(sink.events.find(e => e.type === 'run.start')!).components.reader, ['custom-reader', 'test-1']);
});

test('configuration rejects a policy shared by frozen and trainable roles', async () => {
  const { validateConfig } = await import('../src/core/config.js');
  const cfg = config(); cfg.trainableRoles = ['reader'];
  assert.throws(() => validateConfig(cfg), /mixes frozen and trainable/);
  cfg.policies.reader = { provider: 'fixture', version: 'reader-adapter-v2' }; cfg.roles.reader = 'reader';
  assert.doesNotThrow(() => validateConfig(cfg));
});
