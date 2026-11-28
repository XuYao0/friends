import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Registry } from '../src/core/registry.js';
import { AgentRuntime } from '../src/core/runtime.js';
import { ArraySink } from '../src/core/storage.js';
import { runDataset } from '../src/core/runner.js';
import { BlockMemory, registerMemory } from '../src/plugins/memory.js';
import { meldReader, registerTask } from '../src/plugins/task.js';
import { compareNodeCandidates } from '../src/training/counterfactual.js';
import { exportTrajectories } from '../src/training/export.js';
import type { Dataset, ExperimentConfig, GenerateArgs, Observation, ReadInput, Runtime } from '../src/core/types.js';

function config(): ExperimentConfig {
  return {
    name: 'training-test', data: { plugin: 'fixture' }, memory: { plugin: 'tree', options: { blockSize: 1 } },
    retrieval: { plugin: 'recent' }, reader: { plugin: 'meld' }, prompt: { plugin: 'meld' },
    policies: { fixed: { provider: 'fixture', version: 'fixed-1' } }, roles: { writer: 'fixed', merger: 'fixed', reader: 'fixed' },
    trainableRoles: [], localWindow: 2, seed: 7,
    budget: { maxCalls: 100, maxTokens: 100000, maxToolRounds: 0, maxEvidenceChars: 10000 },
  };
}
function dataset(): Dataset {
  const observations = Array.from({ length: 8 }, (_, i) => ({ id: `s${i + 1}`, order: i + 1, speaker: 'A', text: `source-${i + 1}` }));
  const targets = observations.slice(2, 6).map(o => ({ id: `t${o.order}`, observationId: o.id, start: 0, end: o.text.length, speaker: o.speaker, text: o.text }));
  return { observations, targets, labels: Object.fromEntries(targets.map(t => [t.id, 'neutral'])), provenance: { fixture: true } };
}
function summary(input: unknown): string {
  const data = input as { sources?: Observation[]; children?: { text: string }[] };
  return (data.sources ?? data.children!).map(row => row.text).join(' + ');
}
function runtime(candidate?: string): Runtime & { calls: GenerateArgs[] } {
  const calls: GenerateArgs[] = [];
  return {
    calls, async emit() {},
    async generate(args) {
      calls.push(structuredClone(args));
      if (args.key.startsWith('candidate:')) return { value: { text: candidate }, callIds: [`source-${calls.length}`] };
      if (args.role !== 'reader') return { value: { text: summary(args.input) }, callIds: [`maintenance-${calls.length}`] };
      const input = args.input as ReadInput;
      const alpha = input.evidence.some(record => record.text.includes('ALPHA'));
      const correct = ((Number(input.target.id.slice(1)) - 3) % 2 === 0) === alpha;
      return { value: { emotion: correct ? 'neutral' : 'joy', reason: 'diagnostic', evidenceIds: [] }, callIds: [`reader-${calls.length}`] };
    },
  };
}

test('same-source sampling preserves exact original input/schema/tool records, isolates branches, and retains all four rewards', async () => {
  for (const nodeId of ['tree:1-1', 'tree:1-2']) {
    const data = dataset(); const memory = new BlockMemory('tree', { blockSize: 1 }); const build = runtime();
    for (const source of data.observations) await memory.observe(source, build);
    const baseline = memory.snapshot();
    const request = memory.requestForNode(nodeId);
    assert.deepEqual(request, build.calls.find(call => call.key === request.key));
    const registry = new Registry(); registerTask(registry);
    let readerInstances = 0, retrievalInstances = 0;
    registry.register('reader', 'isolated', () => {
      readerInstances++; let reads = 0;
      return { id: 'isolated', version: '1', async predict(input, rt) {
        assert.ok(++reads <= 4, 'reader state must not cross candidate branches');
        return meldReader.predict(input, rt);
      } };
    });
    registry.register('retrieval', 'isolated', () => {
      retrievalInstances++; let reads = 0;
      return { id: 'isolated', version: '1', async select(records) {
        assert.ok(++reads <= 4, 'retrieval state must not cross candidate branches');
        return structuredClone([...records]);
      } };
    });
    const cfg = config(); cfg.reader.plugin = 'isolated'; cfg.retrieval.plugin = 'isolated';
    for (const target of data.targets) Object.assign(target, { gold: 'GOLD-SECRET', futureAnalysis: 'FUTURE-SECRET' });
    for (const source of data.observations) Object.assign(source, { evaluation_only: 'LABEL-SECRET' });
    const runs = ['ALPHA', 'ALPHA', 'BETA', 'BETA'].map(runtime);
    const result = await compareNodeCandidates({ memory, nodeId, candidateCount: 4,
      targetIds: data.targets.map(t => t.id), dataset: data, config: cfg, registry, runtimeForCandidate: index => runs[index]! });
    assert.equal(readerInstances, 4); assert.equal(retrievalInstances, 4);
    assert.deepEqual(result.candidates.map(c => c.text), ['ALPHA', 'ALPHA', 'BETA', 'BETA'], 'independent candidates must not be deduplicated');
    assert.deepEqual(result.feedback.map(f => f.vector), [[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, 1]]);
    assert.deepEqual(result.feedback.map(f => f.reward), [0.5, 0.5, 0.5, 0.5]);
    for (const [index, run] of runs.entries()) {
      assert.deepEqual(run.calls[0], { ...request, key: `candidate:${nodeId}:${index}` });
      assert.equal(run.calls.filter(c => c.role === 'reader').length, 4);
      const recomputation = run.calls.filter(c => c.role === 'merger' && !c.key.startsWith('candidate:'));
      assert.equal(recomputation.length, nodeId === 'tree:1-1' ? 3 : 2);
      const serialized = JSON.stringify(run.calls);
      assert.ok(!serialized.includes('GOLD-SECRET') && !serialized.includes('FUTURE-SECRET') && !serialized.includes('LABEL-SECRET'));
      assert.ok(data.targets.every(target => !JSON.stringify(run.calls[0]).includes(target.id)));
      assert.deepEqual(run.calls[0]!.records, request.records);
    }
    assert.deepEqual(memory.snapshot(), baseline);
  }
});

test('candidate target selection is fixed and validated before any sampling', async () => {
  const data = dataset(); const memory = new BlockMemory('tree', { blockSize: 1 });
  for (const source of data.observations) await memory.observe(source, runtime());
  const registry = new Registry(); registerTask(registry); let sampled = false;
  const base = { memory, nodeId: 'tree:1-1', candidateCount: 2, dataset: data, config: config(), registry,
    runtimeForCandidate: () => { sampled = true; return runtime('ALPHA'); } };
  await assert.rejects(compareNodeCandidates({ ...base, targetIds: ['t3', 't3'] }), /distinct/);
  await assert.rejects(compareNodeCandidates({ ...base, targetIds: ['not-a-target'] }), /labeled future/);
  data.targets[0]!.text = 'MISMATCH';
  await assert.rejects(compareNodeCandidates({ ...base, targetIds: ['t3'] }), /Invalid target fragment/);
  assert.equal(sampled, false);
});

test('A0 exports each old action with only future rewards and one fixed total-target denominator', async () => {
  const registry = new Registry(); registerMemory(registry); registerTask(registry);
  registry.register('provider', 'fixture', () => ({ id: 'fixture', version: '1', async complete(request) {
    const input = JSON.parse(request.messages[0]!.content);
    const value = request.role === 'reader' ? { emotion: 'neutral', reason: 'fixture', evidenceIds: [] } : { text: summary(input) };
    return { text: JSON.stringify(value), model: 'fixture', usage: { inputTokens: 1, outputTokens: 1 } };
  } }));
  const cfg = config(), data = dataset(), sink = new ArraySink();
  const run = await runDataset(cfg, data, registry, new AgentRuntime(cfg, registry, sink), { fingerprint: 'training-test' });
  const exported = exportTrajectories(sink.events, run.results);
  const early = exported.find(row => row.role === 'writer' && row.at === 1)!;
  const later = exported.find(row => row.role === 'writer' && row.at === 4)!;
  assert.equal(early.feedback!.denominator, 4); assert.equal(early.feedback!.return, 1);
  assert.equal(later.feedback!.denominator, 4); assert.equal(later.feedback!.return, 0.5);
  assert.deepEqual(later.feedback!.targets!.map(t => t.targetId), ['t5', 't6']);
  assert.ok(exported.filter(row => row.role !== 'reader').every(row => row.feedback!.targets!.every(target => target.at > row.at)));
  assert.deepEqual(exported.filter(row => row.role === 'reader').map(row => [row.feedback!.targetId, row.feedback!.reward]), [['t3', 1], ['t4', 1], ['t5', 1], ['t6', 1]]);
  assert.equal(early.generatedTokenLogprobs, null);
});
