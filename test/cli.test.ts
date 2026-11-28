import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import test, { type TestContext } from 'node:test';
import type { ExperimentConfig, ExperimentResult, RunCheckpoint, TraceEvent } from '../src/core/types.js';

const exec = promisify(execFile);
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
async function temporary(t: TestContext): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), 'friends-cli-test-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  return directory;
}
async function cli(args: string[], environment: Record<string, string> = {}) {
  try {
    const result = await exec(process.execPath, ['--import', 'tsx', join(root, 'src/cli.ts'), ...args], {
      cwd: root, timeout: 30_000, maxBuffer: 2_000_000,
      env: { ...process.env, FRIENDS_CLI_TEST_FAIL_AT: '', ...environment },
    });
    return { code: 0, ...result };
  } catch (error) {
    const value = error as { code?: number | string; stdout?: string; stderr?: string };
    return { code: value.code ?? 1, stdout: value.stdout ?? '', stderr: value.stderr ?? '' };
  }
}
const json = async <T = Record<string, any>>(path: string): Promise<T> => JSON.parse(await readFile(path, 'utf8'));
const jsonl = async <T>(path: string): Promise<T[]> => (await readFile(path, 'utf8')).split('\n').filter(Boolean).map(line => JSON.parse(line));
const success = (result: Awaited<ReturnType<typeof cli>>): void => assert.equal(result.code, 0, result.stderr || result.stdout);
async function demoConfig(): Promise<ExperimentConfig> {
  const cfg = await json<ExperimentConfig>(join(root, 'configs/demo.json'));
  cfg.data.options = { path: join(root, 'examples/dialogue.json') };
  return cfg;
}

test('CLI demo writes usable results, exports trajectories, and resumes without extra model calls', async t => {
  const directory = await temporary(t), out = join(directory, 'run');
  success(await cli(['run', join(root, 'configs/demo.json'), '--out', out]));
  const before = await json(join(out, 'summary.json'));
  assert.equal(before.status, 'complete'); assert.equal(before.predicted, 2);
  assert.equal(before.labeled, 2); assert.ok(before.calls > 0);
  const predictions = await jsonl<ExperimentResult>(join(out, 'predictions.jsonl'));
  assert.equal(predictions.length, 2);
  assert.deepEqual(predictions.map(row => row.prediction.emotion), ['anger', 'joy']);
  const manifest = await json(join(out, 'manifest.json'));
  assert.equal(manifest.optimizerImplemented, false);
  assert.equal(manifest.provenance.synthetic, true);
  success(await cli(['export', out]));
  const trajectories = await jsonl<Record<string, any>>(join(out, 'training-trajectories.jsonl'));
  assert.equal(trajectories.length, before.calls);
  assert.ok(trajectories.some(row => row.role === 'writer'));
  assert.ok(trajectories.some(row => row.role === 'reader'));
  assert.ok(trajectories.every(row => row.request && row.response));
  success(await cli(['run', join(root, 'configs/demo.json'), '--out', out, '--resume']));
  const after = await json(join(out, 'summary.json'));
  assert.equal(after.calls, before.calls); assert.deepEqual(after.usage, before.usage);
  assert.deepEqual(await jsonl(join(out, 'predictions.jsonl')), predictions);
});

test('CLI refuses to resume a run after experimental configuration changes', async t => {
  const directory = await temporary(t), out = join(directory, 'run'), file = join(directory, 'experiment.json');
  const cfg = await demoConfig(); await writeFile(file, JSON.stringify(cfg));
  success(await cli(['run', file, '--out', out]));
  const before = await readFile(join(out, 'predictions.jsonl'), 'utf8');
  cfg.seed += 1; await writeFile(file, JSON.stringify(cfg));
  const rejected = await cli(['run', file, '--out', out, '--resume']);
  assert.notEqual(rejected.code, 0); assert.match(rejected.stderr, /changed since checkpoint/);
  assert.equal(await readFile(join(out, 'predictions.jsonl'), 'utf8'), before);
});

test('CLI loads the shipped external retrieval plugin from experiment configuration', async t => {
  const directory = await temporary(t), out = join(directory, 'run'), file = join(directory, 'experiment.json');
  const cfg = await demoConfig(); cfg.plugins = [join(root, 'examples/custom-plugin.ts')];
  cfg.retrieval = { plugin: 'events-only' }; cfg.memory = { plugin: 'raw', options: { blockSize: 1 } };
  await writeFile(file, JSON.stringify(cfg));
  success(await cli(['run', file, '--out', out]));
  const events = await jsonl<TraceEvent>(join(out, 'trace.jsonl'));
  const start = events.find(event => event.type === 'run.start')!.data as Record<string, any>;
  assert.deepEqual(start.components.retrieval, ['events-only', '1']);
  const predictions = await jsonl<ExperimentResult>(join(out, 'predictions.jsonl'));
  assert.ok(predictions.every(row => row.evidence.length === 0), 'The events-only plugin should exclude raw records');
});

test('an interrupted CLI run resumes from its checkpoint and matches a complete run while retaining failed-attempt costs', async t => {
  const directory = await temporary(t), file = join(directory, 'experiment.json');
  const recovered = join(directory, 'recovered'), direct = join(directory, 'direct');
  const observations = Array.from({ length: 4 }, (_, index) => ({ id: `u${index}`, order: index, speaker: 'A', text: `Observation ${index}.` }));
  await writeFile(join(directory, 'data.json'), JSON.stringify({ observations,
    targets: observations.map(row => ({ id: `t${row.id}`, observationId: row.id, speaker: row.speaker, text: row.text, start: 0, end: row.text.length })),
    labels: Object.fromEntries(observations.map(row => [`t${row.id}`, 'neutral'])), provenance: { synthetic: true },
  }));
  await writeFile(join(directory, 'provider.mjs'), `export function register(registry) {
    registry.register('provider', 'interrupt-fixture', () => {
      let calls = 0;
      return { id: 'interrupt-fixture', version: '1', async complete(request) {
        if (++calls === Number(process.env.FRIENDS_CLI_TEST_FAIL_AT)) throw new Error('Injected temporary provider failure');
        const input = JSON.parse(request.messages[0].content);
        const value = request.role === 'reader'
          ? { emotion: 'neutral', reason: 'Deterministic fixture', evidenceIds: [] }
          : { text: input.sources.map(row => row.text).join(' | ') };
        return { text: JSON.stringify(value), model: 'fixture', usage: { inputTokens: 2, outputTokens: 1 } };
      }};
    });
  }`);
  const cfg = await demoConfig(); cfg.data = { plugin: 'json', options: { path: './data.json' } };
  cfg.plugins = ['./provider.mjs']; cfg.memory = { plugin: 'independent', options: { blockSize: 1 } };
  cfg.policies.shared!.provider = 'interrupt-fixture'; cfg.checkpointEvery = 1;
  await writeFile(file, JSON.stringify(cfg));
  const failed = await cli(['run', file, '--out', recovered], { FRIENDS_CLI_TEST_FAIL_AT: '4' });
  assert.notEqual(failed.code, 0); assert.match(failed.stderr, /Injected temporary provider failure/);
  assert.equal((await json(join(recovered, 'summary.json'))).status, 'interrupted');
  assert.equal((await json<RunCheckpoint>(join(recovered, 'checkpoint.json'))).nextIndex, 1);
  success(await cli(['run', file, '--out', recovered, '--resume']));
  success(await cli(['run', file, '--out', direct]));
  const a = await jsonl<ExperimentResult>(join(recovered, 'predictions.jsonl'));
  const b = await jsonl<ExperimentResult>(join(direct, 'predictions.jsonl'));
  assert.deepEqual(a, b); assert.equal(a.length, 4);
  const recoveredSummary = await json(join(recovered, 'summary.json')), directSummary = await json(join(direct, 'summary.json'));
  assert.equal(recoveredSummary.calls, directSummary.calls + 2);
  assert.equal(recoveredSummary.usage.inputTokens, directSummary.usage.inputTokens + 2);
  assert.equal(recoveredSummary.usage.outputTokens, directSummary.usage.outputTokens + 1);
  const interrupted = await jsonl<TraceEvent>(join(recovered, 'interrupted-attempts.jsonl'));
  assert.ok(interrupted.some(event => event.type === 'model.error'));
  const active = await jsonl<TraceEvent>(join(recovered, 'trace.jsonl'));
  assert.equal(new Set(active.map(event => event.seq)).size, active.length);
  assert.equal(active.filter(event => event.type === 'prediction').length, 4);
  success(await cli(['export', recovered]));
  const exported = await jsonl<Record<string, any>>(join(recovered, 'training-trajectories.jsonl'));
  assert.equal(exported.length, directSummary.calls, 'Interrupted trajectories must not be mixed into the active training export');
});
