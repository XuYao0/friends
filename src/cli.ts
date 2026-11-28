import { appendFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import { createRegistry, loadConfig } from './core/config.js';
import { evaluate, compareResults } from './core/evaluate.js';
import { AgentRuntime, hash } from './core/runtime.js';
import { runDataset } from './core/runner.js';
import { atomicJson, JsonlSink, readJsonl } from './core/storage.js';
import type { ExperimentResult, RunCheckpoint, TraceEvent } from './core/types.js';
import { exportTrajectories } from './training/export.js';

async function projectRoot(): Promise<string> {
  let path = dirname(fileURLToPath(import.meta.url));
  for (;;) {
    try { if (JSON.parse(await readFile(join(path, 'package.json'), 'utf8')).name === 'friends-erc-lab') return path; }
    catch { /* Walk up from either src/cli.ts or dist/src/cli.js. */ }
    const parent = dirname(path);
    if (parent === path) throw new Error('Project package.json not found');
    path = parent;
  }
}
async function codeDigest(root: string, external: string[]): Promise<string> {
  const files = new Set<string>();
  async function visit(dir: string) {
    for (const item of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, item.name);
      if (item.isDirectory()) await visit(path);
      else if (/\.(ts|js|json)$/.test(item.name)) files.add(path);
    }
  }
  // Hash the code actually executing: src for tsx, dist/src for compiled Node runs.
  await visit(dirname(fileURLToPath(import.meta.url)));
  async function dependency(path: string): Promise<void> {
    if (files.has(path)) return;
    files.add(path);
    const source = await readFile(path, 'utf8');
    for (const imported of ts.preProcessFile(source, true, true).importedFiles) {
      if (!imported.fileName.startsWith('.')) continue;
      const target = resolve(dirname(path), imported.fileName);
      const candidates = target.endsWith('.js') && path.endsWith('.ts')
        ? [target.replace(/\.js$/, '.ts'), target] : [target, `${target}.ts`, `${target}.js`, join(target, 'index.ts'), join(target, 'index.js')];
      let found = false;
      for (const candidate of candidates) {
        try { await readFile(candidate); } catch { continue; }
        await dependency(candidate); found = true; break;
      }
      if (!found) throw new Error(`Cannot fingerprint local plugin dependency: ${target}`);
    }
  }
  for (const path of external) await dependency(path);
  files.add(join(root, 'package.json')); files.add(join(root, 'package-lock.json'));
  return hash(await Promise.all([...files].sort().map(async path => [path, await readFile(path, 'utf8')])));
}
async function reserveOutput(root: string, name: string, mock: boolean): Promise<string> {
  if (mock) {
    const path = join(root, '.runs', `${name}-${Date.now()}`);
    await mkdir(path, { recursive: true }); return path;
  }
  const parent = join(root, '..', 'experiment');
  await mkdir(parent, { recursive: true });
  for (;;) {
    const ids = (await readdir(parent)).map(name => Number(name.match(/^(\d{3})_/)?.[1] ?? 0));
    const next = Math.max(0, ...ids) + 1;
    if (next > 999) throw new Error('Three-digit experiment numbers exhausted');
    const path = join(parent, `${String(next).padStart(3, '0')}_${name}`);
    try { await mkdir(path); return path; }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error; }
  }
}

/** Discard incomplete state from the active trajectory, preserving its real cost and evidence. */
async function recover(path: string, cp: RunCheckpoint): Promise<RunCheckpoint> {
  let text: string;
  try { text = await readFile(join(path, 'trace.jsonl'), 'utf8'); }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT' && cp.eventSeq === 0) return cp; throw error; }
  const committed: string[] = [], interrupted: string[] = [];
  let lastSeq = 0, calls = cp.calls, unknownCostFailures = cp.unknownCostFailures ?? 0;
  const usage = structuredClone(cp.usage);
  const pendingRequests = new Set<string>();
  const lines = text.split('\n').filter(Boolean);
  for (const [index, line] of lines.entries()) {
    let event: TraceEvent;
    try { event = JSON.parse(line); }
    catch { if (index !== lines.length - 1) throw new Error('Corrupt interior trace event'); interrupted.push(line); continue; }
    if (event.seq <= cp.eventSeq) {
      if (event.seq !== lastSeq + 1) throw new Error('Committed trace sequence is corrupt');
      committed.push(line); lastSeq = event.seq; continue;
    }
    interrupted.push(line);
    if (event.type === 'model.request') { calls++; pendingRequests.add((event.data as { callId: string }).callId); }
    if (event.type === 'model.response') {
      pendingRequests.delete((event.data as { callId: string }).callId);
      const u = (event.data as { response: { usage: typeof usage } }).response.usage;
      usage.inputTokens += u.inputTokens; usage.outputTokens += u.outputTokens;
      usage.cachedInputTokens = (usage.cachedInputTokens ?? 0) + (u.cachedInputTokens ?? 0);
    }
    if (event.type === 'model.error') {
      pendingRequests.delete((event.data as { callId: string }).callId);
      const data = event.data as { usage?: typeof usage | null; costKnown?: boolean };
      if (data.usage) {
        usage.inputTokens += data.usage.inputTokens; usage.outputTokens += data.usage.outputTokens;
        usage.cachedInputTokens = (usage.cachedInputTokens ?? 0) + (data.usage.cachedInputTokens ?? 0);
      } else unknownCostFailures++;
    }
  }
  unknownCostFailures += pendingRequests.size;
  if (lastSeq !== cp.eventSeq) throw new Error('Committed trace is missing; refusing to resume');
  if (interrupted.length) {
    await appendFile(join(path, 'interrupted-attempts.jsonl'), interrupted.join('\n') + '\n');
    await writeFile(join(path, 'trace.jsonl'), committed.length ? committed.join('\n') + '\n' : '');
    process.stderr.write(`Resuming from source ${cp.nextIndex}; preserved ${interrupted.length} interrupted events separately.\n`);
  }
  return { ...cp, calls, usage, unknownCostFailures };
}

async function main(args: string[]): Promise<void> {
  const [command, path, ...rest] = args;
  if (command === 'plugins') {
    console.log((await createRegistry()).list().join('\n')); return;
  }
  if (command === 'compare' && path && rest.length === 1) {
    console.log(JSON.stringify(compareResults(await readJsonl<ExperimentResult>(join(resolve(path), 'predictions.jsonl')),
      await readJsonl<ExperimentResult>(join(resolve(rest[0]!), 'predictions.jsonl'))), null, 2)); return;
  }
  if (command === 'export' && path && rest.length === 0) {
    const directory = resolve(path);
    if ((JSON.parse(await readFile(join(directory, 'summary.json'), 'utf8'))).status !== 'complete') throw new Error('Only a completed run can be exported');
    const rows = exportTrajectories(await readJsonl<TraceEvent>(join(directory, 'trace.jsonl')),
      await readJsonl<ExperimentResult>(join(directory, 'predictions.jsonl')));
    const dest = join(directory, 'training-trajectories.jsonl');
    await writeFile(dest, rows.map(row => JSON.stringify(row)).join('\n') + (rows.length ? '\n' : ''));
    console.log(JSON.stringify({ path: dest, actions: rows.length, parametersUpdated: false })); return;
  }
  if (!['run', 'validate'].includes(command ?? '') || !path) {
    throw new Error('Usage: npm run lab -- run|validate CONFIG [--out DIRECTORY] [--resume]\n       npm run lab -- plugins|compare RUN_A RUN_B|export RUN');
  }
  let explicitOutput: string | undefined, resume = false;
  for (let i = 0; i < rest.length; i++) {
    if (rest[i] === '--out' && rest[i + 1]) explicitOutput = resolve(rest[++i]!);
    else if (rest[i] === '--resume') resume = true;
    else throw new Error(`Unknown option: ${rest[i]}`);
  }
  if (command === 'validate' && (explicitOutput || resume)) throw new Error('validate does not accept run options');
  const { config, baseDir } = await loadConfig(path);
  const registry = await createRegistry(config, baseDir);
  // Construct all plugins before reserving an experiment directory or making any requests.
  registry.create('memory', config.memory.plugin, config.memory.options);
  registry.create('retrieval', config.retrieval.plugin, config.retrieval.options);
  registry.create('reader', config.reader.plugin, config.reader.options);
  registry.create('prompt', config.prompt.plugin, config.prompt.options);
  const dataset = await registry.create('data', config.data.plugin, config.data.options).load(baseDir);
  if (!dataset.observations.length || !dataset.targets.length) throw new Error('Dataset must contain observations and targets');
  if (command === 'validate') {
    console.log(JSON.stringify({ observations: dataset.observations.length, targets: dataset.targets.length,
      labels: Object.keys(dataset.labels).length, provenance: Object.fromEntries(Object.entries(dataset.provenance).map(([k, v]) =>
        [k, Array.isArray(v) ? { count: v.length, examples: v.slice(0, 3) } : v])) }, null, 2)); return;
  }
  const root = await projectRoot();
  const fingerprint = hash({ config, dataset, code: await codeDigest(root, (config.plugins ?? []).map(p => resolve(baseDir, p))) });
  let output = explicitOutput ?? (config.output ? resolve(baseDir, config.output) : undefined);
  let cp: RunCheckpoint;
  if (resume) {
    if (!output) throw new Error('--resume requires --out or config.output');
    cp = JSON.parse(await readFile(join(output, 'checkpoint.json'), 'utf8'));
    if (cp.fingerprint !== fingerprint) throw new Error('Configuration, data, or code changed since checkpoint');
    cp = await recover(output, cp);
    await atomicJson(join(output, 'checkpoint.json'), cp);
  } else {
    if (output) { await mkdir(dirname(output), { recursive: true }); await mkdir(output); }
    else output = await reserveOutput(root, config.name, Object.values(config.policies).every(p => p.provider === 'mock'));
    cp = { format: 1, fingerprint, nextIndex: 0, eventSeq: 0,
      memory: registry.create('memory', config.memory.plugin, config.memory.options).snapshot(),
      local: [], results: [], calls: 0, usage: { inputTokens: 0, outputTokens: 0, cachedInputTokens: 0 } };
    await atomicJson(join(output, 'manifest.json'), { format: 1, config, fingerprint, provenance: dataset.provenance,
      observations: dataset.observations.length, targets: dataset.targets.length, createdAt: new Date().toISOString(),
      node: process.version, optimizerImplemented: false });
    await atomicJson(join(output, 'checkpoint.json'), cp);
  }
  console.log(`Run directory: ${output}`);
  const runtime = new AgentRuntime(config, registry, new JsonlSink(join(output, 'trace.jsonl')));
  try {
    const run = await runDataset(config, dataset, registry, runtime, {
      fingerprint, checkpoint: cp,
      save: cp => atomicJson(join(output!, 'checkpoint.json'), cp),
      progress: (completed, total, targets) => process.stderr.write(`Sources ${completed}/${total}; targets ${targets}; calls ${runtime.calls}\n`),
    });
    await writeFile(join(output, 'predictions.jsonl'), run.results.map(r => JSON.stringify(r)).join('\n') + '\n');
    const summary = { status: 'complete', ...evaluate(run.results), calls: runtime.calls, usage: runtime.usage, unknownCostFailures: runtime.unknownCostFailures };
    await atomicJson(join(output, 'summary.json'), summary);
    console.log(JSON.stringify(summary, null, 2));
  } catch (error) {
    await atomicJson(join(output, 'summary.json'), { status: 'interrupted', error: String(error), calls: runtime.calls, usage: runtime.usage, unknownCostFailures: runtime.unknownCostFailures });
    throw error;
  }
}

main(process.argv.slice(2)).catch(error => { console.error(String(error)); process.exitCode = 1; });
