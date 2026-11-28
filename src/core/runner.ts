import type { Dataset, ExperimentConfig, ExperimentResult, MemoryPlugin, Observation, RunCheckpoint } from './types.js';
import { AgentRuntime } from './runtime.js';
import type { Registry } from './registry.js';
import { predictionSchema } from '../plugins/task.js';
import { validate } from './runtime.js';

export interface RunOptions {
  fingerprint: string;
  checkpoint?: RunCheckpoint;
  save?: (checkpoint: RunCheckpoint) => Promise<void>;
  progress?: (completed: number, total: number, targets: number) => void;
}

export async function runDataset(config: ExperimentConfig, dataset: Dataset, registry: Registry, runtime: AgentRuntime, options: RunOptions) {
  const memory: MemoryPlugin = registry.create('memory', config.memory.plugin, config.memory.options);
  const retrieval = registry.create('retrieval', config.retrieval.plugin, config.retrieval.options);
  const reader = registry.create('reader', config.reader.plugin, config.reader.options);
  let local: Observation[] = [], results: ExperimentResult[] = [], start = 0;
  if (options.checkpoint) {
    const cp = options.checkpoint;
    if (cp.format !== 1 || cp.fingerprint !== options.fingerprint) throw new Error('Checkpoint does not match config, source code, or data');
    memory.restore(cp.memory); local = structuredClone(cp.local); results = structuredClone(cp.results); start = cp.nextIndex;
    runtime.seq = cp.eventSeq; runtime.calls = cp.calls; runtime.usage = structuredClone(cp.usage);
    runtime.unknownCostFailures = cp.unknownCostFailures ?? 0;
  }
  if (start > dataset.observations.length) throw new Error('Checkpoint cursor exceeds source stream');
  if (start === dataset.observations.length) return { results, memory, checkpoint: options.checkpoint };
  const targetMap = new Map<string, typeof dataset.targets>();
  for (const target of dataset.targets) targetMap.set(target.observationId, [...(targetMap.get(target.observationId) ?? []), target]);
  for (const group of targetMap.values()) group.sort((a, b) => a.start - b.start || a.id.localeCompare(b.id));
  await runtime.emit('run.start', start ? dataset.observations[start - 1]!.order : -1, {
    resume: start > 0, fingerprint: options.fingerprint,
    components: { memory: [memory.id, memory.version], retrieval: [retrieval.id, retrieval.version], reader: [reader.id, reader.version] },
  });
  let checkpoint: RunCheckpoint | undefined = options.checkpoint;
  for (let i = start; i < dataset.observations.length; i++) {
    // Reconstruct actor input explicitly. Extra fields and evaluation labels cannot leak through a cast.
    const source = dataset.observations[i]!;
    const observation: Observation = {
      id: source.id, order: source.order, speaker: source.speaker, text: source.text,
      ...(source.season === undefined ? {} : { season: source.season }),
      ...(source.episode === undefined ? {} : { episode: source.episode }),
      ...(source.scene === undefined ? {} : { scene: source.scene }),
    };
    for (const t of targetMap.get(observation.id) ?? []) {
      const target = { id: t.id, observationId: t.observationId, start: t.start, end: t.end, speaker: t.speaker, text: t.text };
      const records = memory.view();
      if (records.some(r => r.to >= observation.order)) throw new Error('Memory exposes current/future source');
      const evidence = await retrieval.select(structuredClone(records), structuredClone(target), config.budget.maxEvidenceChars);
      const visibleIds = new Set(records.map(r => r.id));
      if (evidence.some(r => !visibleIds.has(r.id) || r.to >= observation.order)) throw new Error('Retrieval returned unavailable evidence');
      if (evidence.reduce((n, r) => n + Array.from(r.text).length, 0) > config.budget.maxEvidenceChars) throw new Error('Retrieval exceeded evidence budget');
      const prefix = Array.from(observation.text).slice(0, target.start).join('').trim();
      const context = structuredClone(local);
      if (prefix) context.push({ ...observation, id: `${observation.id}:prefix:${target.start}`, text: prefix });
      // Same-turn prefix counts as one history entry, never including target or suffix.
      const input = { target, at: observation.order, local: config.localWindow ? context.slice(-config.localWindow) : [], evidence };
      const prediction = await reader.predict(structuredClone(input), runtime);
      validate(predictionSchema, prediction);
      const gold = dataset.labels[target.id];
      const result: ExperimentResult = { target, at: observation.order, prediction, evidence,
        ...(gold === undefined ? {} : { gold, correct: prediction.emotion === gold }) };
      results.push(result);
      await runtime.emit('prediction', observation.order, { target, prediction, evidenceIds: evidence.map(r => r.id) });
      // Scoring is an external event; never appended to the model's conversation or memory.
      if (gold !== undefined) await runtime.emit('evaluation', observation.order, { targetId: target.id, gold, correct: result.correct });
    }
    await memory.observe(structuredClone(observation), runtime);
    local = config.localWindow ? [...local, observation].slice(-config.localWindow) : [];
    await runtime.emit('observation.committed', observation.order, { sourceId: observation.id });
    if ((i + 1) % (config.checkpointEvery ?? 100) === 0 || i === dataset.observations.length - 1) {
      checkpoint = { format: 1, fingerprint: options.fingerprint, nextIndex: i + 1, eventSeq: runtime.seq,
        memory: memory.snapshot(), local: structuredClone(local), results: structuredClone(results),
        calls: runtime.calls, usage: structuredClone(runtime.usage), unknownCostFailures: runtime.unknownCostFailures };
      await options.save?.(checkpoint);
      options.progress?.(i + 1, dataset.observations.length, results.length);
    }
  }
  return { results, memory, checkpoint };
}
