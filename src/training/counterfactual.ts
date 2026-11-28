import { BlockMemory } from '../plugins/memory.js';
import type { Dataset, ExperimentConfig, Runtime } from '../core/types.js';
import type { Registry } from '../core/registry.js';
import { EMOTIONS } from '../core/types.js';
import { validate } from '../core/runtime.js';
import { predictionSchema } from '../plugins/task.js';
import { candidateFeedback } from './export.js';

/**
 * Offline C diagnostic: same historical node, fixed future target set, isolated candidate branches.
 * The caller owns snapshot/policy versioning and sampling probabilities; this is not an optimizer.
 */
export async function compareNodeCandidates(args: {
  memory: BlockMemory; nodeId: string; candidateCount: number;
  targetIds: string[]; dataset: Dataset; config: ExperimentConfig; registry: Registry;
  runtimeForCandidate: (index: number) => Runtime;
}) {
  const { memory, config, dataset } = args;
  if (memory.id !== 'tree' || !Number.isSafeInteger(args.candidateCount) || args.candidateCount < 2) throw new Error('Requires tree memory and >=2 candidates');
  const snapshot = memory.snapshot();
  const source = snapshot.nodes.find(n => n.id === args.nodeId);
  if (!source) throw new Error('Unknown source node');
  if (!args.targetIds.length || new Set(args.targetIds).size !== args.targetIds.length) throw new Error('Future targets must be distinct');
  const targets = args.targetIds.map(id => {
    const t = dataset.targets.find(t => t.id === id);
    const observation = snapshot.observations.find(o => o.id === t?.observationId);
    if (!t || !observation || !EMOTIONS.includes(dataset.labels[id]!) || observation.order <= source.to) throw new Error(`Not a labeled future target covered by snapshot: ${id}`);
    const original = dataset.observations.find(o => o.id === observation.id);
    if (!original || original.order !== observation.order || original.text !== observation.text || original.speaker !== observation.speaker) throw new Error(`Dataset and memory source disagree: ${id}`);
    const target = { id: t.id, observationId: t.observationId, start: t.start, end: t.end, speaker: t.speaker, text: t.text };
    const chars = Array.from(observation.text);
    if (!Number.isSafeInteger(target.start) || !Number.isSafeInteger(target.end) || target.start < 0 || target.end <= target.start || target.end > chars.length ||
      chars.slice(target.start, target.end).join('') !== target.text) throw new Error(`Invalid target fragment: ${id}`);
    return { target, observation };
  });
  const sourceRequest = memory.requestForNode(source.id);
  const candidates = [];
  for (let index = 0; index < args.candidateCount; index++) {
    const runtime = args.runtimeForCandidate(index);
    const reader = args.registry.create('reader', config.reader.plugin, config.reader.options);
    const retrieval = args.registry.create('retrieval', config.retrieval.plugin, config.retrieval.options);
    const { value, callIds } = await runtime.generate({ ...structuredClone(sourceRequest), key: `candidate:${source.id}:${index}` });
    const text = (value as { text: string }).text;
    const branch = await memory.replaceNode(source.id, text, runtime);
    const predictions = [];
    for (const { target, observation } of targets) {
      const records = branch.viewAt(observation.order);
      const evidence = await retrieval.select(structuredClone(records), structuredClone(target), config.budget.maxEvidenceChars);
      const visibleIds = new Set(records.map(record => record.id));
      if (evidence.some(record => !visibleIds.has(record.id) || record.to >= observation.order)) throw new Error('Retrieval returned unavailable evidence');
      if (evidence.reduce((n, record) => n + Array.from(record.text).length, 0) > config.budget.maxEvidenceChars) throw new Error('Retrieval exceeded evidence budget');
      const local = snapshot.observations.filter(o => o.order < observation.order);
      const prefix = Array.from(observation.text).slice(0, target.start).join('').trim();
      if (prefix) local.push({ ...observation, id: `${observation.id}:prefix:${target.start}`, text: prefix });
      const prediction = await reader.predict(structuredClone({ target, at: observation.order, local: config.localWindow ? local.slice(-config.localWindow) : [], evidence }), runtime);
      validate(predictionSchema, prediction);
      predictions.push({ targetId: target.id, prediction, reward: Number(prediction.emotion === dataset.labels[target.id]) });
    }
    candidates.push({ index, text, sourceCallIds: callIds, predictions });
  }
  return { sourceId: source.id, sourceOrder: source.to, targetIds: [...args.targetIds],
    objective: 'fixed-selected-target-mean; not importance-weighted full-stream gradient',
    candidates, feedback: candidateFeedback(candidates.map(c => c.predictions.map(p => p.reward))) };
}
