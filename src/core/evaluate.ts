import { EMOTIONS } from './types.js';
import type { ExperimentResult } from './types.js';

export function evaluate(results: readonly ExperimentResult[]) {
  const labeled = results.filter(r => r.gold !== undefined);
  const perClass = Object.fromEntries(EMOTIONS.map(label => {
    const tp = labeled.filter(r => r.gold === label && r.prediction.emotion === label).length;
    const support = labeled.filter(r => r.gold === label).length;
    const predicted = labeled.filter(r => r.prediction.emotion === label).length;
    const precision = predicted ? tp / predicted : 0;
    const recall = support ? tp / support : 0;
    return [label, { support, predicted, precision, recall, f1: precision + recall ? 2 * precision * recall / (precision + recall) : 0 }];
  }));
  const accuracy = labeled.length ? labeled.filter(r => r.prediction.emotion === r.gold).length / labeled.length : null;
  return {
    predicted: results.length, labeled: labeled.length, accuracy,
    macroF1: labeled.length ? Object.values(perClass).reduce((sum, c) => sum + c.f1, 0) / EMOTIONS.length : null,
    weightedF1: labeled.length ? Object.values(perClass).reduce((sum, c) => sum + c.f1 * c.support, 0) / labeled.length : null,
    perClass,
  };
}

export function compareResults(before: ExperimentResult[], after: ExperimentResult[]) {
  const a = new Map(before.map(r => [r.target.id, r]));
  const b = new Map(after.map(r => [r.target.id, r]));
  if (a.size !== before.length || b.size !== after.length) throw new Error('Duplicate target IDs');
  if (a.size !== b.size || [...a.keys()].some(id => !b.has(id))) throw new Error('Comparison requires exactly the same target cohort');
  const fixed: string[] = [], regressed: string[] = [], bothWrong: string[] = [];
  for (const [id, old] of a) {
    const now = b.get(id)!;
    if (!old.gold || old.gold !== now.gold || JSON.stringify(old.target) !== JSON.stringify(now.target)) throw new Error(`Target or gold differs: ${id}`);
    const was = old.prediction.emotion === old.gold, is = now.prediction.emotion === now.gold;
    if (!was && is) fixed.push(id);
    if (was && !is) regressed.push(id);
    if (!was && !is) bothWrong.push(id);
  }
  return { count: a.size, fixed, regressed, bothWrong, netCorrect: fixed.length - regressed.length,
    accuracyDelta: a.size ? (fixed.length - regressed.length) / a.size : null };
}
