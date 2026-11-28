import { test } from 'node:test';
import assert from 'node:assert/strict';
import { evaluate, compareResults } from '../src/core/evaluate.js';
import type { Emotion, ExperimentResult } from '../src/core/types.js';

function row(id: string, gold: Emotion, prediction: Emotion): ExperimentResult {
  return { target: { id, observationId: id, start: 0, end: 1, speaker: 'A', text: 'x' }, at: Number(id),
    gold, prediction: { emotion: prediction, reason: '', evidenceIds: [] }, evidence: [] };
}
test('metrics use seven classes and distinguish class-weighted F1 from accuracy', () => {
  const result = evaluate([row('1', 'neutral', 'neutral'), row('2', 'neutral', 'joy'), row('3', 'joy', 'joy')]);
  assert.equal(result.accuracy, 2 / 3);
  assert.equal(result.macroF1, (2 / 3 + 2 / 3) / 7);
  assert.equal(result.weightedF1, 2 / 3);
  const other = evaluate([row('1', 'neutral', 'neutral'), row('2', 'neutral', 'neutral'), row('3', 'joy', 'neutral')]);
  assert.equal(other.accuracy, 2 / 3);
  assert.ok(Math.abs(other.weightedF1! - 0.8 * 2 / 3) < 1e-12);
  assert.equal(evaluate([]).accuracy, null);
});
test('paired comparison counts fixes and regressions on exactly the same gold targets', () => {
  const before = [row('1', 'joy', 'neutral'), row('2', 'neutral', 'neutral')];
  const after = [row('2', 'neutral', 'joy'), row('1', 'joy', 'joy')];
  assert.deepEqual(compareResults(before, after), { count: 2, fixed: ['1'], regressed: ['2'], bothWrong: [], netCorrect: 0, accuracyDelta: 0 });
  assert.throws(() => compareResults(before, [after[0]!]), /same target cohort/);
  assert.throws(() => compareResults(before, [row('1', 'anger', 'anger'), after[0]!]), /gold differs/);
});
