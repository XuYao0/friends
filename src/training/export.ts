import type { ExperimentResult, ModelRequest, ModelResponse, TraceEvent } from '../core/types.js';

/** Prepares data for an external optimizer. It does not update model parameters. */
export function exportTrajectories(events: TraceEvent[], results: ExperimentResult[]) {
  const labeled = results.filter(r => r.gold !== undefined);
  const committed = new Set(events.filter(e => e.type === 'observation.committed').map(e => e.at));
  const completedCalls = new Set(events.filter(e => e.type === 'generation.completed' && committed.has(e.at))
    .flatMap(e => (e.data as { callIds: string[] }).callIds));
  const responses = new Map(events.filter(e => e.type === 'model.response').map(e => {
    const d = e.data as { callId: string; response: ModelResponse };
    return [d.callId, d.response];
  }));
  return events.filter(e => e.type === 'model.request').flatMap(event => {
    const data = event.data as { callId: string; policy: string; policyVersion: string; trainable: boolean; targetId?: string; request: ModelRequest };
    const response = responses.get(data.callId);
    if (!response || !completedCalls.has(data.callId)) return [];
    const maintenance = data.request.role !== 'reader';
    const future = maintenance ? labeled.filter(r => r.at > event.at) : [];
    const correct = future.map(r => ({ targetId: r.target.id, at: r.at, gold: r.gold, predicted: r.prediction.emotion, reward: Number(r.prediction.emotion === r.gold) }));
    const input = JSON.parse(data.request.messages[0]!.content) as { target?: { id: string } } | null;
    const current = maintenance ? undefined : labeled.find(r => r.target.id === (data.targetId ?? input?.target?.id));
    return [{
      format: 1, callId: data.callId, role: data.request.role, at: event.at,
      policy: data.policy, policyVersion: data.policyVersion, trainable: data.trainable,
      request: data.request, response,
      generatedTokenLogprobs: response.logprobs ?? null,
      probabilityStatus: response.logprobs === undefined ? 'must-recompute-with-training-model' : 'provider-returned-unvalidated-for-training',
      feedback: maintenance ? {
        objective: 'sum-of-future-correctness / total-labeled-targets; gamma=1',
        denominator: labeled.length, targets: correct,
        return: labeled.length ? correct.reduce((n, r) => n + r.reward, 0) / labeled.length : null,
      } : current ? { objective: 'current-target-correctness', targetId: current.target.id,
        gold: current.gold, reward: Number(current.prediction.emotion === current.gold) } : null,
      lossScope: 'assistant-generated-tokens-only; input-and-tool-results-are-context',
    }];
  });
}

export function candidateFeedback(vectors: number[][]) {
  if (vectors.length < 2 || !vectors[0]?.length || vectors.some(v => v.length !== vectors[0]!.length || v.some(x => x !== 0 && x !== 1))) {
    throw new Error('At least two equal-length 0/1 reward vectors are required');
  }
  const rewards = vectors.map(v => v.reduce((sum, x) => sum + x, 0) / v.length);
  return rewards.map((reward, i) => ({
    reward, vector: vectors[i],
    advantage: reward - rewards.filter((_r, j) => j !== i).reduce((sum, x) => sum + x, 0) / (rewards.length - 1),
  }));
}
