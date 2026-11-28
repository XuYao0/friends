import type { Registry } from '../src/core/registry.js';

/** A complete ablation plugin: retain ONLY event memory, with the same character budget. */
export function register(registry: Registry): void {
  registry.register('retrieval', 'events-only', () => ({
    id: 'events-only', version: '1',
    async select(records, _target, budget) {
      const result = [];
      for (const record of [...records].filter(r => r.kind === 'event').sort((a, b) => b.to - a.to)) {
        const size = Array.from(record.text).length;
        if (size <= budget) { result.push(structuredClone(record)); budget -= size; }
      }
      return result;
    },
  }));
}
