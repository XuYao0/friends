import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Registry } from './registry.js';
import { validate } from './runtime.js';
import type { ExperimentConfig } from './types.js';
import { registerMemory } from '../plugins/memory.js';
import { registerProviders } from '../plugins/providers.js';
import { registerTask } from '../plugins/task.js';
import { registerDatasets } from '../data/datasets.js';
import { registerCards } from '../plugins/cards.js';

const plugin = { type: 'object', additionalProperties: false, properties: {
  plugin: { type: 'string', minLength: 1 }, options: { type: 'object' },
}, required: ['plugin'] };
const positive = { type: 'integer', minimum: 1 };
const role = { enum: ['writer', 'merger', 'reader'] };
export function validateConfig(value: unknown): asserts value is ExperimentConfig {
  validate({ type: 'object', additionalProperties: false, properties: {
    name: { type: 'string', pattern: '^[a-zA-Z0-9_-]+$' },
    data: plugin, memory: plugin, retrieval: plugin, reader: plugin, prompt: plugin,
    policies: { type: 'object', minProperties: 1, additionalProperties: {
      type: 'object', additionalProperties: false, properties: {
        provider: { type: 'string' }, version: { type: 'string', minLength: 1 }, options: { type: 'object' },
      }, required: ['provider', 'version'],
    } },
    roles: { type: 'object', additionalProperties: false, properties: {
      writer: { type: 'string' }, merger: { type: 'string' }, reader: { type: 'string' },
    }, required: ['writer', 'merger', 'reader'] },
    trainableRoles: { type: 'array', uniqueItems: true, items: role },
    plugins: { type: 'array', uniqueItems: true, items: { type: 'string' } },
    tools: { type: 'array', uniqueItems: true, items: { type: 'string' } },
    localWindow: { type: 'integer', minimum: 0 }, seed: { type: 'integer' },
    output: { type: 'string' }, checkpointEvery: positive,
    budget: { type: 'object', additionalProperties: false, properties: {
      maxCalls: positive, maxTokens: positive, maxToolRounds: { type: 'integer', minimum: 0 },
      maxEvidenceChars: { type: 'integer', minimum: 0 },
    }, required: ['maxCalls', 'maxTokens', 'maxToolRounds', 'maxEvidenceChars'] },
  }, required: ['name', 'data', 'memory', 'retrieval', 'reader', 'prompt', 'policies', 'roles', 'trainableRoles', 'localWindow', 'budget', 'seed'] }, value);
  const config = value as ExperimentConfig;
  for (const name of Object.values(config.roles)) if (!config.policies[name]) throw new Error(`Missing policy: ${name}`);
  // Trainability is a trace/export declaration; sharing parameters cannot freeze a writer.
  for (const [roleName, policyName] of Object.entries(config.roles)) {
    const trainable = config.trainableRoles.includes(roleName as 'writer' | 'merger' | 'reader');
    const sharedTrainable = Object.entries(config.roles).some(([other, name]) => name === policyName && config.trainableRoles.includes(other as 'writer' | 'merger' | 'reader'));
    if (!trainable && sharedTrainable) throw new Error(`Policy ${policyName} mixes frozen and trainable roles. Use separate frozen policy entries.`);
  }
}
export async function loadConfig(path: string): Promise<{ config: ExperimentConfig; baseDir: string }> {
  const config: unknown = JSON.parse(await readFile(path, 'utf8'));
  validateConfig(config);
  return { config, baseDir: dirname(resolve(path)) };
}
export async function createRegistry(config?: ExperimentConfig, baseDir = process.cwd()): Promise<Registry> {
  const registry = new Registry();
  registerMemory(registry); registerCards(registry); registerProviders(registry); registerTask(registry); registerDatasets(registry);
  for (const path of config?.plugins ?? []) {
    const module = await import(pathToFileURL(resolve(baseDir, path)).href);
    if (typeof module.register !== 'function') throw new Error(`Plugin module must export register(registry): ${path}`);
    await module.register(registry);
  }
  return registry;
}
