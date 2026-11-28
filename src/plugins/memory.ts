import { Registry } from '../core/registry.js';
import type { GenerateArgs, MemoryPlugin, MemoryRecord, Observation, Options, Runtime } from '../core/types.js';

export type MemoryMode = 'none' | 'raw' | 'independent' | 'tree';
type Settings = { blockSize: number; maxRecordChars: number };
type Node = MemoryRecord & { first: number; last: number; left?: string; right?: string; callIds: string[] };
type Snapshot = {
  format: 1; plugin: MemoryMode; version: string; settings: Settings;
  observations: Observation[]; nodes: Node[]; lastOrder: number | null;
};

function settings(options: Options): Settings {
  for (const key of Object.keys(options)) {
    if (!['blockSize', 'maxRecordChars'].includes(key)) throw new Error(`Unknown memory option: ${key}`);
  }
  const result = { blockSize: options.blockSize ?? 16, maxRecordChars: options.maxRecordChars ?? 1200 };
  for (const [name, value] of Object.entries(result)) {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
      throw new Error(`${name} must be a positive safe integer`);
    }
  }
  return result as Settings;
}

function asRecord(node: Node): MemoryRecord {
  const { id, text, sourceIds, from, to, kind } = node;
  return structuredClone({ id, text, sourceIds, from, to, kind });
}

/** The source/node archive supports training replay; view() exposes only online memory. */
export class BlockMemory implements MemoryPlugin {
  readonly version = '1';
  private readonly settings: Settings;
  private observations: Observation[] = [];
  private nodes = new Map<string, Node>();
  private lastOrder: number | null = null;

  constructor(readonly id: MemoryMode, options: Options = {}) {
    this.settings = settings(options);
  }

  private nodeId(first: number, last: number): string { return `${this.id}:${first}-${last}`; }

  private raw(sources: Observation[], id: string, kind: string): MemoryRecord {
    return {
      id, kind, text: sources.map(s => `${s.speaker}: ${s.text}`).join('\n'),
      sourceIds: sources.map(s => s.id), from: sources[0]!.order, to: sources.at(-1)!.order,
    };
  }

  private checkText(value: unknown): string {
    if (typeof value !== 'string' || Array.from(value).length > this.settings.maxRecordChars) {
      throw new Error(`Memory output text must be a string of at most ${this.settings.maxRecordChars} characters`);
    }
    return value;
  }

  private request(node: Node, sources: Observation[] | undefined, children: Node[] | undefined): GenerateArgs {
    const role = children ? 'merger' : 'writer';
    const records = children?.map(asRecord) ?? [];
    return {
      role, key: `memory:${this.id}:${children ? 'merge' : 'leaf'}:${node.first}-${node.last}`, at: node.to,
      schema: { type: 'object', properties: { text: { type: 'string', maxLength: this.settings.maxRecordChars } }, required: ['text'], additionalProperties: false },
      input: {
        task: children ? 'merge-memory' : 'write-memory',
        // Full transitive provenance remains in trace/tool context, not in every summary prompt.
        ...(children ? { children: records.map(({ id, text, from, to, kind }) => ({ id, text, from, to, kind })) } : { sources: structuredClone(sources) }),
        interval: { from: node.from, to: node.to }, maxRecordChars: this.settings.maxRecordChars,
      },
      records,
    };
  }

  /** Reconstruct exactly the source-time model/tool context; no future target enters this request. */
  requestForNode(nodeId: string): GenerateArgs {
    if (this.id !== 'tree' && this.id !== 'independent') throw new Error('This memory mode has no generated nodes');
    const node = this.nodes.get(nodeId);
    if (!node) throw new Error(`Unknown memory node: ${nodeId}`);
    const children = node.left ? [this.nodes.get(node.left)!, this.nodes.get(node.right!)!] : undefined;
    const sources = children ? undefined : this.observations.filter(source => node.sourceIds.includes(source.id));
    return structuredClone(this.request(node, sources, children));
  }

  private async generate(node: Node, sources: Observation[] | undefined, children: Node[] | undefined, runtime: Runtime): Promise<Node> {
    const result = await runtime.generate(this.request(node, sources, children));
    const value = result.value as { text?: unknown } | null;
    const generated = { ...node, text: this.checkText(value?.text), callIds: [...result.callIds] };
    await runtime.emit('memory.node', node.to, structuredClone(generated));
    return generated;
  }

  /** Observe only a completed source utterance, after every target within it was predicted. */
  async observe(observation: Observation, runtime: Runtime): Promise<void> {
    if (!Number.isFinite(observation.order) || (this.lastOrder !== null && observation.order <= this.lastOrder)) {
      throw new Error('Memory observations must have strictly increasing finite order');
    }
    if (!observation.id || this.observations.some(o => o.id === observation.id)) throw new Error('Duplicate or empty observation id');
    if (this.id === 'none') { this.lastOrder = observation.order; return; }
    const { id, order, speaker, text, season, episode, scene } = observation;
    const source: Observation = { id, order, speaker, text, ...(season === undefined ? {} : { season }), ...(episode === undefined ? {} : { episode }), ...(scene === undefined ? {} : { scene }) };
    const observations = [...this.observations, source];
    const nodes = new Map(this.nodes);
    const { blockSize } = this.settings;
    if (observations.length % blockSize === 0) {
      const index = observations.length / blockSize;
      const sources = observations.slice(-blockSize);
      let node: Node = {
        ...this.raw(sources, this.nodeId(index, index), this.id === 'raw' ? 'raw' : 'leaf'),
        first: index, last: index, callIds: [],
      };
      if (this.id !== 'raw') node = await this.generate(node, sources, undefined, runtime);
      nodes.set(node.id, node);
      if (this.id === 'tree') {
        let width = 1;
        while (index % (width * 2) === 0) {
          const left = nodes.get(this.nodeId(index - width * 2 + 1, index - width))!;
          const parent: Node = {
            id: this.nodeId(left.first, index), kind: 'merge', text: '',
            sourceIds: [...left.sourceIds, ...node.sourceIds], from: left.from, to: node.to,
            first: left.first, last: index, left: left.id, right: node.id, callIds: [],
          };
          node = await this.generate(parent, undefined, [left, node], runtime);
          nodes.set(node.id, node);
          width *= 2;
        }
      }
    }
    // Commit only after all model/tool calls succeed.
    this.observations = observations;
    this.nodes = nodes;
    this.lastOrder = observation.order;
  }

  view(): MemoryRecord[] { return this.viewAt(Infinity); }

  /** Strictly earlier than targetOrder: future summaries cannot leak into a past target. */
  viewAt(targetOrder: number): MemoryRecord[] {
    if (Number.isNaN(targetOrder)) throw new Error('targetOrder must be a number');
    if (this.id === 'none') return [];
    const sources = this.observations.filter(o => o.order < targetOrder);
    const complete = Math.floor(sources.length / this.settings.blockSize);
    const result: MemoryRecord[] = [];
    for (let first = 1; first <= complete;) {
      const width = this.id === 'tree' ? 2 ** Math.floor(Math.log2(complete - first + 1)) : 1;
      const node = this.nodes.get(this.nodeId(first, first + width - 1));
      if (!node) throw new Error(`Missing memory node for prefix ${first}-${first + width - 1}`);
      result.push(asRecord(node));
      first += width;
    }
    const pending = sources.slice(complete * this.settings.blockSize);
    if (pending.length) result.push(this.raw(pending, `pending:${pending[0]!.id}`, 'pending'));
    return result;
  }

  snapshot(): Snapshot {
    return structuredClone({
      format: 1, plugin: this.id, version: this.version, settings: this.settings,
      observations: this.observations, nodes: [...this.nodes.values()], lastOrder: this.lastOrder,
    });
  }

  restore(value: unknown): void {
    const data = structuredClone(value) as Snapshot;
    if (!data || data.format !== 1 || data.plugin !== this.id || data.version !== this.version ||
      JSON.stringify(data.settings) !== JSON.stringify(this.settings)) throw new Error('Incompatible memory snapshot version or options');
    if (!Array.isArray(data.observations) || !Array.isArray(data.nodes) ||
      !(data.lastOrder === null || Number.isFinite(data.lastOrder))) throw new Error('Invalid memory snapshot');
    const ids = new Set<string>();
    let last = -Infinity;
    for (const source of data.observations) {
      if (!source.id || ids.has(source.id) || !Number.isFinite(source.order) || source.order <= last) throw new Error('Invalid snapshot observations');
      ids.add(source.id); last = source.order;
    }
    if (data.observations.length && data.lastOrder !== last) throw new Error('Snapshot cursor does not match observations');
    const nodes = new Map(data.nodes.map(node => [node.id, node]));
    if (nodes.size !== data.nodes.length) throw new Error('Duplicate snapshot nodes');
    for (const node of nodes.values()) {
      if (node.id !== this.nodeId(node.first, node.last) || !node.sourceIds.every(id => ids.has(id)) ||
        (node.left && !nodes.has(node.left)) || (node.right && !nodes.has(node.right))) throw new Error('Invalid snapshot node dependencies');
    }
    const previous = { observations: this.observations, nodes: this.nodes, lastOrder: this.lastOrder };
    this.observations = data.observations; this.nodes = nodes; this.lastOrder = data.lastOrder;
    try { this.view(); } catch (error) { Object.assign(this, previous); throw error; }
  }

  /** Candidate text must be generated externally using the original source-only input. */
  async replaceNode(nodeId: string, text: string, runtime: Runtime): Promise<BlockMemory> {
    if (this.id !== 'tree') throw new Error('Path recomputation requires tree memory');
    const source = this.nodes.get(nodeId);
    if (!source) throw new Error(`Unknown memory node: ${nodeId}`);
    const branch = new BlockMemory(this.id, this.settings);
    branch.restore(this.snapshot());
    const replacement = { ...branch.nodes.get(nodeId)!, text: this.checkText(text), callIds: [] };
    branch.nodes.set(nodeId, replacement);
    await runtime.emit('memory.replace', source.to, { nodeId, text, sourceIds: [...source.sourceIds] });
    const ancestors = [...branch.nodes.values()]
      .filter(n => n.first <= source.first && n.last >= source.last && n.id !== nodeId)
      .sort((a, b) => (a.last - a.first) - (b.last - b.first));
    for (const node of ancestors) {
      const children = [branch.nodes.get(node.left!)!, branch.nodes.get(node.right!)!];
      branch.nodes.set(node.id, await branch.generate(node, undefined, children, runtime));
    }
    return branch;
  }
}

export function registerMemory(registry: Registry): void {
  for (const mode of ['none', 'raw', 'independent', 'tree'] as const) {
    registry.register('memory', mode, options => new BlockMemory(mode, options));
  }
}
