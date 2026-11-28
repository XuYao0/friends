import { Registry } from '../core/registry.js';
import type { MemoryPlugin, MemoryRecord, Observation, Options, Runtime } from '../core/types.js';

type Mode = 'cards' | 'generic';
type Settings = { maxCards: number; maxRecordChars: number };
type Action = { op: 'upsert' | 'delete'; id: string; kind: string; text: string; sourceIds: string[] };
type Snapshot = { format: 1; plugin: Mode; version: string; settings: Settings; cards: MemoryRecord[]; sources: [string, number][]; lastOrder: number | null };

/** Free recursive cards are an A0 representation baseline, independent of the old Python design. */
export class CardMemory implements MemoryPlugin {
  readonly version = '1';
  private readonly settings: Settings;
  private cards = new Map<string, MemoryRecord>();
  private sources = new Map<string, number>();
  private lastOrder: number | null = null;

  constructor(readonly id: Mode, options: Options = {}) {
    for (const key of Object.keys(options)) if (!['maxCards', 'maxRecordChars'].includes(key)) throw new Error(`Unknown card option: ${key}`);
    const settings = { maxCards: options.maxCards ?? 64, maxRecordChars: options.maxRecordChars ?? 1200 };
    for (const [key, value] of Object.entries(settings)) {
      if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) throw new Error(`${key} must be a positive safe integer`);
    }
    this.settings = settings as Settings;
  }

  private validate(record: MemoryRecord, sources: Map<string, number>): void {
    const kinds = this.id === 'cards' ? ['character', 'event'] : ['generic'];
    if (typeof record.id !== 'string' || !record.id.trim() || record.id.length > 128 || !kinds.includes(record.kind)) throw new Error('Invalid card id or kind');
    if (typeof record.text !== 'string' || Array.from(record.text).length > this.settings.maxRecordChars) throw new Error('Card text exceeds maxRecordChars or is not text');
    if (!Array.isArray(record.sourceIds) || !record.sourceIds.length || new Set(record.sourceIds).size !== record.sourceIds.length ||
      record.sourceIds.some(id => typeof id !== 'string' || !sources.has(id))) throw new Error('Card contains missing, duplicate, or unknown sourceIds');
    const orders = record.sourceIds.map(id => sources.get(id)!);
    if (record.from !== Math.min(...orders) || record.to !== Math.max(...orders)) throw new Error('Card interval differs from real source orders');
  }

  async observe(observation: Observation, runtime: Runtime): Promise<void> {
    if (!Number.isFinite(observation.order) || (this.lastOrder !== null && observation.order <= this.lastOrder) ||
      !observation.id || this.sources.has(observation.id)) throw new Error('Card observations require unique ids and strictly increasing finite order');
    // Explicit projection also drops accidental evaluation-only fields supplied by a data adapter.
    const { id, order, speaker, text, season, episode, scene } = observation;
    const source = { id, order, speaker, text, ...(season === undefined ? {} : { season }), ...(episode === undefined ? {} : { episode }), ...(scene === undefined ? {} : { scene }) };
    const records = this.view();
    const visible = new Set([id, ...records.flatMap(card => card.sourceIds)]);
    const result = await runtime.generate({
      role: 'writer', key: `memory:${this.id}:update:${id}`, at: order, records,
      input: { task: 'update-memory', mode: this.id, source, cards: records, ...this.settings },
      schema: {
        type: 'object', properties: { actions: { type: 'array', items: {
          type: 'object', properties: {
            op: { type: 'string', enum: ['upsert', 'delete'] }, id: { type: 'string', minLength: 1, maxLength: 128 },
            kind: { type: 'string', enum: this.id === 'cards' ? ['character', 'event'] : ['generic'] },
            text: { type: 'string', maxLength: this.settings.maxRecordChars }, sourceIds: { type: 'array', items: { type: 'string' } },
          }, required: ['op', 'id', 'kind', 'text', 'sourceIds'], additionalProperties: false,
        } } }, required: ['actions'], additionalProperties: false,
      },
    });
    const actions = (result.value as { actions?: unknown } | null)?.actions;
    if (!Array.isArray(actions)) throw new Error('Card writer must return actions[]');
    const cards = new Map(this.cards); const sources = new Map(this.sources); sources.set(id, order);
    for (const action of actions as Action[]) {
      if (!action || !['upsert', 'delete'].includes(action.op)) throw new Error('Invalid card operation');
      if (action.op === 'delete') {
        if (!Array.isArray(action.sourceIds) || action.sourceIds.length || action.text !== '' || !cards.delete(action.id)) throw new Error('Delete requires an existing id and empty text/sourceIds');
      } else {
        if (!Array.isArray(action.sourceIds) || action.sourceIds.some(ref => !visible.has(ref))) throw new Error('Card refers to an unavailable source');
        const orders = action.sourceIds.map(ref => sources.get(ref)!);
        const card: MemoryRecord = { id: action.id, kind: action.kind, text: action.text, sourceIds: [...action.sourceIds], from: Math.min(...orders), to: Math.max(...orders) };
        this.validate(card, sources); cards.set(card.id, card);
      }
    }
    if (cards.size > this.settings.maxCards) throw new Error(`Card count exceeds maxCards=${this.settings.maxCards}; writer must explicitly delete cards`);
    await runtime.emit('memory.cards', order, { sourceId: id, actions: structuredClone(actions), callIds: [...result.callIds], count: cards.size });
    this.cards = cards; this.sources = sources; this.lastOrder = order;
  }

  view(): MemoryRecord[] { return structuredClone([...this.cards.values()]); }
  snapshot(): Snapshot { return structuredClone({ format: 1, plugin: this.id, version: this.version, settings: this.settings, cards: this.view(), sources: [...this.sources], lastOrder: this.lastOrder }); }
  restore(value: unknown): void {
    const data = structuredClone(value) as Snapshot;
    if (!data || data.format !== 1 || data.plugin !== this.id || data.version !== this.version ||
      JSON.stringify(data.settings) !== JSON.stringify(this.settings)) throw new Error('Incompatible card snapshot version or options');
    if (!Array.isArray(data.cards) || !Array.isArray(data.sources) || data.cards.length > this.settings.maxCards) throw new Error('Invalid card snapshot');
    const sources = new Map<string, number>(); let last = -Infinity;
    for (const [id, order] of data.sources) {
      if (typeof id !== 'string' || !id || sources.has(id) || !Number.isFinite(order) || order <= last) throw new Error('Invalid snapshot source order');
      sources.set(id, order); last = order;
    }
    if (data.lastOrder !== (sources.size ? last : null)) throw new Error('Invalid snapshot cursor');
    for (const card of data.cards) this.validate(card, sources);
    const cards = new Map(data.cards.map(card => [card.id, card]));
    if (cards.size !== data.cards.length) throw new Error('Duplicate snapshot cards');
    this.cards = cards; this.sources = sources; this.lastOrder = data.lastOrder;
  }
}

export function registerCards(registry: Registry): void {
  for (const id of ['cards', 'generic'] as const) registry.register('memory', id, options => new CardMemory(id, options));
}
