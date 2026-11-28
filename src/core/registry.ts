import type { DatasetPlugin, MemoryPlugin, ModelProvider, Options, PromptPlugin, ReaderPlugin, RetrievalPlugin, Tool } from './types.js';

type Factory<T> = (options: Options) => T;
type Kinds = { memory: MemoryPlugin; retrieval: RetrievalPlugin; reader: ReaderPlugin; prompt: PromptPlugin; provider: ModelProvider; data: DatasetPlugin };

/** Explicit registration makes every experimental component replaceable without changing the loop. */
export class Registry {
  private factories = new Map<string, Factory<unknown>>();
  private tools = new Map<string, Tool>();
  register<K extends keyof Kinds>(kind: K, name: string, factory: Factory<Kinds[K]>): void {
    const key = `${kind}:${name}`;
    if (this.factories.has(key)) throw new Error(`Duplicate plugin: ${key}`);
    this.factories.set(key, factory);
  }
  create<K extends keyof Kinds>(kind: K, name: string, options: Options = {}): Kinds[K] {
    const factory = this.factories.get(`${kind}:${name}`);
    if (!factory) throw new Error(`Unknown ${kind} plugin: ${name}`);
    return factory(structuredClone(options)) as Kinds[K];
  }
  registerTool(tool: Tool): void {
    if (this.tools.has(tool.name)) throw new Error(`Duplicate tool: ${tool.name}`);
    this.tools.set(tool.name, tool);
  }
  getTool(name: string): Tool {
    const tool = this.tools.get(name);
    if (!tool) throw new Error(`Unknown tool: ${name}`);
    return tool;
  }
  list(): string[] { return [...this.factories.keys(), ...[...this.tools.keys()].map(k => `tool:${k}`)].sort(); }
}
