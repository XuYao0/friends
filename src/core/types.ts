export const EMOTIONS = ['neutral', 'joy', 'sadness', 'anger', 'surprise', 'fear', 'disgust'] as const;
export type Emotion = typeof EMOTIONS[number];
export type Role = 'writer' | 'merger' | 'reader';
export type JsonSchema = Record<string, unknown>;
export type Options = Record<string, unknown>;

/** order is a strictly increasing source position, independent of MELD row order. */
export interface Observation {
  id: string; order: number; speaker: string; text: string;
  season?: number; episode?: number; scene?: string;
}
/** start/end use Unicode code points, as in Python/SQLite exports, not UTF-16 units. */
export interface Target {
  id: string; observationId: string; start: number; end: number;
  speaker: string; text: string;
}
export interface Dataset {
  observations: Observation[]; targets: Target[];
  labels: Record<string, Emotion>; provenance: Options;
}
export interface MemoryRecord {
  id: string; text: string; sourceIds: string[];
  from: number; to: number; kind: string;
}
export interface Prediction { emotion: Emotion; reason: string; evidenceIds: string[] }
export interface Usage { inputTokens: number; outputTokens: number; cachedInputTokens?: number }
export interface ToolCall { id: string; name: string; arguments: unknown }
export interface Message {
  role: 'user' | 'assistant' | 'tool'; content: string;
  toolCalls?: ToolCall[]; toolCallId?: string;
  providerData?: unknown;
}
export interface ToolDefinition { name: string; description: string; parameters: JsonSchema }
export interface ModelRequest {
  role: Role; system: string; messages: Message[]; outputSchema: JsonSchema;
  tools: ToolDefinition[]; randomKey: string;
}
export interface ModelResponse {
  text: string; toolCalls?: ToolCall[]; usage: Usage;
  model: string; raw?: unknown; logprobs?: unknown;
  providerData?: unknown;
}
export interface ModelProvider {
  id: string; version: string;
  complete(request: ModelRequest, signal?: AbortSignal): Promise<ModelResponse>;
}
export interface PolicyConfig {
  provider: string; version: string; options?: Options;
}
export interface PluginSpec { plugin: string; options?: Options }
export interface ExperimentConfig {
  name: string;
  data: PluginSpec;
  memory: PluginSpec; retrieval: PluginSpec; reader: PluginSpec; prompt: PluginSpec;
  policies: Record<string, PolicyConfig>;
  roles: Record<Role, string>;
  trainableRoles: Role[];
  plugins?: string[];
  tools?: string[];
  localWindow: number;
  budget: { maxCalls: number; maxTokens: number; maxToolRounds: number; maxEvidenceChars: number };
  seed: number;
  output?: string;
  checkpointEvery?: number;
}
export interface TraceEvent {
  seq: number; type: string; at: number; data: unknown;
}
export interface EventSink { append(event: TraceEvent): Promise<void> }
export interface ToolContext {
  role: Role; at: number; records: readonly MemoryRecord[];
  target?: Target;
}
export interface Tool extends ToolDefinition {
  roles: Role[];
  execute(args: unknown, context: ToolContext): Promise<unknown>;
}
export interface GenerateArgs {
  role: Role; input: unknown; schema: JsonSchema; key: string; at: number;
  records?: readonly MemoryRecord[]; target?: Target;
}
export interface Generation { value: unknown; callIds: string[] }
/** Model runtime is the only route to a provider. Plugins never receive labels. */
export interface Runtime {
  generate(args: GenerateArgs): Promise<Generation>;
  emit(type: string, at: number, data: unknown): Promise<void>;
}
export interface MemoryPlugin {
  id: string; version: string;
  observe(observation: Observation, runtime: Runtime): Promise<void>;
  view(): MemoryRecord[];
  snapshot(): unknown;
  restore(snapshot: unknown): void;
}
export interface RetrievalPlugin {
  id: string; version: string;
  select(records: readonly MemoryRecord[], target: Target, maxChars: number): Promise<MemoryRecord[]>;
}
export interface ReadInput {
  target: Target; at: number; local: Observation[]; evidence: MemoryRecord[];
}
export interface ReaderPlugin {
  id: string; version: string;
  predict(input: ReadInput, runtime: Runtime): Promise<Prediction>;
}
export interface PromptPlugin { id: string; version: string; system(role: Role): string }
export interface DatasetPlugin { id: string; version: string; load(baseDir: string): Promise<Dataset> }

export interface ExperimentResult {
  target: Target; at: number; prediction: Prediction;
  gold?: Emotion; correct?: boolean; evidence: MemoryRecord[];
}
export interface RunCheckpoint {
  format: 1; fingerprint: string; nextIndex: number; eventSeq: number;
  memory: unknown; local: Observation[]; results: ExperimentResult[];
  usage: Usage; calls: number;
  unknownCostFailures?: number;
}
