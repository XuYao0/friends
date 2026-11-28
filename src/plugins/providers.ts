import type { Registry } from '../core/registry.js';
import type { Emotion, JsonSchema, Message, ModelProvider, ModelRequest, ModelResponse, Options, ToolCall, Usage } from '../core/types.js';

type ObjectValue = Record<string, any>;
const object = (value: unknown): ObjectValue => value !== null && typeof value === 'object' && !Array.isArray(value) ? value : {};
const positive = (value: unknown, fallback: number): number => {
  const result = value ?? fallback;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) throw new Error('Provider numeric options must be positive integers');
  return result;
};

/** Deterministic wiring fixture only: these keyword rules are not an ERC baseline. */
class MockProvider implements ModelProvider {
  id = 'mock'; version = '1';
  async complete(request: ModelRequest, signal?: AbortSignal): Promise<ModelResponse> {
    signal?.throwIfAborted();
    const input = object(JSON.parse(request.messages.find(m => m.role === 'user')?.content ?? '{}'));
    const texts: string[] = [], sources = new Set<string>();
    const collect = (value: unknown): void => {
      if (Array.isArray(value)) { value.forEach(collect); return; }
      const row = object(value);
      if (typeof row.text === 'string') texts.push(row.text);
      if (Array.isArray(row.sourceIds)) row.sourceIds.forEach((id: unknown) => typeof id === 'string' && sources.add(id));
      else if (typeof row.id === 'string' && typeof row.text === 'string') sources.add(row.id);
      Object.values(row).filter(v => v && typeof v === 'object').forEach(collect);
    };
    collect(input);
    const target = String(object(input.target).text ?? input.text ?? texts.at(-1) ?? '').toLowerCase();
    const rules: [Emotion, RegExp][] = [
      ['anger', /\b(angry|hate|furious|shut up)\b/], ['joy', /\b(happy|wonderful|delighted|great|love)\b/],
      ['sadness', /\b(sad|cry|miss|lonely)\b/], ['fear', /\b(scared|afraid|terrified)\b/],
      ['disgust', /\b(disgusting|gross|yuck)\b/], ['surprise', /\b(wow|surprised|unbelievable)\b/],
    ];
    const emotion = rules.find(([, re]) => re.test(target))?.[0] ?? 'neutral';
    const summary = [...new Set(texts)].join(' | ').slice(0, typeof input.maxRecordChars === 'number' ? input.maxRecordChars : 1000) || 'No observable text supplied.';
    const build = (schema: JsonSchema, key = ''): unknown => {
      if (key === 'emotion') return emotion;
      if (Array.isArray(schema.enum)) return schema.enum[0];
      if (schema.type === 'object') return Object.fromEntries(Object.entries(object(schema.properties)).map(([k, v]) => [k, build(object(v), k)]));
      if (schema.type === 'array') return key === 'evidenceIds'
        ? (Array.isArray(input.evidence) ? input.evidence.map(r => object(r).id).filter(id => typeof id === 'string') : [])
        : /source/i.test(key) ? [...sources] : [];
      if (schema.type === 'number' || schema.type === 'integer') return 0;
      if (schema.type === 'boolean') return false;
      return key === 'reason' ? 'Mock keyword rule; smoke test only.' : summary.slice(0, typeof schema.maxLength === 'number' ? schema.maxLength : summary.length);
    };
    let value = build(request.outputSchema);
    if (input.task === 'update-memory') {
      const source = object(input.source), mode = input.mode === 'cards' ? 'cards' : 'generic';
      const kind = mode === 'cards' ? 'event' : 'generic', id = `${mode}:${kind}:${String(source.id)}`;
      const cards = Array.isArray(input.cards) ? input.cards.map(object) : [];
      const actions: ObjectValue[] = [];
      if (!cards.some(card => card.id === id) && cards.length >= Number(input.maxCards)) {
        const oldest = cards[0]!;
        actions.push({ op: 'delete', id: oldest.id, kind: oldest.kind, text: '', sourceIds: [] });
      }
      actions.push({ op: 'upsert', id, kind, text: String(source.text ?? '').slice(0, Number(input.maxRecordChars ?? 1200)), sourceIds: [source.id] });
      value = { actions };
    }
    const text = JSON.stringify(value);
    return { text, model: 'mock-keywords-smoke-only', usage: {
      inputTokens: Math.ceil((request.system.length + JSON.stringify(request.messages).length) / 4), outputTokens: Math.ceil(text.length / 4),
    }, raw: { mock: true, usageEstimated: true } };
  }
}

function toolCall(id: unknown, name: unknown, args: unknown): ToolCall {
  if (typeof id !== 'string' || !id || typeof name !== 'string' || !name || typeof args !== 'string') throw new Error('Malformed provider tool call');
  let parsed: unknown;
  try { parsed = JSON.parse(args); } catch { throw new Error('Provider tool arguments are not valid JSON'); }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Provider tool arguments must be a JSON object');
  return { id, name, arguments: parsed };
}

function chatMessage(message: Message): ObjectValue {
  if (message.role === 'tool') {
    if (!message.toolCallId) throw new Error('Tool result requires toolCallId');
    return { role: 'tool', content: message.content, tool_call_id: message.toolCallId };
  }
  return { role: message.role, content: message.content || null,
    ...(message.toolCalls?.length ? { tool_calls: message.toolCalls.map(t => ({ id: t.id, type: 'function', function: { name: t.name, arguments: JSON.stringify(t.arguments) } })) } : {}),
    ...(typeof object(message.providerData).reasoning_content === 'string' ? { reasoning_content: object(message.providerData).reasoning_content } : {}),
  };
}

function responsesMessages(messages: Message[]): unknown[] {
  return messages.flatMap((message): unknown[] => {
    if (message.role === 'tool') {
      if (!message.toolCallId) throw new Error('Tool result requires toolCallId');
      return [{ type: 'function_call_output', call_id: message.toolCallId, output: message.content }];
    }
    // Preserve every native item, including encrypted reasoning and function-call IDs.
    const items = object(message.providerData).output;
    if (message.role === 'assistant' && Array.isArray(items)) return structuredClone(items);
    if (message.toolCalls?.length) throw new Error('Responses tool continuation requires original providerData.output');
    return [{ role: message.role, content: message.content }];
  });
}

/** A failed answer can still have billable usage. The runtime must account for it. */
export class ProviderResponseError extends Error {
  readonly name = 'ProviderResponseError';
  readonly costKnown = true;
  constructor(message: string, readonly usage: Usage, readonly model: string, readonly raw: unknown) { super(message); }
}

/** Protocol conversion inspired by local Pi/Hermes; no upstream source is copied. */
class HttpProvider implements ModelProvider {
  version = '1';
  readonly id: string;
  private readonly endpoint: string;
  private readonly timeoutMs: number;
  private readonly maxOutputTokens: number;
  constructor(private readonly options: Options, private readonly responses: boolean) {
    this.id = responses ? 'openai-responses' : 'openai-compatible';
    if (['apiKey', 'api_key', 'headers', 'authorization'].some(k => k in options)) throw new Error('Use apiKeyEnv; credentials and custom headers must not be stored in configuration');
    if (typeof options.model !== 'string' || !options.model.trim()) throw new Error('Provider requires an explicit model');
    const url = new URL(String(options.baseUrl ?? 'https://api.openai.com/v1'));
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw new Error('baseUrl must be an HTTP(S) endpoint without credentials, query, or fragment');
    this.endpoint = url.href.replace(/\/$/, '') + (responses ? '/responses' : '/chat/completions');
    this.timeoutMs = positive(options.timeoutMs, 120_000);
    this.maxOutputTokens = positive(options.maxOutputTokens, 2048);
    if (options.outputFormat !== undefined && !['json_schema', 'json_object'].includes(String(options.outputFormat))) throw new Error('outputFormat must be json_schema or json_object');
    if (options.maxTokenField !== undefined && !['max_tokens', 'max_completion_tokens'].includes(String(options.maxTokenField))) throw new Error('Invalid maxTokenField');
  }
  async complete(request: ModelRequest, signal?: AbortSignal): Promise<ModelResponse> {
    const keyName = String(this.options.apiKeyEnv ?? 'OPENAI_API_KEY');
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(keyName)) throw new Error('apiKeyEnv must name an environment variable');
    const key = process.env[keyName];
    if (!key) throw new Error(`Missing API key environment variable: ${keyName}`);
    const schema = { name: 'experiment_output', schema: request.outputSchema, strict: true };
    const jsonMode = this.options.outputFormat === 'json_object';
    const tools = request.tools.map(t => ({ type: 'function', ...(this.responses ? { ...t, strict: false } : { function: t }) }));
    const body: ObjectValue = this.responses ? {
      model: this.options.model, instructions: request.system, input: responsesMessages(request.messages), store: false,
      max_output_tokens: this.maxOutputTokens, text: { format: jsonMode ? { type: 'json_object' } : { type: 'json_schema', ...schema } },
      ...(this.options.reasoningEffort ? { reasoning: { effort: this.options.reasoningEffort } } : {}),
    } : {
      model: this.options.model, messages: [{ role: 'system', content: request.system }, ...request.messages.map(chatMessage)],
      [String(this.options.maxTokenField ?? 'max_completion_tokens')]: this.maxOutputTokens,
      response_format: jsonMode ? { type: 'json_object' } : { type: 'json_schema', json_schema: schema },
      ...(this.options.reasoningEffort ? { reasoning_effort: this.options.reasoningEffort } : {}),
      ...(this.options.logprobs === true ? { logprobs: true } : {}),
    };
    if (tools.length) body.tools = tools;
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
    let raw: ObjectValue;
    try {
      const response = await fetch(this.endpoint, { method: 'POST', headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` }, body: JSON.stringify(body), signal: combined });
      if (!response.ok) throw new Error(`Provider HTTP ${response.status}`);
      raw = object(await response.json());
    } catch (error) {
      if (combined.aborted) throw new Error(timeout.aborted ? 'Provider request timed out' : 'Provider request aborted');
      if (error instanceof Error && /^Provider HTTP \d+$/.test(error.message)) throw error;
      throw new Error('Provider network or response JSON failure'); // Do not echo endpoint, credentials or response body.
    }
    const reported = object(raw.usage), input = this.responses ? reported.input_tokens : reported.prompt_tokens, out = this.responses ? reported.output_tokens : reported.completion_tokens;
    if (![input, out].every(n => Number.isSafeInteger(n) && n >= 0)) throw new Error('Provider response omitted valid token usage');
    const cached = this.responses ? object(reported.input_tokens_details).cached_tokens : object(reported.prompt_tokens_details).cached_tokens ?? reported.prompt_cache_hit_tokens;
    const usage: Usage = { inputTokens: input, outputTokens: out };
    const model = typeof raw.model === 'string' && raw.model ? raw.model : 'unknown-provider-model';
    try {
      if (cached !== undefined) {
        if (!Number.isSafeInteger(cached) || cached < 0 || cached > input) throw new Error('Provider returned invalid cached token usage');
        usage.cachedInputTokens = cached;
      }
      if (typeof raw.model !== 'string' || !raw.model) throw new Error('Provider response omitted model identity');
      const choice = object(Array.isArray(raw.choices) ? raw.choices[0] : undefined), message = object(choice.message);
      const output: ObjectValue[] = Array.isArray(raw.output) ? raw.output.map(object) : [];
      if (this.responses ? raw.status !== 'completed' : !['stop', 'tool_calls'].includes(choice.finish_reason)) throw new Error('Provider response is incomplete, refused, or failed');
      if (message.refusal || output.some(item => item.type === 'message' && Array.isArray(item.content) && item.content.some((c: ObjectValue) => c.type === 'refusal'))) throw new Error('Provider refused the request');
      const calls = this.responses ? output.filter(i => i.type === 'function_call').map(i => toolCall(i.call_id, i.name, i.arguments))
        : (Array.isArray(message.tool_calls) ? message.tool_calls : []).map((t: ObjectValue) => toolCall(t.id, object(t.function).name, object(t.function).arguments));
      const text = this.responses ? output.filter(i => i.type === 'message').flatMap(i => Array.isArray(i.content) ? i.content : []).filter(c => c.type === 'output_text').map(c => c.text).join('')
        : (typeof message.content === 'string' ? message.content : '');
      if (!text.trim() && !calls.length) throw new Error('Provider returned an empty result');
      return { text, ...(calls.length ? { toolCalls: calls } : {}), model, raw, logprobs: choice.logprobs,
        providerData: this.responses ? { output } : { reasoning_content: message.reasoning_content }, usage };
    } catch (error) {
      throw new ProviderResponseError(error instanceof Error ? error.message : 'Provider returned an invalid result', usage, model, raw);
    }
  }
}

export function registerProviders(registry: Registry): void {
  registry.register('provider', 'mock', () => new MockProvider());
  registry.register('provider', 'openai-compatible', options => new HttpProvider(options, false));
  registry.register('provider', 'openai-responses', options => new HttpProvider(options, true));
}
