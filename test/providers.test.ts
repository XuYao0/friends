import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { Registry } from '../src/core/registry.js';
import { ProviderResponseError, registerProviders } from '../src/plugins/providers.js';
import type { ModelRequest, Options } from '../src/core/types.js';

const schema = { type: 'object', properties: { text: { type: 'string' } }, required: ['text'], additionalProperties: false };
const request = (input: unknown, extra: Partial<ModelRequest> = {}): ModelRequest => ({
  role: 'writer', system: 'Stable instruction: return JSON.', messages: [{ role: 'user', content: JSON.stringify(input) }],
  outputSchema: schema, tools: [], randomKey: 'fixture', ...extra,
});
function provider(name = 'mock', options: Options = {}) {
  const registry = new Registry(); registerProviders(registry);
  return registry.create('provider', name, options);
}
function api(t: TestContext, name = 'openai-compatible', options: Options = {}) {
  const env = 'FRIENDS_PROVIDER_TEST_KEY', previous = process.env[env];
  process.env[env] = 'fixture-secret-never-log';
  t.after(() => { if (previous === undefined) delete process.env[env]; else process.env[env] = previous; });
  return provider(name, { model: 'fixture-model', apiKeyEnv: env, ...options });
}
const chat = (message: unknown, finish = 'stop'): unknown => ({ model: 'actual-model-version', choices: [{ message, finish_reason: finish, logprobs: { content: [] } }],
  usage: { prompt_tokens: 42, completion_tokens: 7, prompt_tokens_details: { cached_tokens: 32 } } });
const response = (output: unknown[]): unknown => ({ model: 'actual-responses-model', status: 'completed', output,
  usage: { input_tokens: 60, output_tokens: 9, input_tokens_details: { cached_tokens: 40 } } });

test('mock reads writer sources and merger children instead of returning a canned summary', async () => {
  const model = provider();
  const first = await model.complete(request({ sources: [{ id: 'u1', text: 'Rachel lost her job.' }] }));
  assert.deepEqual(JSON.parse(first.text), { text: 'Rachel lost her job.' });
  const merged = await model.complete(request({ children: [{ text: 'Rachel lost her job.' }, { text: 'Monica offers help.' }], maxRecordChars: 30 }, { role: 'merger' }));
  assert.match(JSON.parse(merged.text).text, /^Rachel lost her job\. \| Monica/);
  assert.ok(JSON.parse(merged.text).text.length <= 30);
  assert.deepEqual(first.raw, { mock: true, usageEstimated: true });
});

test('mock reader uses target and marks its answer as smoke-only', async () => {
  const result = await provider().complete(request({ target: { id: 'target', text: 'I am furious!' }, evidence: [{ id: 'memory-1', sourceIds: ['source-1'], text: 'Cause' }] }, { role: 'reader', outputSchema: {
    type: 'object', properties: { emotion: { type: 'string' }, reason: { type: 'string' }, evidenceIds: { type: 'array' } },
  } }));
  assert.equal(JSON.parse(result.text).emotion, 'anger');
  assert.match(JSON.parse(result.text).reason, /smoke test only/);
  assert.deepEqual(JSON.parse(result.text).evidenceIds, ['memory-1']);
});

test('mock card updates use current source and delete an old record when full', async () => {
  const result = await provider().complete(request({ task: 'update-memory', mode: 'cards',
    source: { id: 'u2', text: 'Ross waits for news.' }, cards: [{ id: 'old', kind: 'event', text: 'Old event' }], maxCards: 1, maxRecordChars: 100,
  }));
  assert.deepEqual(JSON.parse(result.text).actions, [
    { op: 'delete', id: 'old', kind: 'event', text: '', sourceIds: [] },
    { op: 'upsert', id: 'cards:event:u2', kind: 'event', text: 'Ross waits for news.', sourceIds: ['u2'] },
  ]);
});

test('Chat Completions converts a tool exchange and retains actual model, usage, and logprobs', async t => {
  const model = api(t, 'openai-compatible', { baseUrl: 'https://example.invalid/v1/', reasoningEffort: 'low', maxOutputTokens: 321 });
  const sent: Record<string, any>[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, 'https://example.invalid/v1/chat/completions');
    sent.push(JSON.parse(String(init.body)));
    return Response.json(sent.length === 1 ? chat({ content: null, reasoning_content: 'retained reasoning', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'lookup', arguments: '{"query":"Rachel"}' } }] }, 'tool_calls') : chat({ content: '{"text":"done"}' }));
  });
  const initial = request({ text: 'hello' }, { tools: [{ name: 'lookup', description: 'Search prior memory', parameters: { type: 'object' } }] });
  const first = await model.complete(initial);
  assert.deepEqual(first.toolCalls, [{ id: 'call-1', name: 'lookup', arguments: { query: 'Rachel' } }]);
  const final = await model.complete({ ...initial, messages: [...initial.messages,
    { role: 'assistant', content: first.text, toolCalls: first.toolCalls, providerData: first.providerData },
    { role: 'tool', content: '{"found":true}', toolCallId: 'call-1' },
  ] });
  assert.equal(sent[0]!.messages[0].content, initial.system);
  assert.equal(sent[0]!.reasoning_effort, 'low'); assert.equal(sent[0]!.max_completion_tokens, 321);
  assert.deepEqual(sent[0]!.response_format.json_schema.schema, schema);
  assert.equal(sent[1]!.messages[2].reasoning_content, 'retained reasoning');
  assert.equal(sent[1]!.messages[3].tool_call_id, 'call-1');
  assert.equal(final.model, 'actual-model-version');
  assert.deepEqual(final.usage, { inputTokens: 42, outputTokens: 7, cachedInputTokens: 32 });
  assert.deepEqual(final.logprobs, { content: [] });
});

test('Responses replays encrypted reasoning and native call items on the next request', async t => {
  const model = api(t, 'openai-responses', { reasoningEffort: 'low' });
  const sent: Record<string, any>[] = [];
  const originalItems = [{ type: 'reasoning', id: 'rs1', encrypted_content: 'opaque-blob', summary: [] },
    { type: 'function_call', id: 'fc1', call_id: 'call1', name: 'lookup', arguments: '{}' }];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, 'https://api.openai.com/v1/responses');
    sent.push(JSON.parse(String(init.body)));
    return Response.json(response(sent.length === 1 ? originalItems : [{ type: 'message', content: [{ type: 'output_text', text: '{"text":"ok"}' }] }]));
  });
  const initial = request({ text: 'hello' }, { tools: [{ name: 'lookup', description: 'read', parameters: { type: 'object' } }] });
  const first = await model.complete(initial);
  const final = await model.complete({ ...initial, messages: [...initial.messages,
    { role: 'assistant', content: first.text, toolCalls: first.toolCalls, providerData: first.providerData },
    { role: 'tool', content: 'actual result', toolCallId: 'call1' },
  ] });
  assert.deepEqual(sent[1]!.input.slice(1, 3), originalItems);
  assert.deepEqual(sent[1]!.input[3], { type: 'function_call_output', call_id: 'call1', output: 'actual result' });
  assert.deepEqual(sent[0]!.reasoning, { effort: 'low' });
  assert.equal(sent[0]!.store, false); assert.equal(sent[0]!.text.format.type, 'json_schema');
  assert.equal(sent[0]!.tools[0].name, 'lookup');
  assert.equal(final.text, '{"text":"ok"}'); assert.equal(final.usage.cachedInputTokens, 40);
});

test('invalid tool arguments, empty outputs, and truncated responses are rejected', async t => {
  const model = api(t);
  const cases: [unknown, RegExp][] = [
    [chat({ content: null }), /empty result/],
    [chat({ content: '{"text":"cut' }, 'length'), /incomplete/],
    [chat({ tool_calls: [{ id: 'c', function: { name: 'lookup', arguments: '{bad}' } }] }, 'tool_calls'), /not valid JSON/],
    [chat({ tool_calls: [{ id: 'c', function: { name: 'lookup', arguments: '[]' } }] }, 'tool_calls'), /JSON object/],
    [chat({ refusal: 'cannot comply', content: '' }), /refused/],
  ];
  for (const [value, pattern] of cases) {
    const mock = t.mock.method(globalThis, 'fetch', async () => Response.json(value));
    await assert.rejects(model.complete(request({})), pattern);
    mock.mock.restore();
  }
});

test('HTTP failures do not echo credentials or provider error bodies', async t => {
  const model = api(t);
  t.mock.method(globalThis, 'fetch', async () => new Response('fixture-secret-never-log', { status: 401 }));
  await assert.rejects(model.complete(request({})), { message: 'Provider HTTP 401' });
  assert.throws(() => provider('openai-compatible', { model: 'x', apiKey: 'secret' }), /apiKeyEnv/);
  assert.throws(() => provider('openai-compatible', { model: 'x', baseUrl: 'https://secret@example.invalid' }), /without credentials/);
});

test('truncated answers retain known billable usage for runtime accounting', async t => {
  const model = api(t);
  const truncated = chat({ content: '{"text":"unfinished' }, 'length');
  t.mock.method(globalThis, 'fetch', async () => Response.json(truncated));
  await assert.rejects(model.complete(request({})), (error: unknown) => {
    assert.ok(error instanceof ProviderResponseError);
    assert.equal(error.costKnown, true);
    assert.deepEqual(error.usage, { inputTokens: 42, outputTokens: 7, cachedInputTokens: 32 });
    assert.equal(error.model, 'actual-model-version');
    assert.deepEqual(error.raw, truncated);
    return true;
  });
});

test('provider applies finite timeout and propagates caller cancellation', async t => {
  const model = api(t, 'openai-compatible', { timeoutMs: 10 });
  t.mock.method(globalThis, 'fetch', async (_url: string, init: RequestInit) => new Promise<Response>((resolve, reject) => {
    const timer = setTimeout(() => resolve(Response.json(chat({ content: '{}' }))), 500);
    const abort = () => { clearTimeout(timer); reject(new Error('private transport detail')); };
    if (init.signal?.aborted) abort(); else init.signal?.addEventListener('abort', abort, { once: true });
  }));
  await assert.rejects(model.complete(request({})), /timed out/);
  await assert.rejects(model.complete(request({}), AbortSignal.abort()), /aborted/);
});
