import AjvModule from 'ajv';
import { createHash } from 'node:crypto';
import type { EventSink, ExperimentConfig, GenerateArgs, Generation, Message, ModelProvider, PromptPlugin, Runtime, Tool, Usage } from './types.js';
import type { Registry } from './registry.js';

// Ajv's ESM interop differs from its published declarations in NodeNext.
const Ajv = AjvModule.default;
const validator = new Ajv({ allErrors: true, strict: false });
export function validate(schema: Record<string, unknown>, value: unknown): void {
  const check = validator.compile(schema);
  if (!check(value)) throw new Error(`Invalid structured value: ${validator.errorsText(check.errors)}`);
}
export function hash(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

/** Logs the actual model/tool exchange; no gold labels are part of this object. */
export class AgentRuntime implements Runtime {
  private providers = new Map<string, ModelProvider>();
  private tools: Tool[];
  private prompt: PromptPlugin;
  seq = 0;
  calls = 0;
  unknownCostFailures = 0;
  usage: Usage = { inputTokens: 0, outputTokens: 0, cachedInputTokens: 0 };
  constructor(private config: ExperimentConfig, registry: Registry, private sink: EventSink) {
    for (const [name, policy] of Object.entries(config.policies)) {
      this.providers.set(name, registry.create('provider', policy.provider, policy.options));
    }
    this.tools = (config.tools ?? []).map(name => registry.getTool(name));
    this.prompt = registry.create('prompt', config.prompt.plugin, config.prompt.options);
  }
  async emit(type: string, at: number, data: unknown): Promise<void> {
    await this.sink.append({ seq: ++this.seq, type, at, data: structuredClone(data) });
  }
  private addUsage(usage: Usage): void {
    if (![usage.inputTokens, usage.outputTokens, usage.cachedInputTokens ?? 0].every(n => Number.isFinite(n) && n >= 0)) {
      throw new Error('Provider returned invalid usage');
    }
    this.usage.inputTokens += usage.inputTokens;
    this.usage.outputTokens += usage.outputTokens;
    this.usage.cachedInputTokens = (this.usage.cachedInputTokens ?? 0) + (usage.cachedInputTokens ?? 0);
  }
  async generate(args: GenerateArgs): Promise<Generation> {
    const policyName = this.config.roles[args.role];
    const policy = this.config.policies[policyName]!;
    const provider = this.providers.get(policyName)!;
    const tools = this.tools.filter(t => t.roles.includes(args.role));
    const messages: Message[] = [{ role: 'user', content: JSON.stringify(args.input) }];
    const callIds: string[] = [];
    for (let round = 0; round <= this.config.budget.maxToolRounds; round++) {
      if (this.calls >= this.config.budget.maxCalls || this.usage.inputTokens + this.usage.outputTokens >= this.config.budget.maxTokens) {
        throw new Error('Experiment model budget exhausted');
      }
      const callId = `call-${++this.calls}`;
      callIds.push(callId);
      const request = {
        role: args.role, system: this.prompt.system(args.role), messages: structuredClone(messages),
        outputSchema: args.schema,
        tools: tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
        randomKey: `${this.config.seed}:${args.key}:${round}`,
      };
      await this.emit('model.request', args.at, {
        callId, policy: policyName, policyVersion: policy.version,
        ...(args.target ? { targetId: args.target.id } : {}),
        provider: provider.id, providerVersion: provider.version,
        trainable: this.config.trainableRoles.includes(args.role), request,
      });
      const started = performance.now();
      let response;
      try { response = await provider.complete(request); }
      catch (error) {
        const failed = error as { usage?: Usage; raw?: unknown; model?: string };
        if (failed?.usage) this.addUsage(failed.usage);
        else this.unknownCostFailures++;
        await this.emit('model.error', args.at, { callId, message: String(error),
          usage: failed?.usage ?? null, model: failed?.model, raw: failed?.raw,
          costKnown: Boolean(failed?.usage), elapsedMs: performance.now() - started });
        throw error;
      }
      this.addUsage(response.usage);
      await this.emit('model.response', args.at, { callId, response, elapsedMs: performance.now() - started });
      if (response.toolCalls?.length) {
        if (round === this.config.budget.maxToolRounds) throw new Error('Tool round limit reached');
        messages.push({ role: 'assistant', content: response.text, toolCalls: response.toolCalls, providerData: response.providerData });
        for (const call of response.toolCalls) {
          await this.emit('tool.call', args.at, { callId, call });
          let result: unknown;
          try {
            const tool = tools.find(t => t.name === call.name);
            if (!tool) throw new Error(`Tool is unavailable for ${args.role}: ${call.name}`);
            validate(tool.parameters, call.arguments);
            result = await tool.execute(structuredClone(call.arguments), {
              role: args.role, at: args.at, records: structuredClone(args.records ?? []),
              ...(args.target ? { target: structuredClone(args.target) } : {}),
            });
            await this.emit('tool.result', args.at, { callId, toolCallId: call.id, ok: true, result });
          } catch (error) {
            result = { error: String(error) };
            await this.emit('tool.result', args.at, { callId, toolCallId: call.id, ok: false, result });
          }
          messages.push({ role: 'tool', content: JSON.stringify(result), toolCallId: call.id });
        }
        continue;
      }
      let value: unknown;
      try { value = JSON.parse(response.text); validate(args.schema, value); }
      catch (error) {
        await this.emit('model.invalid', args.at, { callId, message: String(error) });
        throw error;
      }
      await this.emit('generation.completed', args.at, { callIds, role: args.role, key: args.key });
      return { value, callIds };
    }
    throw new Error('Unreachable model loop state');
  }
}
