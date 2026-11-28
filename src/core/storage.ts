import { appendFile, mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import type { EventSink, TraceEvent } from './types.js';

export class JsonlSink implements EventSink {
  constructor(readonly path: string) {}
  async append(event: TraceEvent): Promise<void> { await appendFile(this.path, JSON.stringify(event) + '\n'); }
}
export class ArraySink implements EventSink {
  events: TraceEvent[] = [];
  async append(event: TraceEvent): Promise<void> { this.events.push(structuredClone(event)); }
}
export async function atomicJson(path: string, value: unknown): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(`${path}.tmp`, JSON.stringify(value) + '\n');
  await rename(`${path}.tmp`, path);
}
export async function readJsonl<T>(path: string): Promise<T[]> {
  return (await readFile(path, 'utf8')).split('\n').filter(line => line.trim()).map(line => JSON.parse(line) as T);
}
