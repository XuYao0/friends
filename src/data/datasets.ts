import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Registry } from '../core/registry.js';
import { EMOTIONS, type Dataset, type Emotion, type Observation, type Options, type Target } from '../core/types.js';

type Row = Record<string, unknown>;
function object(value: unknown, name: string): Row {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${name}: expected object`);
  return value as Row;
}
function string(value: unknown, name: string, allowEmpty = false): string {
  if (typeof value !== 'string' || (!allowEmpty && !value.trim())) throw new Error(`${name}: expected ${allowEmpty ? '' : 'nonempty '}string`);
  return value;
}
function integer(value: unknown, name: string, min = 0): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) throw new Error(`${name}: invalid integer`);
  return value;
}
function emotion(value: unknown, name: string): Emotion {
  if (!EMOTIONS.includes(value as Emotion)) throw new Error(`${name}: invalid MELD7 emotion ${String(value)}`);
  return value as Emotion;
}
function list(value: unknown, name: string): unknown[] {
  if (!Array.isArray(value)) throw new Error(`${name}: expected array`);
  return value;
}

/** Return a fresh, whitelisted dataset: annotation/reason fields never become actor input. */
export function validateDataset(value: unknown): Dataset {
  const data = object(value, 'dataset');
  const byId = new Map<string, Observation>();
  let previousOrder = -1;
  const observations = list(data.observations, 'observations').map((raw, index): Observation => {
    const row = object(raw, `observation ${index}`);
    const id = string(row.id, 'observation.id');
    const order = integer(row.order, `${id}.order`);
    if (byId.has(id) || order <= previousOrder) throw new Error(`${id}: duplicate id or non-increasing order`);
    previousOrder = order;
    const observation: Observation = { id, order, speaker: string(row.speaker, `${id}.speaker`), text: string(row.text, `${id}.text`, true) };
    if (row.season !== undefined) observation.season = integer(row.season, `${id}.season`, 1);
    if (row.episode !== undefined) observation.episode = integer(row.episode, `${id}.episode`, 1);
    if (row.scene !== undefined) observation.scene = string(row.scene, `${id}.scene`);
    byId.set(id, observation);
    return observation;
  });
  const targetIds = new Set<string>();
  const targets = list(data.targets, 'targets').map((raw, index): Target => {
    const row = object(raw, `target ${index}`);
    const id = string(row.id, 'target.id');
    if (targetIds.has(id)) throw new Error(`${id}: duplicate target id`);
    targetIds.add(id);
    const observationId = string(row.observationId, `${id}.observationId`);
    const source = byId.get(observationId);
    if (!source) throw new Error(`${id}: missing source ${observationId}`);
    const start = integer(row.start, `${id}.start`), end = integer(row.end, `${id}.end`);
    if (end <= start || end > Array.from(source.text).length) throw new Error(`${id}: span out of range`);
    return { id, observationId, start, end, speaker: string(row.speaker, `${id}.speaker`), text: string(row.text, `${id}.text`) };
  });
  const labels: Record<string, Emotion> = Object.create(null) as Record<string, Emotion>;
  for (const [id, label] of Object.entries(object(data.labels ?? {}, 'labels'))) {
    if (!targetIds.has(id)) throw new Error(`${id}: label has no target`);
    labels[id] = emotion(label, `${id}.label`);
  }
  return { observations, targets, labels, provenance: structuredClone(object(data.provenance ?? {}, 'provenance')) };
}

function pathOption(options: Options, baseDir: string): string {
  return resolve(baseDir, string(options.path, 'options.path'));
}
function optionalInteger(options: Options, key: string): number | undefined {
  return options[key] === undefined ? undefined : integer(options[key], `options.${key}`, 1);
}
function skipInvalid(options: Options): boolean {
  if (options.invalid !== undefined && options.invalid !== 'error' && options.invalid !== 'skip') throw new Error('options.invalid must be error or skip');
  return options.invalid === 'skip';
}
function cutAtLastTarget(dataset: Dataset, limit?: number): Dataset {
  const orders = new Map(dataset.observations.map(row => [row.id, row.order]));
  dataset.targets.sort((a, b) => orders.get(a.observationId)! - orders.get(b.observationId)! || a.start - b.start || a.end - b.end || a.id.localeCompare(b.id));
  if (limit !== undefined) dataset.targets = dataset.targets.slice(0, limit);
  const ids = new Set(dataset.targets.map(row => row.id));
  dataset.labels = Object.fromEntries(Object.entries(dataset.labels).filter(([id]) => ids.has(id)));
  const last = dataset.targets.at(-1);
  dataset.observations = last ? dataset.observations.filter(row => row.order <= orders.get(last.observationId)!) : [];
  return dataset;
}

async function loadJsonl(path: string, options: Options): Promise<Dataset> {
  const observations: Observation[] = [], targets: Target[] = [];
  const labels: Record<string, Emotion> = Object.create(null) as Record<string, Emotion>;
  const allowSkip = skipInvalid(options);
  const season = optionalInteger(options, 'season'), episode = optionalInteger(options, 'episode');
  let skippedInvalidLabels = 0, skippedEmptyText = 0;
  for (const [index, line] of (await readFile(path, 'utf8')).split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    const row = object(JSON.parse(line), `line ${index + 1}`);
    if (typeof row.global_utterance_id !== 'string' && typeof row.global_utterance_id !== 'number') throw new Error(`line ${index + 1}: missing global_utterance_id`);
    const id = String(row.global_utterance_id);
    const source: Observation = { id, order: observations.length, speaker: string(row.speaker, `${id}.speaker`), text: string(row.utterance, `${id}.utterance`, true) };
    if (row.season != null) source.season = integer(row.season, `${id}.season`, 1);
    if (row.episode != null) source.episode = integer(row.episode, `${id}.episode`, 1);
    if (row.scene_id != null) source.scene = String(row.scene_id);
    observations.push(source);
    if (!source.text.trim()) { skippedEmptyText++; continue; }
    if ((season !== undefined && source.season !== season) || (episode !== undefined && source.episode !== episode)) continue;
    let label: Emotion | undefined;
    if (row.emotion != null) {
      try { label = emotion(row.emotion, `${id}.emotion`); }
      catch (error) { if (!allowSkip) throw error; skippedInvalidLabels++; continue; }
    }
    if (options.labeledOnly === true && label === undefined) continue;
    targets.push({ id, observationId: id, start: 0, end: Array.from(source.text).length, speaker: source.speaker, text: source.text });
    if (label !== undefined) labels[id] = label;
  }
  return validateDataset(cutAtLastTarget({ observations, targets, labels, provenance: { format: 'legacy-jsonl', path, skippedInvalidLabels, skippedEmptyText } }, optionalInteger(options, 'limitTargets')));
}

function loadSqlite(path: string, options: Options): Dataset {
  const split = options.split ?? 'train';
  if (!['train', 'dev', 'test'].includes(String(split))) throw new Error('options.split must be train, dev, or test');
  const season = optionalInteger(options, 'season'), episode = optionalInteger(options, 'episode');
  const startSeason = optionalInteger(options, 'sourceStartSeason'), startEpisode = optionalInteger(options, 'sourceStartEpisode');
  if (startEpisode !== undefined && startSeason === undefined) throw new Error('sourceStartEpisode requires sourceStartSeason');
  const allowSkip = skipInvalid(options), limit = optionalInteger(options, 'limitTargets');
  const db = new DatabaseSync(path, { readOnly: true });
  try {
    db.exec('BEGIN'); // All joins see one consistent read snapshot, even if another process edits the database.
    const sourceRows = db.prepare(`SELECT s.id, s.speaker, s.text, s.scene_pk, f.season, f.episode
      FROM script_utterances s JOIN script_files f ON f.id=s.file_id JOIN events e ON e.id=s.event_id
      ORDER BY f.season, f.episode, f.id, e.sequence_in_file, s.id`).all();
    const observations = sourceRows.map((row, order): Observation => ({ id: String(row.id), order,
      speaker: string(row.speaker, 'source.speaker'), text: string(row.text, 'source.text', true),
      season: integer(row.season, 'source.season', 1), episode: integer(row.episode, 'source.episode', 1), scene: String(row.scene_pk) }))
      .filter(row => startSeason === undefined || row.season! > startSeason || (row.season === startSeason && row.episode! >= (startEpisode ?? 1)));
    const sources = new Map(observations.map(row => [row.id, row]));
    const rows = db.prepare(`SELECT m.sample_id, m.canonical_speaker, m.text, m.emotion,
      a.script_utterance_id, a.start_char, a.end_char,
      EXISTS(SELECT 1 FROM episode_coverage c WHERE c.file_id=s.file_id AND c.season=m.season AND c.episode=m.episode) AS same_source
      FROM meld_utterances m LEFT JOIN alignments a ON a.sample_id=m.sample_id
      LEFT JOIN script_utterances s ON s.id=a.script_utterance_id
      WHERE m.split=? AND (? IS NULL OR m.season=?) AND (? IS NULL OR m.episode=?)
      ORDER BY m.sample_id`).all(String(split), season ?? null, season ?? null, episode ?? null, episode ?? null);
    const targets: Target[] = [], labels: Record<string, Emotion> = Object.create(null) as Record<string, Emotion>;
    let unaligned = 0, outsideSourceRange = 0, invalid = 0;
    const differingTargetIds: string[] = [], invalidExamples: { id: string; reason: string }[] = [];
    const allSourceIds = new Set(sourceRows.map(row => String(row.id)));
    for (const row of rows) {
      const id = String(row.sample_id);
      if (row.script_utterance_id === null) { unaligned++; continue; }
      const observationId = String(row.script_utterance_id), source = sources.get(observationId);
      if (!source && allSourceIds.has(observationId)) { outsideSourceRange++; continue; }
      try {
        if (!source || row.same_source !== 1) throw new Error(`${id}: missing source or source episode mismatch`);
        const start = integer(row.start_char, `${id}.start`), end = integer(row.end_char, `${id}.end`);
        if (start >= end || end > Array.from(source.text).length) throw new Error(`${id}: span out of range`);
        const label = emotion(row.emotion, `${id}.emotion`);
        const target: Target = { id, observationId, start, end, speaker: string(row.canonical_speaker, `${id}.speaker`), text: string(row.text, `${id}.text`) };
        if (Array.from(source.text).slice(start, end).join('') !== target.text) differingTargetIds.push(id);
        targets.push(target); labels[id] = label;
      } catch (error) {
        if (!allowSkip) throw error;
        invalid++;
        if (invalidExamples.length < 20) invalidExamples.push({ id, reason: String(error) });
      }
    }
    const result = cutAtLastTarget({ observations, targets, labels, provenance: {} }, limit);
    const selected = new Set(result.targets.map(row => row.id));
    result.provenance = { format: 'meld-sqlite', path, split, season: season ?? null, episode: episode ?? null,
      sourceStartSeason: startSeason ?? null, sourceStartEpisode: startEpisode ?? null, limitTargets: limit ?? null,
      selectedMeldRows: rows.length, skipped: { unaligned, outsideSourceRange, invalid }, invalidExamples,
      textDiffersFromSourceSpan: differingTargetIds.filter(id => selected.has(id)),
      sourceOrder: 'script_files.season, episode, id; events.sequence_in_file', readOnly: true };
    return validateDataset(result);
  } finally { db.close(); }
}

export function registerDatasets(registry: Registry): void {
  registry.register('data', 'json', options => ({ id: 'json', version: '1', async load(baseDir) {
    return validateDataset(JSON.parse(await readFile(pathOption(options, baseDir), 'utf8')));
  } }));
  registry.register('data', 'jsonl', options => ({ id: 'jsonl', version: '1', async load(baseDir) { return loadJsonl(pathOption(options, baseDir), options); } }));
  registry.register('data', 'meld-sqlite', options => ({ id: 'meld-sqlite', version: '1', async load(baseDir) { return loadSqlite(pathOption(options, baseDir), options); } }));
}
