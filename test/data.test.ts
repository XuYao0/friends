import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Registry } from '../src/core/registry.js';
import { registerDatasets, validateDataset } from '../src/data/datasets.js';

function registry(): Registry { const result = new Registry(); registerDatasets(result); return result; }
function fixture() {
  return {
    observations: [{ id: '1', order: 0, speaker: 'A', text: '😀Hi!', evaluationOnly: { gold: 'anger' } }],
    targets: [{ id: 't', observationId: '1', start: 1, end: 3, speaker: 'A', text: 'Hi', emotion: 'anger' }],
    labels: { t: 'joy' }, provenance: { origin: 'fixture' },
  };
}

test('native validation projects actor fields, uses codepoint offsets, and rejects malformed sources and labels', () => {
  const result = validateDataset(fixture());
  assert.deepEqual(Object.keys(result.observations[0]!), ['id', 'order', 'speaker', 'text']);
  assert.deepEqual(Object.keys(result.targets[0]!), ['id', 'observationId', 'start', 'end', 'speaker', 'text']);
  assert.equal(result.labels.t, 'joy');
  const missing = fixture(); missing.targets[0]!.observationId = 'absent';
  assert.throws(() => validateDataset(missing), /missing source/);
  const invalidSpan = fixture(); invalidSpan.targets[0]!.end = 5;
  assert.throws(() => validateDataset(invalidSpan), /span out of range/);
  const invalidLabel = fixture(); invalidLabel.labels.t = 'positive';
  assert.throws(() => validateDataset(invalidLabel), /invalid MELD7/);
  const repeated = fixture(); repeated.observations.push({ ...repeated.observations[0]!, id: '2' });
  assert.throws(() => validateDataset(repeated), /non-increasing order/);
});

test('legacy JSONL retains unlabeled targets, rejects invalid labels, and excludes annotations from actor input', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'erc-jsonl-')); t.after(() => rm(dir, { recursive: true, force: true }));
  const rows = [
    { global_utterance_id: 1, season: 1, episode: 1, scene_id: 1, speaker: 'A', utterance: '😀Hi', emotion: null, reason: 'secret gold' },
    { global_utterance_id: 2, season: 1, episode: 2, scene_id: 1, speaker: 'B', utterance: 'Hey', emotion: 'joy' },
    { global_utterance_id: 3, season: 1, episode: 2, scene_id: 1, speaker: 'B', utterance: 'Hmm', emotion: 'positive' },
  ];
  await writeFile(join(dir, 'data.jsonl'), rows.map(row => JSON.stringify(row)).join('\n'));
  const plugins = registry();
  await assert.rejects(plugins.create('data', 'jsonl', { path: 'data.jsonl' }).load(dir), /invalid MELD7/);
  const result = await plugins.create('data', 'jsonl', { path: 'data.jsonl', invalid: 'skip' }).load(dir);
  assert.equal(result.targets.length, 2); assert.equal(result.targets[0]!.end, 3);
  assert.equal(result.labels['1'], undefined); assert.equal(result.labels['2'], 'joy');
  assert.equal(result.provenance.skippedInvalidLabels, 1);
  assert.equal(JSON.stringify(result.observations).includes('secret gold'), false);
  const filtered = await plugins.create('data', 'jsonl', { path: 'data.jsonl', invalid: 'skip', labeledOnly: true, episode: 2 }).load(dir);
  assert.equal(filtered.observations[0]!.id, '1'); assert.deepEqual(filtered.targets.map(row => row.id), ['2']);
  await writeFile(join(dir, 'data.json'), JSON.stringify(fixture()));
  assert.equal((await plugins.create('data', 'json', { path: 'data.json' }).load(dir)).targets.length, 1);
});

test('SQLite joins are readonly, preserve complete prior history, fragments and explicit exclusions', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'erc-sqlite-')); t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'data.sqlite3');
  const db = new DatabaseSync(path);
  db.exec(`
    CREATE TABLE script_files(id INTEGER, season INTEGER, episode INTEGER);
    CREATE TABLE events(id INTEGER, sequence_in_file INTEGER);
    CREATE TABLE script_utterances(id INTEGER, file_id INTEGER, event_id INTEGER, scene_pk INTEGER, speaker TEXT, text TEXT);
    CREATE TABLE meld_utterances(sample_id TEXT, split TEXT, season INTEGER, episode INTEGER, canonical_speaker TEXT, text TEXT, emotion TEXT);
    CREATE TABLE alignments(sample_id TEXT, script_utterance_id INTEGER, start_char INTEGER, end_char INTEGER);
    CREATE TABLE episode_coverage(file_id INTEGER, season INTEGER, episode INTEGER);
    INSERT INTO script_files VALUES(20,2,1),(10,1,1);
    INSERT INTO events VALUES(3,2),(1,1),(2,1);
    INSERT INTO script_utterances VALUES(300,20,3,2,'B','future'),(100,10,1,1,'A','earlier'),(200,20,2,2,'B','😀Hi! Bye');
    INSERT INTO episode_coverage VALUES(10,1,1),(20,2,1);
    INSERT INTO meld_utterances VALUES('second','train',2,1,'B','Bye','sadness'),('first','train',2,1,'B','Hi.','joy'),('heldout','test',2,1,'B','future','anger'),('unaligned','train',2,1,'B','absent','neutral');
    INSERT INTO alignments VALUES('second',200,5,8),('first',200,1,4),('heldout',300,0,6),('unaligned',NULL,NULL,NULL);
  `); db.close();
  const bytesBefore = await readFile(path), plugins = registry();
  const load = (options = {}) => plugins.create('data', 'meld-sqlite', { path, ...options }).load(dir);
  const result = await load({ season: 2 });
  assert.deepEqual(result.observations.map(row => row.id), ['100', '200']);
  assert.deepEqual(result.targets.map(row => [row.id, row.start, row.end]), [['first', 1, 4], ['second', 5, 8]]);
  assert.equal(result.targets[0]!.text, 'Hi.');
  assert.deepEqual(result.provenance.textDiffersFromSourceSpan, ['first']);
  assert.equal(result.labels.heldout, undefined);
  assert.deepEqual(result.provenance.skipped, { unaligned: 1, outsideSourceRange: 0, invalid: 0 });
  assert.deepEqual((await load({ limitTargets: 1 })).targets.map(row => row.id), ['first']);
  assert.deepEqual((await load({ sourceStartSeason: 2 })).observations.map(row => row.id), ['200']);
  assert.deepEqual(await readFile(path), bytesBefore);
  const editor = new DatabaseSync(path);
  editor.exec("UPDATE alignments SET end_char=NULL WHERE sample_id='second'"); editor.close();
  await assert.rejects(load(), /second.end: invalid integer/);
  const skipped = await load({ invalid: 'skip' });
  assert.deepEqual(skipped.targets.map(row => row.id), ['first']);
  assert.equal((skipped.provenance.skipped as { invalid: number }).invalid, 1);
});
