"""Create and verify independent, main-six pseudonymized Friends data products."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import unicodedata
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .db import _connect, get_local_context, load_meld_targets
from .store import MemoryStore


# Longest spelling wins. All tests for ambiguous tokens use the original context.
NAME_MAP = {
    "Ross": "Caleb", "Geller": "Mercer", "Gellers": "Mercers", "Rossy": "Caleby",
    "Rossie": "Caleby", "Ross-A-Tron": "Caleb-A-Tron", "Rossle": "Caleble",
    "Rosstepher": "Calebpher", "Monica": "Clara", "Monana": "Clarana", "Mon": "Cla",
    "Rachel": "Nadia", "Greene": "Harlow", "Greenes": "Harlows", "Green": "Harlow",
    "Greens": "Harlows", "Rach-Rach": "Nadi-Nadi", "Rache": "Nadi", "Rach": "Nadi",
    "Chandler": "Nolan", "Chanandler": "Nolander", "Chanandler Bong": "Nolander Kaller",
    "Bing": "Keller", "Bings": "Kellers", "Chan-Chan man": "Nol-Nol man",
    "Chand-lrr": "Nol-an", "Chandy": "Noly", "Chan": "Nol",
    "Joey": "Lucas", "Tribbiani": "Marino", "Tribbianis": "Marinos", "Joe": "Luka",
    "Phoebe": "Tessa", "Buffay": "Vance", "Buffays": "Vances", "Pheebs": "Tess",
    "Phoebs": "Tess", "Pheeb": "Tess", "Phoeb's": "Tess's", "Phoeb’s": "Tess’s",
}
_WORDS = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(NAME_MAP, key=len, reverse=True)))
                    + r")\b", re.I)
_CANONICAL = {old.casefold(): old for old in NAME_MAP}
RESIDUAL = re.compile(r"\b(?:Ross|Rachel|Monica|Chandler|Joey|Phoebe|Geller|Tribbiani|Buffay|Pheebs|Phoebs|Rach)\b", re.I)
_GREEN_PREFIX = re.compile(
    r"\b(?:(?:Rachel|Nadia)(?: Karen)?|Amy|Jill|Leonard|Sandra|Ida|Emma|Grandma|Baby Girl|"
    r"Ray-ray|Mr\.?|Mrs\.?|Ms\.?|Miss|Dr\.?)\s+$|\b(?:Geller|Mercer)-$", re.I)
_JOE_PREFIX = re.compile(r"\b(?:Java|G\.?\s*I\.?|Sloppy|Cup of|Average|Stabby|Shovely)[ -]+$", re.I)
# Corpus-attested surname uses and non-Joey references in the screenplay.
_GREEN_FAMILY_TAIL = re.compile(r"(?:\s+do(?: not|n['’]t) quit\b|\?\s+I['’]m a Tribbiani\b)", re.I)
_JOE_OTHER = re.compile(
    r"(?:\s+(?:Stalin|Hill|Rugby|Sensitive)\b|\.{2,}Stalin\b|\.\s+Carlos\.\s+Peter\b|"
    r"\.\s+Uh, Joe umm, Hill\b|\s+umm, Hill\b)", re.I)
_TOY_JOE = re.compile(r"(?:\bGo |\bnever get me, )$", re.I)
_WEEKDAY = re.compile(r"\b(?:on|by|until|next|last|every|from|due|closed|open|this|meet)\s+$", re.I)
_CALENDAR_TAIL = re.compile(r"\.\s*(?:[-–—/]|\d|(?:morning|afternoon|evening|at)\b|(?:to\s+)?(?:Tue|Wed|Thu|Fri|Sat|Sun)\b)", re.I)
_ADDRESS = re.compile(r"(?:^|[,!?:;.]\s*|\b(?:hey|hi|hello|oh|sorry|know|thanks)\s+)$", re.I)


def _substitution(match: re.Match, speaker: bool) -> str:
    word = match[0]
    key = _CANONICAL[word.casefold()]
    before, after = match.string[:match.start()], match.string[match.end():]
    if key in {"Green", "Greens", "Bing", "Bings", "Chan", "Rach", "Rache", "Rach-Rach"}:
        if word not in {key, key.upper()}:
            return word
    if key in {"Green", "Greens"}:
        if not (_GREEN_PREFIX.search(before)
                or (key == "Greens" and (re.search(r"\bthe\s+$", before, re.I)
                                         or _GREEN_FAMILY_TAIL.match(after)))
                or (key == "Green" and re.match(r" poker machine\b", after))
                or re.search(r"\b(?:mine|money|kidding me),\s+$", before, re.I)):
            return word
    if key == "Joe" and (word != "Joe" or _JOE_PREFIX.search(before) or _JOE_OTHER.match(after)
                         or (_TOY_JOE.search(before) and after.startswith("!!!"))):
        return word
    if key == "Mon":
        if word != "Mon" or (after.startswith(".") and
                             (_WEEKDAY.search(before) or _CALENDAR_TAIL.match(after))):
            return word
    if key == "Chan" and not speaker:
        if not (_ADDRESS.search(before) and (not after or after[0] in ",.!?:;"
                                             or re.search(r"\b(?:hey|hi|hello)\s+$", before, re.I))):
            return word
        if re.match(r"\s+(?:and|Love)\b", after):
            return word
    new = NAME_MAP[key]
    if speaker:
        return new
    if word.isupper():
        return new.upper()
    return new.lower() if word.islower() else new


def _text(text: str, *, speaker: bool = False) -> str:
    return _WORDS.sub(lambda m: _substitution(m, speaker), text)


def replace_text_with_offsets(text: str) -> tuple[str, list[int]]:
    """Map code-point boundaries; interior boundaries scale by floor(i * new / old).

    Name interiors have no unique linguistic correspondence. Both ends of each
    replacement and every boundary outside replacements map exactly.
    """
    parts = []
    offsets = [0]
    end = 0
    for match in _WORDS.finditer(text):
        start = match.start()
        parts.append(text[end:start])
        offsets.extend(range(offsets[-1] + 1, offsets[-1] + start - end + 1))
        new = _substitution(match, False)
        parts.append(new)
        # Preserve internal word and punctuation boundaries in compound aliases.
        old_parts = re.findall(r"\w+|\W+", match[0])
        new_parts = re.findall(r"\w+|\W+", new)
        for old_part, new_part in zip(old_parts, new_parts, strict=True):
            base, width = offsets[-1], len(old_part)
            offsets.extend(base + i * len(new_part) // width for i in range(1, width + 1))
        end = match.end()
    parts.append(text[end:])
    offsets.extend(range(offsets[-1] + 1, offsets[-1] + len(text) - end + 1))
    return "".join(parts), offsets


# Same comparison contract as experiment/script/meld_friends_db.py:normalize.
_C1 = {i: bytes([i]).decode("cp1252", errors="replace") for i in range(128, 160)}


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value.translate(_C1)).casefold()
    return " ".join(re.findall(r"\w+", re.sub("['’‘]", "", value)))


def _json_value(value, speaker=False, override=None):
    if isinstance(value, str):
        if override and not speaker and value == override[0]:
            return override[1]
        return _text(value, speaker=speaker)
    if isinstance(value, list):
        return [_json_value(item, speaker, override) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            new_key = _text(key)
            if new_key in result:
                raise ValueError(f"name collision in JSON keys: {new_key}")
            result[new_key] = _json_value(item, key.casefold() in _SPEAKER_KEYS, override)
        return result
    return value


_SPEAKER_KEYS = {"speaker", "speaker_raw", "canonical_speaker", "canonical", "known_speakers",
                 "known_speakers_raw"}


def _json_text(raw: str, override=None) -> str:
    if not _WORDS.search(raw):
        return raw
    old = json.loads(raw)
    new = _json_value(old, override=override)
    return raw if old == new else json.dumps(new, ensure_ascii=False)


# Every table in schema v2 has an explicit policy. Stable IDs, coordinates,
# classification labels, numeric predictions and provenance hashes are retained.
_PAYLOADS = {
    "metadata": ("value_json",), "script_files": ("notes", "metadata_json"),
    "episode_coverage": (), "scenes": ("description",), "events": ("text", "raw_json"),
    "alignments": ("reason",), "alignment_spans": (), "alignment_candidates": (),
    "experiments": ("metadata_json",), "predictions": ("raw_json",),
    "parse_warnings": ("raw_json",), "name_mappings": ("raw_json",),
}
_UTTERANCES = {"script_utterances": "speaker", "meld_utterances": "canonical_speaker"}
_SPANS = ("alignments", "alignment_spans")


def _contextual_target(target, script, new_script, offsets, start, end):
    """Carry the full script's name decisions into truncated MELD lines, retaining punctuation."""
    old_span = script[start:end]
    new_span = new_script[offsets[start]:offsets[end]]
    if _normalize(_text(target)) == _normalize(new_span) or _normalize(target) != _normalize(old_span):
        return None
    source_names = list(_WORDS.finditer(old_span))
    target_names = list(_WORDS.finditer(target))
    if [m[0].casefold() for m in source_names] != [m[0].casefold() for m in target_names]:
        raise ValueError(f"ambiguous name correspondence between {target!r} and {old_span!r}")
    result = target
    for src, dst in reversed(list(zip(source_names, target_names, strict=True))):
        value = new_script[offsets[start + src.start()]:offsets[start + src.end()]]
        if value.casefold() == src[0].casefold():
            value = dst[0]
        elif dst[0].isupper():
            value = value.upper()
        result = result[:dst.start()] + value + result[dst.end():]
    if _normalize(result) != _normalize(new_span):
        raise ValueError(f"could not project source name decisions onto {target!r}")
    return target, result


def _rewrite_database(db: sqlite3.Connection) -> None:
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if tables != (_PAYLOADS.keys() | _UTTERANCES.keys()):
        raise ValueError(f"unexpected database schema: {sorted(tables)}")
    # Group only the boundaries that actually occur, including alternative candidates.
    accepted = {rowid: (sid, text) for rowid, sid, text in db.execute(
        "SELECT a.rowid,a.sample_id,m.text FROM alignments a JOIN meld_utterances m USING(sample_id) "
        "WHERE a.script_utterance_id IS NOT NULL")}
    overrides = {}
    boundaries = defaultdict(list)
    for table in _SPANS:
        for rowid, uid, start, end in db.execute(
            f"SELECT rowid,script_utterance_id,start_char,end_char FROM {table} "
            "WHERE script_utterance_id IS NOT NULL"
        ):
            boundaries[uid].append((table, rowid, start, end))

    for table, canonical in _UTTERANCES.items():
        columns = ["speaker", "speaker_raw" if table == "script_utterances" else canonical,
                   "text", "normalized_text", "normalized_speaker", "raw_json"]
        if table == "script_utterances":
            columns.append("inline_actions_json")
        identifier = ",sample_id" if table == "meld_utterances" else ""
        for row in db.execute(f"SELECT rowid AS pk{identifier},{','.join(columns)} FROM {table} ORDER BY rowid"):
            override = None
            values = {col: _text(row[col], speaker=True) for col in columns[:2]}
            if table == "script_utterances":
                values["text"], offsets = replace_text_with_offsets(row["text"])
                for spans, pk, start, end in boundaries.pop(row["pk"], ()):
                    if not 0 <= start < end < len(offsets):
                        raise ValueError(f"invalid source {spans} span at row {pk}")
                    if spans == "alignments":
                        sid, target = accepted[pk]
                        contextual = _contextual_target(target, row["text"], values["text"], offsets, start, end)
                        if contextual:
                            overrides[sid] = contextual
                    if (offsets[start], offsets[end]) != (start, end):
                        db.execute(f"UPDATE {spans} SET start_char=?,end_char=? WHERE rowid=?",
                                   (offsets[start], offsets[end], pk))
                values["inline_actions_json"] = _json_text(row["inline_actions_json"])
            else:
                override = overrides.get(row["sample_id"])
                values["text"] = override[1] if override else _text(row["text"])
            values["normalized_text"] = _normalize(values["text"])
            values["normalized_speaker"] = _normalize(values[canonical])
            values["raw_json"] = _json_text(row["raw_json"], override)
            _update_row(db, table, row, values)
    if boundaries:
        raise ValueError("span refers to an absent script utterance")
    for table, columns in _PAYLOADS.items():
        if columns:
            identifier = ",sample_id" if table == "predictions" else ""
            for row in db.execute(f"SELECT rowid AS pk{identifier},{','.join(columns)} FROM {table} ORDER BY rowid"):
                override = overrides.get(row["sample_id"]) if table == "predictions" else None
                values = {c: (_json_text(row[c], override) if c.endswith("_json") else _text(row[c]))
                          for c in columns if row[c] is not None}
                _update_row(db, table, row, values)


def _update_row(db, table, row, values):
    changes = {k: v for k, v in values.items() if v != row[k]}
    if changes:
        assignments = ",".join(f"{column}=?" for column in changes)
        db.execute(f"UPDATE {table} SET {assignments} WHERE rowid=?", (*changes.values(), row["pk"]))


def _span_audit(db, table):
    mismatches, literal = set(), set()
    count = 0
    for pk, sid, text, start, end, target in db.execute(
        f"SELECT a.rowid,a.sample_id,s.text,a.start_char,a.end_char,m.text FROM {table} a "
        "JOIN script_utterances s ON s.id=a.script_utterance_id JOIN meld_utterances m USING(sample_id)"
    ):
        if not 0 <= start < end <= len(text):
            raise ValueError(f"invalid {table} span for {sid}")
        count += 1
        if text[start:end] != target:
            literal.add(pk)
            if _normalize(text[start:end]) != _normalize(target):
                mismatches.add(pk)
    return count, literal, mismatches


def _verify_db(src: Path, dst: Path) -> dict:
    report = {"spans": {}, "residual_occurrences": {}}
    with closing(_connect(src)) as original, closing(_connect(dst)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute(
                "PRAGMA foreign_key_check").fetchone():
            raise ValueError("SQLite integrity check failed")
        for table in _SPANS:
            n, literal_before, before = _span_audit(original, table)
            total, literal_after, after = _span_audit(db, table)
            if n != total or after - before or len(literal_after) > len(literal_before):
                raise ValueError(f"{table}: {n=}, {total=}, new normalized mismatches "
                                 f"{sorted(after - before)[:20]}, literal {len(literal_before)} -> {len(literal_after)}")
            report["spans"][table] = dict(valid=total, literal_mismatches_before=len(literal_before),
                                          literal_mismatches_after=len(literal_after),
                                          normalized_mismatches_before=len(before),
                                          normalized_mismatches_after=len(after))
        for table in _UTTERANCES:
            cols = [row["name"] for row in db.execute(f"PRAGMA table_info({table})")
                    if row["type"] == "TEXT"]
            count = sum(len(RESIDUAL.findall(value)) for row in db.execute(
                f"SELECT {','.join(cols)} FROM {table}") for value in row if value)
            report["residual_occurrences"][table] = count
            if count:
                raise ValueError(f"{table}: {count} residual main-six name occurrences")
    targets = load_meld_targets(dst, only_aligned=True)
    if len(targets) != report["spans"]["alignments"]["valid"]:
        raise ValueError("target projection count differs from the accepted alignments")
    report["aligned_targets"] = len(targets)
    report["context_checks"] = {}
    for mode in ("meld_dialog", "same_scene", "script_window"):
        for target in targets:
            get_local_context(dst, target, mode=mode)
        report["context_checks"][mode] = len(targets)
    return report


def _new_destination(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.resolve().is_relative_to(src.resolve()) or os.path.lexists(dst):
        raise ValueError(f"destination must be new and separate from source: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)


def anonymize_sqlite_db(src_db: Path, dst_db: Path) -> dict:
    _new_destination(src_db, dst_db)
    with TemporaryDirectory(dir=dst_db.parent) as temp:
        staged = Path(temp) / "anon.sqlite3"
        with closing(_connect(src_db)) as source, closing(sqlite3.connect(staged)) as db:
            source.backup(db)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                _rewrite_database(db)
            # Remove stale original strings in free space before publication.
            db.execute("VACUUM")
        metrics = _verify_db(src_db, staged)
        os.link(staged, dst_db)  # Atomic publication, fails if destination now exists.
    return metrics


def anonymize_memory_store(src_store: Path, dst_store: Path) -> dict:
    _new_destination(src_store, dst_store)
    for index in ("fast_index.json", "slow_index.json"):
        if not (src_store / index).is_file():
            raise FileNotFoundError(src_store / index)
    source = MemoryStore(src_store)
    with TemporaryDirectory(dir=dst_store.parent) as temp:
        staged = Path(temp) / "memory"
        staged.mkdir()
        dest = MemoryStore(staged)
        for record in source.fast_records:
            fields = {key: [_text(s, speaker=key in {"present", "mentioned"}) for s in getattr(record, key)]
                      for key in ("present", "mentioned", "keywords", "emotion_relation")}
            dest.save_fast_record(replace(record, what_happened=_text(record.what_happened), **fields))
        for card in source.character_cards:
            fields = {key: [_text(s, speaker=key == "aliases") for s in getattr(card, key)]
                      for key in ("aliases", "traits_habits", "relationships", "recent_arcs")}
            dest.save_character_card(replace(card, card_id=_text(card.card_id, speaker=True),
                                             character=_text(card.character, speaker=True), **fields))
        loaded = MemoryStore(staged)
        expected_cards = {card.card_id: card for card in dest.character_cards}
        if (loaded.fast_records != dest.fast_records
                or {card.card_id: card for card in loaded.character_cards} != expected_cards
                or len(loaded.character_cards) != len(source.character_cards)):
            raise ValueError("anonymized store did not round-trip")
        counts = {}
        for ext in ("md", "json"):
            counts[ext] = sum(len(RESIDUAL.findall(p.read_text(encoding="utf-8")))
                              + len(RESIDUAL.findall(p.name)) for p in staged.rglob(f"*.{ext}"))
        if any(counts.values()):
            raise ValueError(f"remaining names in memory: {counts}")
        metrics = dict(fast=len(loaded.fast_records), skipped=sum(r.skipped for r in loaded.fast_records),
                       slow=len(loaded.character_cards), residual_occurrences=counts)
        staged.rename(dst_store)
    return metrics


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _backup_inputs(root: Path) -> dict[Path, Path]:
    memory = root / "016_astra_全剧记忆库_S01-S09/memory"
    if not (memory / "fast_index.json").is_file() or not (memory / "slow_index.json").is_file():
        raise FileNotFoundError(memory)
    files = {Path("meld_friends.sqlite3"): root / "MELD_Friends_DB/meld_friends.sqlite3"}
    for name in ("scheme_a_v1.json", "scheme_a_v1_samples.jsonl"):
        files[Path("MELD_Friends_splits", name)] = root / "MELD_Friends_splits" / name
    files.update({Path("016_memory") / p.relative_to(memory): p
                  for p in sorted(memory.rglob("*")) if p.is_file()})
    return files


def verified_backup(root: Path) -> tuple[Path, dict]:
    """Copy original bytes, hash each pair independently, seal and verify on reuse."""
    dest = root / "backups/2026-11-27_orig_names"
    inputs = _backup_inputs(root)
    db = inputs[Path("meld_friends.sqlite3")]
    if any(Path(str(db) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("a live SQLite journal prevents a standalone byte-for-byte backup")
    hashes = {p: _digest(src) for p, src in inputs.items()}

    def verify(folder):
        if {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()} != set(inputs):
            raise ValueError(f"incomplete or unexpected backup inventory at {folder}")
        for path, digest in hashes.items():
            if _digest(folder / path) != digest:
                raise ValueError(f"backup SHA-256 mismatch: {path}")
        if any(p.stat().st_mode & 0o222 for p in (folder, *folder.rglob("*"))):
            raise ValueError(f"backup has writable paths: {folder}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        verify(dest)
    else:
        with TemporaryDirectory(dir=dest.parent) as temp:
            staged = Path(temp)
            for path, src in inputs.items():
                dst = staged / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                dst.chmod(0o444)
            for path in [staged, *staged.rglob("*")]:
                if path.is_dir():
                    path.chmod(0o555)
            verify(staged)
            staged.rename(dest)
    tree = hashlib.sha256()
    for p, digest in sorted(hashes.items()):
        if p.parts[0] == "016_memory":
            tree.update(f"{digest}  {p.relative_to('016_memory').as_posix()}\n".encode())
    return dest, {"verified_files": len(inputs), "read_only": True,
                  "memory_files": len(inputs) - 3, "memory_tree_sha256": tree.hexdigest(),
                  "sha256": {str(p): h for p, h in hashes.items() if p.parts[0] != "016_memory"}}


def run_anonymize(root: Path, product: str = "all") -> dict:
    backup, checks = verified_backup(root)
    result = {"backup": checks}
    db_dir = root / "MELD_Friends_DB_anon"
    if product in ("all", "db"):
        db_dir.mkdir(exist_ok=True)
        mapping = db_dir / "name_map_main6_v1.json"
        readme = db_dir / "README.md"
        if mapping.exists() or readme.exists():
            raise FileExistsError("mapping or README already exists in the output directory")
        result["db"] = anonymize_sqlite_db(backup / "meld_friends.sqlite3",
                                           db_dir / "meld_friends_anon.sqlite3")
        with mapping.open("x", encoding="utf-8") as out:
            json.dump({"version": 1, "replacements": NAME_MAP,
                       "rules": "Whole-word matches, with casing and context rules in memory_engine/anonymize.py. "
                                "Shared family surnames follow the supplied mapping. P is preserved.",
                       "source": "experiment/Friends_MELD/friends_name_map.json",
                       "context_rules": {
                           "Green/Greens": "Capitalized family names in personal-name, title, "
                                           "family-plural or attested direct-address contexts.",
                           "Mon": "Title case only. Preserve weekday abbreviations in date contexts.",
                           "Joe": "Title case only. Protect idioms, G.I. Joe and other named people.",
                           "Chan": "Title case or capitals in speaker labels and direct address.",
                           "Bing/Rach/Rache/Rach-Rach": "Title case or capitals. Preserve lowercase.",
                       }},
                      out, indent=2, ensure_ascii=False)
            out.write("\n")
        with readme.open("x", encoding="utf-8") as out:
            out.write("# MELD Friends main-six pseudonymized database\n\n"
                      "Derived from the verified original-name backup. Stable sample IDs, emotion labels, "
                      "script ordering and split membership support paired evaluation. Historical prediction "
                      "payloads in this copy have transformed names. The original responses are in the backup.\n\n"
                      "The span audit compares literal text and the corpus builder’s normalized text. "
                      "Every accepted target was read through all three context modes with a 12-turn window.\n\n"
                      + "```json\n" + json.dumps(result, indent=2) + "\n```\n")
    if product in ("all", "memory"):
        result["memory"] = anonymize_memory_store(
            backup / "016_memory", root / "016_astra_全剧记忆库_S01-S09/memory_anon")
    return result
