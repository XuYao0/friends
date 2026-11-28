import hashlib
import json
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
from memory_engine.anonymize import (
    NAME_MAP, anonymize_memory_store, anonymize_sqlite_db, replace_text_with_offsets,
    verified_backup,
)
from memory_engine.db import _connect, get_local_context, load_meld_targets
from memory_engine.store import MemoryStore
from test_memory_engine import DB, card, scene


class NameTests(unittest.TestCase):
    def test_unicode_boundaries_and_substrings(self):
        pieces = ["Ross", "’s café 🎬 ", "Chandler", " called ", "Joey"]
        mapped = ["Caleb", "’s café 🎬 ", "Nolan", " called ", "Lucas"]
        text, offsets = replace_text_with_offsets("".join(pieces))
        self.assertEqual(text, "".join(mapped))
        self.assertEqual(len(offsets), len("".join(pieces)) + 1)
        self.assertEqual(offsets, sorted(offsets))
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces) + 1):
                a, b = len("".join(pieces[:i])), len("".join(pieces[:j]))
                self.assertEqual(text[offsets[a]:offsets[b]], "".join(mapped[i:j]))
        self.assertEqual(replace_text_with_offsets("🎬Ross!")[1], [0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(replace_text_with_offsets("Chandler")[1], [0, 0, 1, 1, 2, 3, 3, 4, 5])
        self.assertEqual(replace_text_with_offsets(""), ("", [0]))
        self.assertEqual(replace_text_with_offsets("Joanna"), ("Joanna", list(range(7))))
        text, offsets = replace_text_with_offsets("Chanandler Bong")
        self.assertEqual(text[:offsets[len("Chanandler")]], "Nolander")
        self.assertEqual(text[offsets[len("Chanandler ")]:], "Kaller")

    def test_all_requested_spellings(self):
        for old, new in NAME_MAP.items():
            prefix = "Rachel " if old == "Green" else "the " if old == "Greens" else ""
            with self.subTest(old=old):
                self.assertEqual(replace_text_with_offsets(prefix + old)[0],
                                 prefix.replace("Rachel", "Nadia") + new)
        for before, after in [
                ("ROSS and Chandler: Ross's bag, Ross' car.", "CALEB and Nolan: Caleb's bag, Caleb' car."),
                ("Mr. Geller, Mrs. Bing and the Gellers", "Mr. Mercer, Mrs. Keller and the Mercers"),
                ("Miss Green, Dr. Green, Amy Green, Rachel Karen Green", "Miss Harlow, Dr. Harlow, Amy Harlow, Nadia Karen Harlow"),
                ("Geller-Green", "Mercer-Harlow"), ("Hey, Mon.", "Hey, Cla."),
                ("Hey CHAN, wait.", "Hey NOL, wait."), ("Joe, Rach-Rach!", "Luka, Nadi-Nadi!")]:
            self.assertEqual(replace_text_with_offsets(before)[0], after)

    def test_ambiguous_tokens_in_script_context(self):
        for before, after in [
                ("Greens don’t quit!", "Harlows don’t quit!"),
                ("Greens? I’m a Tribbiani!", "Harlows? I’m a Marino!"),
                ("Go Joe!!! You'll never get me, Joe!!!", "Go Joe!!! You'll never get me, Joe!!!"),
                ("Joe. Uh, Joe umm, Hill.", "Joe. Uh, Joe umm, Hill."),
                ("Joanna said, ‘Joe, come here!’", "Joanna said, ‘Luka, come here!’")]:
            self.assertEqual(replace_text_with_offsets(before)[0], after)

    def test_protect_idioms_colors_weekdays_and_other_people(self):
        text = ("Green Bay, Green Eggs and Ham, green ottoman, the Green light, bing, "
                "mon, on Mon. morning, Mon.-Fri., Java Joe's, G.I. Joe, GI Joe, G. I. Joe, "
                "Sloppy Joe, Cup of Joe, cup of Joe, Average Joe, Joe Hill, Jackie Chan, "
                "Joanna, Janice, P, rach, rache, Rochester, Cross, Rachelina")
        self.assertEqual(replace_text_with_offsets(text), (text, list(range(len(text) + 1))))


def small_db(path):
    # Use the project's actual schema, including indexes and the target-loading view.
    with closing(_connect(DB)) as original, closing(sqlite3.connect(path)) as db:
        for sql, in original.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"):
            db.execute(sql)
        db.execute("INSERT INTO script_files VALUES(1,'S01.md',1,1,0,NULL,'{}')")
        db.execute("INSERT INTO scenes VALUES(1,1,1,'Ross and Joanna')")
        text = "Ross! Chandler calls."
        raw = json.dumps({"speaker": "ROSS", "utterance": text, "actions": ["to Rachel"]})
        db.execute("INSERT INTO events VALUES(1,1,1,1,'dialogue',?,1,?)", (text, raw))
        db.execute("INSERT INTO script_utterances VALUES(1,1,1,1,1,'ROSS','ROSS',?,"
                   "'ross chandler calls','ross',?,?)", (text, '["to Rachel"]', raw))
        for i, (a, b) in enumerate([(0, 5), (6, 21)]):
            sid = f"MELD:dev:dia0:utt{i}"
            db.execute("INSERT INTO meld_utterances VALUES(?,'dev',?,0,?,1,1,NULL,NULL,'ROSS',"
                       "'Ross',?,?,'ross','neutral','neutral',?)",
                       (sid, i, i, text[a:b], text[a:b].lower().strip('!.'), raw))
            db.execute("INSERT INTO alignments VALUES(?,1,'auto_span','test','Ross',?,?)", (sid, a, b))
            db.execute("INSERT INTO alignment_spans VALUES(?,1,?,?)", (sid, a, b))
        db.execute("INSERT INTO predictions VALUES('001','MELD:dev:dia0:utt0','ok',NULL,NULL,NULL,NULL,NULL,?)",
                   (raw,))
        db.execute("INSERT INTO experiments VALUES('001','001','{}')")
        db.commit()


class ProductTests(unittest.TestCase):
    def test_database_transaction_and_all_readers(self):
        with TemporaryDirectory() as temp:
            src, dst = Path(temp) / "src", Path(temp) / "anon"
            small_db(src)
            original = src.read_bytes()
            metrics = anonymize_sqlite_db(src, dst)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(metrics["context_checks"], dict(meld_dialog=2, same_scene=2, script_window=2))
            self.assertEqual(metrics["residual_occurrences"], dict(script_utterances=0, meld_utterances=0))
            target = load_meld_targets(dst)[1]
            self.assertEqual((target.start_char, target.end_char, target.text), (7, 19, "Nolan calls."))
            self.assertEqual(get_local_context(dst, target)[0].text, "Caleb! ")
            with closing(_connect(dst)) as db:
                row = db.execute("SELECT * FROM script_utterances").fetchone()
                self.assertEqual((row["speaker"], row["speaker_raw"], row["normalized_speaker"]),
                                 ("Caleb", "Caleb", "caleb"))
                self.assertEqual(row["normalized_text"], "caleb nolan calls")
                self.assertEqual(json.loads(row["inline_actions_json"]), ["to Nadia"])
                self.assertEqual(json.loads(row["raw_json"])["speaker"], "Caleb")
                self.assertEqual(db.execute("SELECT description FROM scenes").fetchone()[0], "Caleb and Joanna")
                self.assertEqual(db.execute("SELECT text FROM events").fetchone()[0], row["text"])
                self.assertEqual(json.loads(db.execute("SELECT raw_json FROM predictions").fetchone()[0])
                                 ["utterance"], row["text"])
            for dest in [src, dst]:
                with self.assertRaises(ValueError):
                    anonymize_sqlite_db(src, dest)

    def test_partial_meld_line_inherits_script_name_context(self):
        with TemporaryDirectory() as temp:
            src, dst = Path(temp) / "src", Path(temp) / "dst"
            small_db(src)
            line = "Joe. Carlos. Peter. Mrs. Green!"
            with closing(sqlite3.connect(src)) as db, db:
                db.execute("UPDATE script_utterances SET text=?", (line,))
                for i, (target, word) in enumerate([("Joe.", "Joe"), ("Green?", "Green")]):
                    sid = f"MELD:dev:dia0:utt{i}"
                    start = line.index(word)
                    for table in ("alignments", "alignment_spans"):
                        db.execute(f"UPDATE {table} SET start_char=?,end_char=? WHERE sample_id=?",
                                   (start, start + len(word), sid))
                    db.execute("UPDATE meld_utterances SET text=?,raw_json=? WHERE sample_id=?",
                               (target, json.dumps({"Utterance": target}), sid))
            anonymize_sqlite_db(src, dst)
            with closing(_connect(dst)) as db:
                rows = list(db.execute("SELECT text,raw_json FROM meld_utterances ORDER BY utterance_id"))
                self.assertEqual([r["text"] for r in rows], ["Joe.", "Harlow?"])
                self.assertEqual([json.loads(r["raw_json"])["Utterance"] for r in rows],
                                 ["Joe.", "Harlow?"])

    def test_bad_span_never_publishes_copy(self):
        with TemporaryDirectory() as temp:
            src, dst = Path(temp) / "src", Path(temp) / "anon"
            small_db(src)
            with closing(sqlite3.connect(src)) as db, db:
                db.execute("UPDATE alignment_spans SET end_char=100")
            before = src.read_bytes()
            with self.assertRaisesRegex(ValueError, "invalid source"):
                anonymize_sqlite_db(src, dst)
            self.assertEqual(src.read_bytes(), before)
            self.assertFalse(dst.exists())

    def test_store_round_trip_and_path_guards(self):
        with TemporaryDirectory() as temp:
            src, dst = Path(temp) / "memory", Path(temp) / "memory_anon"
            store = MemoryStore(src)
            store.save_fast_record(scene(mentioned=["Joanna"], keywords=["Ross's call"]))
            store.save_fast_record(scene(2, skipped=True))
            store.save_character_card(card(aliases=["Rossy"]))
            store.save_character_card(card("Joanna"))
            result = anonymize_memory_store(src, dst)
            self.assertEqual((result["fast"], result["skipped"], result["slow"]), (2, 1, 2))
            self.assertEqual(result["residual_occurrences"], {"md": 0, "json": 0})
            loaded = MemoryStore(dst)
            a, skip = loaded.fast_records
            self.assertEqual((a.present, a.mentioned, a.keywords), (["Caleb"], ["Joanna"], ["Caleb's call"]))
            self.assertEqual((a.end_order, a.status, skip.skipped), (13, "unresolved", True))
            self.assertEqual(loaded.character_cards[0].aliases, ["Caleby"])
            self.assertTrue((dst / "slow/S01_end/Caleb.md").is_file())
            self.assertTrue((src / "slow/S01_end/Ross.md").is_file())
            for dest in (src, src / "sub", dst):
                with self.assertRaises(ValueError):
                    anonymize_memory_store(src, dest)

    def test_backup_verifies_every_file_on_creation_and_reuse(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            memory = root / "016_astra_全剧记忆库_S01-S09/memory"
            store = MemoryStore(memory)
            store.save_fast_record(scene())
            store.save_character_card(card())
            for name in ("MELD_Friends_DB/meld_friends.sqlite3", "MELD_Friends_splits/scheme_a_v1.json",
                         "MELD_Friends_splits/scheme_a_v1_samples.jsonl"):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(name)
            dst, report = verified_backup(root)
            self.assertEqual(report["verified_files"], 7)
            self.assertEqual(report["sha256"]["meld_friends.sqlite3"],
                             hashlib.sha256(b"MELD_Friends_DB/meld_friends.sqlite3").hexdigest())
            self.assertEqual(verified_backup(root), (dst, report))
            self.assertTrue(all(not p.stat().st_mode & 0o222 for p in dst.rglob("*")))
            (memory / "fast_index.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verified_backup(root)
