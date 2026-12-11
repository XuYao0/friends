"""Export only the training targets from the archived 016 and 059 responses.

Run on the source workstation with Python 3.12 from the friends checkout.
The school side only needs the exported files and the 058 input inventory.
"""

from __future__ import annotations

import argparse
import json
import re
import runpy
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_engine import anonymize
from memory_engine.schema import unique_strings

from . import data


FAST = Path("016_astra_全剧记忆库_S01-S09")
BLIND = Path("059_Friends记忆召回策略SFT盲标")
MODEL = "gpt-6.2-astra"


def read_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def anonymize_line(kind, text):
    if kind == "dialogue" and ":" in text:
        speaker, _, rest = text.partition(":")
        text = anonymize._text(speaker, speaker=True) + ":" + anonymize._text(rest)
    else:
        text = anonymize._text(text)
    return data.normalize_names(text)


def verify_scenes(screenplay, renderer, scenes, requests):
    """Tie both renderings to the same ordered events, including speaker changes."""
    def restored(text):
        # 016 uses a slightly different revision of the English transcript.
        text = renderer["NON_ENGLISH"].sub(renderer["repair_encoding"], text)
        text = text.replace("all righ?", "all right?").replace("Caf?", "Café").replace("Ol?", "Olé!")
        return re.sub(r"[^\w]", "", text)

    repaired, checked, utterances = [], set(), 0
    for episode in json.loads(screenplay.read_bytes())["episodes"]:
        if episode["season"] > 9:
            continue
        code = renderer["episode_codes"](episode)[0]
        for scene in episode["scenes"]:
            number = scene["scene_id"]
            key = f"{code}_sc{number:02d}"
            dialogue = [e for e in scene["events"] if e["type"] == "dialogue"]
            if not dialogue:
                continue
            utterances += len(dialogue)
            check(key not in checked and key in requests, f"016 scene mismatch: {key}")
            checked.add(key)
            expected = [
                anonymize_line(e["type"], renderer["english_text"](code, number, e))
                for e in scene["events"] if e["type"] in {"dialogue", "action"}
            ]
            check(scenes[key]["lines"] == expected, f"058 scene mismatch: {key}")
            people = unique_strings(
                name for e in dialogue
                for name in re.split(r",\s*(?:and\s+)?|\s+(?:and|&)\s+", e["speaker"], flags=re.I)
            )
            prefix = f"Scene: {key}\nPresent: {', '.join(people)}\n\nDialogue:\n"
            question, = requests[key]["input"]
            text = question["content"]
            check(question == {"role": "user", "content": text} and text.startswith(prefix), key)
            turns = text[len(prefix):].split("\n")
            for turn, event in zip(turns, dialogue, strict=True):
                old = f"{event['speaker']}: {event['utterance']}"
                if old != turn:
                    check(restored(old) == restored(turn), f"016 dialogue mismatch: {key}")
                    if not repaired or repaired[-1] != key:
                        repaired.append(key)
    check(checked == requests.keys() and len(checked) == 3552, "016 scene coverage changed")
    return {
        "scenes": len(checked), "dialogue_turns": utterances,
        "exact_dialogue": len(checked) - len(repaired), "encoding_or_typography_ids": repaired,
        "inputs": "Only scene ID, speaking participants and ordered dialogue in the archived batch. "
                  "058 uses the same scene with actions, English rendering and main6_v1 aliases.",
    }


def writer_target(key, text, skipped):
    if skipped:
        check(text == "SKIP", key)
        return text
    header, body = text.split("## What Happened")
    summary, relations = body.split("## Emotion & Relation")
    bullets = relations.strip().splitlines()
    check(header.splitlines()[0] == f"# {key}" and summary.strip() and 1 <= len(bullets) <= 3, key)
    check(all(b.startswith("- ") and b[2:].strip() for b in bullets), key)
    content = " ".join([summary.strip(), *(b[2:].strip() for b in bullets)])
    return data.normalize_names(anonymize._text(content))


def writer_rows(source, scenes, episodes):
    batch = FAST / "batch_fast_01"
    meta = json.loads(source(batch / "batch_manifest.json").read_bytes())
    path = source(batch / "batch_requests.jsonl", meta["requests_sha256"])
    requests = {r["custom_id"]: r["body"] for r in read_rows(path)}
    prompt, = {r["instructions"] for r in requests.values()}
    check("Rely ONLY on facts supported by the supplied scene." in prompt, "016 instructions")
    alignment = verify_scenes(source(data.SCREENPLAY), runpy.run_path(str(source(data.READER))), scenes, requests)
    archive = source(batch / "batch_output_raw.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    outputs, failures, retries = {}, [], []
    reasoning = 0
    for row in read_rows(source(FAST / "memory/stage_a_fast_trace.jsonl")):
        if "custom_id" in row:
            key = row["custom_id"]
            check(row["raw"] == archive[row["line_number"] - 1], f"016 raw output mismatch: {key}")
            envelope = json.loads(row["raw"])
            check(envelope["custom_id"] == key and envelope["response"]["status_code"] == 200, key)
            response = envelope["response"]["body"]
        else:
            key, response = row["record_id"], row["raw"]
            retries.append(key)
        check(requests[key]["model"] == row["request_model"] == row["response_model"] == response["model"] == MODEL, key)
        check(response["instructions"] == prompt and not response["previous_response_id"] and not response["tools"], key)
        for item in response["output"]:
            if item["type"] == "reasoning":
                check(not item["summary"] and not item["content"], f"Recheck visible reasoning: {key}")
                reasoning += 1
        if row["error"]:
            failures.append(key)
            continue
        message, = [x for x in response["output"] if x["type"] == "message"]
        content, = message["content"]
        check(content["type"] == "output_text" and key not in outputs, key)
        outputs[key] = writer_target(key, content["text"], row["skipped"])
    check(len(archive) == len(requests) and requests.keys() == outputs.keys(), "Incomplete fast trace")
    check(sorted(failures) == sorted(retries), "016 retry mismatch")
    train = [key for key, scene in scenes.items() if scene["episode"] in episodes]
    rows = [{"id": k, "final": outputs[k], "reason": None} for k in train if k in outputs]
    skipped = sum(r["final"] == "SKIP" for r in rows)
    missing = [k for k in train if k not in outputs]
    check((len(rows), skipped) == (2837, 250), "Writer training coverage changed")
    return rows, {
        "source": "016 stage_a_fast_trace, accepted output_text only",
        "request_model": MODEL, "response_model": MODEL, "dated_version": None,
        "alignment": alignment, "raw_batch_rows": len(archive), "failed_batch_ids": failures,
        "realtime_retry_ids": retries, "retry_note": "The trace preserves the retry responses. "
            "Input parity uses the original batch requests. Separate retry request bodies are unavailable.",
        "all_successful": len(outputs), "all_skip": sum(v == "SKIP" for v in outputs.values()),
        "reasoning_items_without_visible_content": reasoning, "train_scenes": len(train),
        "episodes": len({r["id"][:6] for r in rows}), "rows": len(rows),
        "write": len(rows) - skipped, "skip": skipped, "reason_nonnull": 0,
        "final": "What Happened plus Emotion & Relation bullets as plain text, or literal SKIP. "
                 "No scene headers, keywords, status or participant fields.",
        "reason": "No explicit write/skip rationale was requested or returned.",
        "excluded_016_outside_train_episodes": len(outputs) - len(rows),
        "uncovered_train_scenes": len(missing),
        "uncovered_s10": sum(k.startswith("S10") for k in missing),
        "uncovered_s01_s09_action_only_ids": [k for k in missing if not k.startswith("S10")],
    }


def retriever_rows(source, train):
    meta = json.loads(source(BLIND / "manifest.json").read_bytes())

    def archived(name):
        return source(BLIND / name, meta["files_sha256"][name])

    prompt = archived("prompt.txt").read_text(encoding="utf-8")
    check("Use only the local dialogue and target utterance" in prompt, "059 instructions")
    answers = {}
    for name, digest in meta["call_sha256"].items():
        call = json.loads(source(BLIND / "calls" / name, digest).read_bytes())
        check(call["status"] == "ok" and call["probe_passed"] and call["stdin"].startswith(prompt), name)
        check(call["requested_model"] == MODEL and call["response_model"] is None, name)
        questions = json.loads(call["stdin"][len(prompt):])
        for q, a in zip(questions, json.loads(call["answer"]), strict=True):
            local = q["sample_id"]
            uid = call["id_map"][local]
            check(uid not in answers and a["sample_id"] == local, uid)
            check(q == {"sample_id": local, "local_dialogue": train[uid]["context"], "target": train[uid]["target"]}, uid)
            answers[uid] = {**a, "sample_id": uid}
    check(answers.keys() == train.keys(), "059 raw calls do not cover training IDs")
    rows, counts = [], Counter()
    decisions = read_rows(archived("decisions.jsonl"))
    targets = read_rows(archived("recall_sft_train.jsonl"))
    for uid, decision, target in zip(train, decisions, targets, strict=True):
        check(decision == answers[uid] and uid == target["id"], uid)
        check(target["input"] == {k: train[uid][k] for k in ("context", "target")}, uid)
        final, reason = target["output"], decision.get("reason")
        if decision["action"] == "search_memory":
            action = {k: decision[k] for k in ("action", "people", "keywords")}
            check(json.loads(final) == action and reason is None, uid)
            counts["people_only"] += not action["keywords"]
            counts["keywords"] += len(action["keywords"])
        else:
            check(decision["action"] == "direct" and final == "SKIP" and isinstance(reason, str) and reason.strip(), uid)
        counts[decision["action"]] += 1
        rows.append({"id": uid, "final": final, "reason": reason})
    check((counts["direct"], counts["search_memory"]) == (537, 816), "059 action counts changed")
    return rows, {
        "source": "059 decisions and recall_sft_train, checked against archived stdin and answers",
        "request_model": MODEL, "response_model": None, "dated_version": None,
        "blind_calls": len(meta["call_sha256"]), "rows": len(rows), **counts,
        "id_context_target_and_action_matches": len(rows),
        "final": "Unchanged search_memory JSON string with people and keywords, or SKIP for direct.",
        "reason_nonnull": counts["direct"], "reason_search_memory": 0,
        "reason": "Only the original direct judgment explanation based on local dialogue and target. "
                  "It may mention emotions. The separate emotion answer is never exported. "
                  "No rationale was returned for search_memory.",
    }


def export(experiment: Path) -> dict:
    root, dest = experiment.resolve().parent, experiment.resolve() / "data"
    hashes = {}

    def source(relative, expected=None):
        path = root / relative
        hashes[str(relative)] = data.digest(path)
        check(expected is None or hashes[str(relative)] == expected, f"Checksum mismatch: {relative}")
        return path

    folder = dest.relative_to(root)
    inventory = json.loads(source(folder / "manifest.json").read_bytes())

    def inputs(name):
        path = source(folder / name, inventory["output_sha256"][name])
        return {r["id"]: r for r in read_rows(path)}

    scenes, train = inputs("scenes.jsonl"), inputs("train.jsonl")
    episodes = {r["episode"] for r in train.values()}
    check((len(train), len(episodes)) == data.SPLITS["train"], "058 training inventory changed")
    check(all(k[:6] == r["episode"] and r["order"] == i for i, (k, r) in enumerate(scenes.items())), "058 scene order")
    check(all(scenes[k.split("_U")[0]]["order"] == r["order"] and k[:6] == r["episode"]
              for k, r in train.items()), "058 target alignment")
    writes, writer_info = writer_rows(source, scenes, episodes)
    searches, retriever_info = retriever_rows(source, train)
    outputs = {"writer_sft.jsonl": writes, "retriever_sft.jsonl": searches}
    audit = {
        "train_episodes": len(episodes), "fields": ["id", "final", "reason"],
        "writer": writer_info, "retriever": retriever_info, "source_sha256": hashes,
        "code_sha256": {str(p.relative_to(Path(__file__).resolve().parents[2])): data.digest(p)
                        for p in map(Path, (__file__, data.__file__, anonymize.__file__))},
        "output_sha256": {},
    }
    for relative in (data.READER, data.SCREENPLAY):
        check(hashes[str(relative)] == inventory["source_sha256"][str(relative)], relative)
    for name, expected in inventory["code_sha256"].items():
        check(audit["code_sha256"][name] == expected, name)
    with TemporaryDirectory(dir=dest) as temp:
        staging = Path(temp)
        for name, rows in outputs.items():
            with (staging / name).open("w", encoding="utf-8") as stream:
                for row in rows:
                    line = json.dumps(row, ensure_ascii=False)
                    check(not anonymize.RESIDUAL.search(line), f"Unmasked main character: {row['id']}")
                    stream.write(line + "\n")
            audit["output_sha256"][name] = data.digest(staging / name)
        (staging / "teachers.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in [*outputs, "teachers.json"]:
            (staging / name).replace(dest / name)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True, help="Existing 058 experiment directory")
    print(json.dumps(export(parser.parse_args().experiment)["output_sha256"], indent=2))
