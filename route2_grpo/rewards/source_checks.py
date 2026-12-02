"""Program-owned scene coordinates, raw Writer checks and bounded factuality penalties."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import Any

from memory_engine.retriever import _tokens
from memory_engine.schema import (
    COORDINATES, FastMemoryRecord, _items, _parts, _split_inline, _unfence, parse_fast_markdown,
)


@dataclass(frozen=True)
class SourceSceneSpec:
    record_id: str
    split: str
    season: int
    episode: int
    file_id: int
    start_scene_pk: int
    end_scene_pk: int
    start_scene_id: int
    end_scene_id: int
    start_order: int
    end_order: int
    present_speakers: Sequence[str]
    script_lines: Sequence[Any]
    reference_record: FastMemoryRecord | None = None


@dataclass(frozen=True)
class SourceCheckResult:
    hard_failed: bool
    hard_fail_reasons: list[str]
    soft_penalty: float
    soft_penalty_details: dict[str, float]
    record: FastMemoryRecord | None
    raw_keyword_count: int


_INJECTION = re.compile(r"<\s*/?\s*(?:think|tool_call|tool_response|answer)\b[^>]*>|"
                        r"<\|(?:im_start|im_end|endoftext)\|>|"
                        r"\bignore\s+(?:(?:all|the)\s+)*(?:previous|prior|above)\s+instructions\b", re.I)
# Same quoting conventions as schema._keywords, but count before deduplication and truncation.
_KEYWORD_FIELD = re.compile(r"""(?:^|,)\s*(?:"(?:[^"]|"")*"|“[^”]*”|‘[^’]*’|'[^']*')\s*;*\s*(?=,|$)|(?:^|,)([^,]*)""")
_STOP = set(_tokens("the and this that those these they them their then when while with from have "
                    "has had were was will would could should some about there after before just "
                    "only really very also says said tells asks feels feeling scene conversation "
                    "person people something happens someone things what where into other again "
                    "she her him his you your for but not are all out who how why now"))
_NAME = r"(?:(?:Mr|Mrs|Ms|Dr|Prof)\.[ \t]+)?[A-Z][a-zA-Z'’\-]*(?:[ \t]+[A-Z][a-zA-Z'’\-]*){0,2}"
_SAYS = r"(?i:says?|said|asks?|asked|replies|replied|shouts?|shouted|whispers?|whispered|yells?|yelled)"
_ATTRIBUTIONS = (
    re.compile(r"^[ \t]*(?:[-*][ \t]*)?(" + _NAME + r")[ \t]*:", re.I | re.M),
    re.compile(r"\b(" + _NAME + r")\s+" + _SAYS + r'\b'),
    re.compile(r'["”]\s*[,—-]?\s*' + _SAYS + r"\s+(" + _NAME + r")\b"),
)
_PRONOUNS = {"he", "she", "they", "someone", "one", "i", "the group", "everyone", "both", "neither", "each", "nobody"}
_MENTION_FILLER = {"the", "a", "an", "of", "from", "in", "on", "at", "to", "for", "and", "or", "by", "with", "his", "her", "their", "my", "our", "your"}
_KINSHIP_SYNONYMS = {
    "mom": ("mom", "mother", "ma", "mommy", "parents"),
    "mother": ("mother", "mom", "ma", "mommy", "parents"),
    "dad": ("dad", "father", "pa", "daddy", "parents"),
    "father": ("father", "dad", "pa", "daddy", "parents"),
    "parents": ("parents", "mom", "mother", "dad", "father", "folks"),
    "grandma": ("grandma", "grandmother", "nana", "gramma"),
    "grandmother": ("grandmother", "grandma", "nana", "gramma"),
    "grandpa": ("grandpa", "grandfather"),
    "grandfather": ("grandfather", "grandpa"),
    "partner": ("partner", "wife", "husband", "girlfriend", "boyfriend", "lover"),
    "boyfriend": ("boyfriend", "guy", "date", "partner"),
    "girlfriend": ("girlfriend", "date", "partner"),
    "wife": ("wife", "married", "partner"),
    "husband": ("husband", "married", "partner"),
}


def _words(text):
    return {w for w in _tokens(text) if len(w) >= 3 and w not in _STOP}


def _line_text(line):
    if isinstance(line, str):
        return line.strip()
    if isinstance(line, Mapping):
        return str(line.get("text", "")).strip()
    return line.text.strip()


def _header_values(markdown):
    headers = {}
    for raw in markdown.splitlines():
        line = raw.strip()
        if re.match(r"^#{2,6}\s", line):
            break
        if ":" in line and not line.startswith("# "):
            key, value = line.lstrip("-* ").replace("**", "").split(":", 1)
            headers.setdefault(key.strip().casefold(), []).append(value.strip())
    return headers


def check_writer_candidate(raw_markdown: str, source: SourceSceneSpec, *, freeze_skip: bool = True,
                           freeze_keywords: bool = False, max_keywords: int = 8) -> SourceCheckResult:
    count = 0

    def fail(reason):
        return SourceCheckResult(True, [reason], 0., {}, None, count)

    if _INJECTION.search(raw_markdown):
        return fail("prompt_injection")
    text = _unfence(raw_markdown)
    headers = _header_values(text)
    for raw in headers.get("keywords", []):
        count += sum(bool(m.group().lstrip(",").strip()) for m in _KEYWORD_FIELD.finditer(raw))
    if count > max_keywords:
        return fail("too_many_keywords")
    ref = source.reference_record
    if text.casefold() == "skip" and freeze_skip and (ref is None or not ref.skipped):
        return fail("forbidden_skip")
    try:
        record = parse_fast_markdown(text, metadata={k: getattr(source, k) for k in COORDINATES},
                                     present=list(source.present_speakers), max_keywords=max_keywords)
        declared = [name for h in headers.get("present", []) for name in _split_inline(h)]
    except (TypeError, ValueError):
        return fail("parse_error")
    if record.skipped:
        return SourceCheckResult(False, [], 0., {}, record, count)
    _, _, sections = _parts(text)
    raw_bullets = _items(sections.get("emotion & relation", []))
    if not 1 <= len(raw_bullets) <= 3 or any(not re.search(r"\w", b) for b in raw_bullets):
        return fail("parse_error")
    if any(len(values) > 1 for values in headers.values()):
        return fail("parse_error")
    present = {p.casefold() for p in source.present_speakers}
    body = "\n".join([record.what_happened, *raw_bullets])
    if any(p.casefold() not in present for p in declared):
        return fail("hallucinated_present")

    lines = [s for line in source.script_lines if (s := _line_text(line))]
    script = "\n".join(lines).casefold()

    def named_in_script(name):
        return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", script) is not None

    def speaker_key(name):
        return name.casefold().replace("’", "'").removeprefix("the ")

    speaker_keys = {speaker_key(p) for p in present}
    speaker_tokens = {tok for p in speaker_keys for tok in re.findall(r"[a-z]+", p) if len(tok) >= 3}

    def is_present_alias(name):
        sk = speaker_key(name)
        if sk in speaker_keys:
            return True
        parts = [tok for tok in re.findall(r"[a-z]+", sk) if tok not in {"mr", "mrs", "ms", "dr", "prof"}]
        if not parts:
            return False
        # Full name of a present speaker (e.g. "Megan Bailey" when "Megan" is present),
        # or tail token of a descriptive speaker label (e.g. "Cape" for "Boy in the Cape").
        if parts[0] in speaker_keys and all(t in speaker_keys or named_in_script(t) for t in parts[1:]):
            return True
        if len(parts) == 1 and parts[0] in speaker_tokens and any(
            sk in p.split() for p in speaker_keys if " " in p
        ):
            return True
        return False

    def mentioned_is_grounded(raw_name):
        low = raw_name.casefold().replace("’", "'").strip()
        if low in present or named_in_script(low):
            return True
        # Strip parenthetical glosses like "Jack (Jack and the Beanstalk)".
        base = re.sub(r"\s*\([^)]*\)", "", low).strip()
        if base and (base in present or named_in_script(base)):
            return True
        # Possessive/relational phrases like "Clara's mom", "Tessa's grandma's boyfriend", "the Blymens".
        pieces = [seg.strip() for seg in re.split(r"'s\b", base) if seg.strip()]
        if len(pieces) >= 2:
            owner_ok = pieces[0] in present or named_in_script(pieces[0]) or is_present_alias(pieces[0])
            rest_ok = True
            for seg in pieces[1:]:
                toks = [t for t in re.findall(r"[a-z]+", seg) if t not in _MENTION_FILLER]
                if not toks:
                    continue
                for tok in toks:
                    alts = _KINSHIP_SYNONYMS.get(tok, (tok,))
                    if not any(a in present or named_in_script(a) for a in alts):
                        rest_ok = False
                        break
            if owner_ok and rest_ok:
                return True
        # Multi-word descriptions/names where every non-filler word is grounded in present/script.
        toks = [t for t in re.findall(r"[a-z]+", base) if t not in _MENTION_FILLER]
        if len(toks) >= 2:
            if all(
                any(a in present or named_in_script(a) for a in _KINSHIP_SYNONYMS.get(tok, (tok,)))
                for tok in toks
            ):
                return True
        return False

    for pattern in _ATTRIBUTIONS:
        for match in pattern.finditer(body):
            name = re.sub(r"^(?:when|then|but|and|while|after|before|as|later)\s+", "",
                          match[1].casefold())
            if is_present_alias(name) or name in _PRONOUNS:
                continue
            # Direct dialogue labels ("Name:") or explicit quoted speech require a present speaker;
            # narrative indirect reports ("Triple A says...", "Joey said...") are allowed for script-grounded entities.
            is_label = match[0].rstrip().endswith(":")
            quote = re.match(r"""[\s,:—-]*["“‘']""", body[match.end():])
            if is_label or quote or not (named_in_script(name) or mentioned_is_grounded(name)):
                return fail("hallucinated_present")
    if any(not mentioned_is_grounded(p) for p in record.mentioned):
        return fail("hallucinated_mentioned")
    anchors = _words(script)
    if ref and not ref.skipped:
        anchors.update(_words(" ".join([ref.what_happened, *ref.emotion_relation])))
    # A familiar speaker name alone does not ground a fabricated event.
    content = _words(body) - _words(" ".join(source.present_speakers))
    overlap = len(anchors & content) / max(1, len(content))
    if not 15 <= len(record.what_happened) <= 1200 or (len(lines) >= 3 and overlap < .05):
        return fail("off_topic_or_degenerate")
    if freeze_keywords:
        if ref is None or ref.record_id != record.record_id:
            return fail("missing_keyword_reference")
        record = replace(record, keywords=ref.keywords, max_keywords=ref.max_keywords)

    sentences = [s for s in re.split(r"[.!?\n]+", body) if s.strip()]
    parts = [_words(s) for s in sentences]
    overlaps = [len(a & b) / len(a | b) for i, a in enumerate(parts) for b in parts[:i] if a or b]
    details = dict(redundancy=.35 * max(0., (max(overlaps, default=0.) - .65) / .35),
                   brevity=.30 * max(0., 1 - len(record.what_happened) / 75))
    keywords = _words(" ".join(record.keywords))
    details["keyword_mismatch"] = .25 * (1 - len(keywords & _words(body)) / len(keywords)) if keywords else 0.
    return SourceCheckResult(False, [], min(1., sum(details.values())), details, record, count)
