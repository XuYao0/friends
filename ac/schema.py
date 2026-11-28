"""Shared schemas for the emotion recognition agent.

The prototype intentionally models an online agent: each input is one utterance
plus observable context, and no API accepts future plot information.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


PLUTCHIK_LABELS: tuple[str, ...] = (
    "serenity",
    "joy",
    "ecstasy",
    "acceptance",
    "trust",
    "admiration",
    "apprehension",
    "fear",
    "terror",
    "distraction",
    "surprise",
    "amazement",
    "pensiveness",
    "sadness",
    "grief",
    "boredom",
    "disgust",
    "loathing",
    "annoyance",
    "anger",
    "rage",
    "interest",
    "anticipation",
    "vigilance",
    "neutral",
)


EMOTION_META: dict[str, dict[str, str]] = {
    "serenity": {"family": "joy", "intensity": "low", "zh": "安宁/愉悦"},
    "joy": {"family": "joy", "intensity": "medium", "zh": "高兴"},
    "ecstasy": {"family": "joy", "intensity": "high", "zh": "狂喜"},
    "acceptance": {"family": "trust", "intensity": "low", "zh": "接纳"},
    "trust": {"family": "trust", "intensity": "medium", "zh": "信任"},
    "admiration": {"family": "trust", "intensity": "high", "zh": "敬佩"},
    "apprehension": {"family": "fear", "intensity": "low", "zh": "忧虑"},
    "fear": {"family": "fear", "intensity": "medium", "zh": "恐惧"},
    "terror": {"family": "fear", "intensity": "high", "zh": "惊恐"},
    "distraction": {"family": "surprise", "intensity": "low", "zh": "分心/诧异"},
    "surprise": {"family": "surprise", "intensity": "medium", "zh": "惊讶"},
    "amazement": {"family": "surprise", "intensity": "high", "zh": "震惊"},
    "pensiveness": {"family": "sadness", "intensity": "low", "zh": "沉思/惆怅"},
    "sadness": {"family": "sadness", "intensity": "medium", "zh": "悲伤"},
    "grief": {"family": "sadness", "intensity": "high", "zh": "悲痛"},
    "boredom": {"family": "disgust", "intensity": "low", "zh": "厌烦"},
    "disgust": {"family": "disgust", "intensity": "medium", "zh": "厌恶"},
    "loathing": {"family": "disgust", "intensity": "high", "zh": "憎恶"},
    "annoyance": {"family": "anger", "intensity": "low", "zh": "烦躁"},
    "anger": {"family": "anger", "intensity": "medium", "zh": "愤怒"},
    "rage": {"family": "anger", "intensity": "high", "zh": "暴怒"},
    "interest": {"family": "anticipation", "intensity": "low", "zh": "兴趣"},
    "anticipation": {"family": "anticipation", "intensity": "medium", "zh": "期待"},
    "vigilance": {"family": "anticipation", "intensity": "high", "zh": "警觉/高度期待"},
    "neutral": {"family": "neutral", "intensity": "none", "zh": "中性/无明显情绪"},
}


@dataclass(frozen=True)
class UtteranceInput:
    """One online input item compatible with the JSONL format in task/todo.md."""

    season: int | None = None
    episode: int | None = None
    scene_id: int | None = None
    scene: str = ""
    utterance_id: int | None = None
    global_utterance_id: int | None = None
    speaker: str = ""
    utterance: str = ""
    inline_actions: list[str] = field(default_factory=list)
    raw: str = ""
    emotion: str | None = None
    reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UtteranceInput":
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in data.items() if key in allowed}
        item = cls(**values)
        if not item.speaker.strip():
            raise ValueError("utterance item requires a non-empty speaker")
        if not item.utterance.strip():
            raise ValueError("utterance item requires a non-empty utterance")
        return item

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmotionPrediction:
    """Agent output for the current utterance."""

    emotion: str
    reason: str
    evidence: list[str] = field(default_factory=list)
    observable_facts: list[str] = field(default_factory=list)
    historical_inferences: list[str] = field(default_factory=list)
    uncertain_assumptions: list[str] = field(default_factory=list)
    confidence: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmotionPrediction":
        emotion = str(data.get("emotion", "neutral")).strip().lower()
        if emotion not in PLUTCHIK_LABELS:
            emotion = "neutral"

        return cls(
            emotion=emotion,
            reason=str(data.get("reason", "")).strip(),
            evidence=[str(x) for x in data.get("evidence", [])],
            observable_facts=[str(x) for x in data.get("observable_facts", [])],
            historical_inferences=[str(x) for x in data.get("historical_inferences", [])],
            uncertain_assumptions=[str(x) for x in data.get("uncertain_assumptions", [])],
            confidence=_as_optional_float(data.get("confidence")),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["emotion_family"] = EMOTION_META[self.emotion]["family"]
        data["intensity"] = EMOTION_META[self.emotion]["intensity"]
        return data


@dataclass(frozen=True)
class AgentStepResult:
    """Complete result for one online agent step."""

    utterance: dict[str, Any]
    prediction: dict[str, Any]
    memory_used: dict[str, Any]
    memory_update: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, parsed))
