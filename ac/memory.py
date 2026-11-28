"""In-memory state for the online emotion recognition agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ac.schema import EmotionPrediction, UtteranceInput


@dataclass
class PersonState:
    """Broad character state schema from task/todo.md."""

    name: str
    goals: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    behavior_patterns: list[str] = field(default_factory=list)
    interpretation_patterns: list[str] = field(default_factory=list)
    traits_or_notes: list[str] = field(default_factory=list)
    relationships: dict[str, str] = field(default_factory=dict)

    def compact(self, max_items: int = 5) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, list):
                data[key] = value[-max_items:]
        return data


@dataclass
class EventMemory:
    """A compressed or current event entry."""

    time: str
    location: str
    characters: list[str]
    action: str
    known_scope: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentMemory:
    """Online memory; all updates must happen after a prediction step."""

    people: dict[str, PersonState] = field(default_factory=dict)
    current_events: list[EventMemory] = field(default_factory=list)
    compressed_events: list[EventMemory] = field(default_factory=list)
    max_current_events: int = 8
    max_recent_events_per_person: int = 8

    def retrieve_context(self, item: UtteranceInput) -> dict[str, Any]:
        """Return memory available before predicting the current utterance."""

        speaker_state = self.people.get(item.speaker)
        return {
            "speaker_state": speaker_state.compact() if speaker_state else None,
            "recent_current_events": [event.to_dict() for event in self.current_events[-5:]],
            "compressed_events": [event.to_dict() for event in self.compressed_events[-5:]],
            "known_characters": sorted(self.people.keys()),
        }

    def update(
        self,
        item: UtteranceInput,
        prediction: EmotionPrediction,
        *,
        gold_emotion: str | None = None,
        gold_reason: str | None = None,
        use_label_feedback: bool = False,
    ) -> dict[str, Any]:
        """Update memory after prediction.

        In the main online setting, only observable input and the agent's own
        prediction are used. In the supervised ablation, gold feedback can be
        injected explicitly and separately.
        """

        person = self.people.setdefault(item.speaker, PersonState(name=item.speaker))
        time = _format_time(item)
        location = item.scene or "unknown scene"
        action = _event_action(item, prediction, gold_emotion, use_label_feedback)
        event = EventMemory(
            time=time,
            location=location,
            characters=[item.speaker],
            action=action,
            known_scope="observable_so_far",
        )

        self.current_events.append(event)
        compressed_now = self._compress_if_needed()
        self._update_person_state(
            person,
            item,
            prediction,
            gold_emotion=gold_emotion,
            gold_reason=gold_reason,
            use_label_feedback=use_label_feedback,
        )

        return {
            "updated_person": person.compact(),
            "added_current_event": event.to_dict(),
            "compressed_events_added": [event.to_dict() for event in compressed_now],
            "feedback_mode": "label_feedback" if use_label_feedback else "no_label_feedback",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "people": {name: state.compact(max_items=99) for name, state in self.people.items()},
            "current_events": [event.to_dict() for event in self.current_events],
            "compressed_events": [event.to_dict() for event in self.compressed_events],
        }

    def _compress_if_needed(self) -> list[EventMemory]:
        if len(self.current_events) <= self.max_current_events:
            return []

        overflow = self.current_events[: -self.max_current_events]
        self.current_events = self.current_events[-self.max_current_events :]
        speakers = sorted({name for event in overflow for name in event.characters})
        summary = "; ".join(event.action for event in overflow)
        compressed = EventMemory(
            time=f"{overflow[0].time}..{overflow[-1].time}",
            location=overflow[-1].location,
            characters=speakers,
            action=f"Compressed prior events: {summary}",
            known_scope="compressed_from_observed_history",
        )
        self.compressed_events.append(compressed)
        return [compressed]

    def _update_person_state(
        self,
        person: PersonState,
        item: UtteranceInput,
        prediction: EmotionPrediction,
        *,
        gold_emotion: str | None,
        gold_reason: str | None,
        use_label_feedback: bool,
    ) -> None:
        emotion_source = gold_emotion if use_label_feedback and gold_emotion else prediction.emotion
        reason_source = gold_reason if use_label_feedback and gold_reason else prediction.reason

        person.recent_events.append(
            f"{_format_time(item)} said: {item.utterance} | inferred emotion: {emotion_source}"
        )
        person.recent_events = person.recent_events[-self.max_recent_events_per_person :]

        if item.inline_actions:
            _append_unique(
                person.behavior_patterns,
                f"Observable actions near speech: {'; '.join(item.inline_actions)}",
                limit=8,
            )

        if reason_source:
            _append_unique(person.interpretation_patterns, reason_source, limit=8)


def _format_time(item: UtteranceInput) -> str:
    parts = []
    if item.season is not None:
        parts.append(f"S{item.season}")
    if item.episode is not None:
        parts.append(f"E{item.episode}")
    if item.scene_id is not None:
        parts.append(f"scene {item.scene_id}")
    if item.global_utterance_id is not None:
        parts.append(f"u{item.global_utterance_id}")
    return " ".join(parts) or "current"


def _event_action(
    item: UtteranceInput,
    prediction: EmotionPrediction,
    gold_emotion: str | None,
    use_label_feedback: bool,
) -> str:
    source = "gold emotion" if use_label_feedback and gold_emotion else "predicted emotion"
    emotion = gold_emotion if use_label_feedback and gold_emotion else prediction.emotion
    actions = f" Inline actions: {'; '.join(item.inline_actions)}" if item.inline_actions else ""
    return f"{item.speaker} said \"{item.utterance}\". {source}: {emotion}.{actions}"


def _append_unique(items: list[str], value: str, *, limit: int) -> None:
    normalized = value.strip()
    if not normalized:
        return
    if normalized in items:
        items.remove(normalized)
    items.append(normalized)
    del items[:-limit]
