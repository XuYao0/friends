"""Online memory-augmented emotion recognition agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ac.llm import EmotionLLM
from ac.memory import AgentMemory
from ac.prompts import build_emotion_prompt
from ac.schema import AgentStepResult, EmotionPrediction, UtteranceInput


class EmotionRecognitionAgent:
    """Predicts true speaker emotion while incrementally maintaining memory."""

    def __init__(
        self,
        llm: EmotionLLM,
        *,
        memory: AgentMemory | None = None,
        use_label_feedback: bool = False,
    ) -> None:
        self.llm = llm
        self.memory = memory or AgentMemory()
        self.use_label_feedback = use_label_feedback

    def step(self, item: UtteranceInput | dict) -> AgentStepResult:
        utterance = item if isinstance(item, UtteranceInput) else UtteranceInput.from_dict(item)

        memory_used = self.memory.retrieve_context(utterance)
        prompt = build_emotion_prompt(utterance, memory_used)
        prediction = EmotionPrediction.from_dict(self.llm.generate(prompt))
        memory_update = self.memory.update(
            utterance,
            prediction,
            gold_emotion=utterance.emotion,
            gold_reason=utterance.reason,
            use_label_feedback=self.use_label_feedback,
        )

        return AgentStepResult(
            utterance=utterance.to_dict(),
            prediction=prediction.to_dict(),
            memory_used=memory_used,
            memory_update=memory_update,
        )

    def run(self, items: Iterable[UtteranceInput | dict]) -> list[AgentStepResult]:
        return [self.step(item) for item in items]


def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return records
