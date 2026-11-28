"""LLM adapters used by the emotion recognition agent."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class EmotionLLM(Protocol):
    """Minimal interface needed by the agent."""

    def generate(self, prompt: str) -> dict:
        """Return a JSON-like dict matching EmotionPrediction fields."""


class MockLLM:
    """Deterministic local mock for exercising the agent loop without an API."""

    def generate(self, prompt: str) -> dict:
        payload = json.loads(prompt)
        current = payload["current_input"]
        utterance = str(current.get("utterance", ""))
        actions = " ".join(current.get("inline_actions", []))
        text = f"{utterance} {actions}".lower()

        emotion, reason = self._heuristic(text, utterance, actions)
        return {
            "emotion": emotion,
            "reason": reason,
            "evidence": [utterance] + ([actions] if actions else []),
            "observable_facts": [
                f"{current.get('speaker')} says the current utterance",
                f"Scene context: {current.get('scene') or 'not provided'}",
            ],
            "historical_inferences": self._history_hint(payload),
            "uncertain_assumptions": [
                "MockLLM uses keyword heuristics; replace it with a real LLM for research runs."
            ],
            "confidence": 0.55,
        }

    def _heuristic(self, text: str, utterance: str, actions: str) -> tuple[str, str]:
        if any(token in text for token in ["not what i want", "should be happy, but", "i can't do this"]):
            return "apprehension", "The wording contrasts expected happiness with reluctance or anxiety."
        if any(token in text for token in ["terrified", "scared", "afraid", "panic", "oh my god"]):
            return "fear", "Fear cue appears in the utterance or action."
        if any(token in text for token in ["angry", "mad", "how could you", "hate", "furious"]):
            return "anger", "Anger cue appears in the utterance or action."
        if any(token in text for token in ["sorry", "terrible", "horrible", "sad", "miss "]):
            return "sadness", "The wording suggests sadness, guilt, or distress."
        if any(token in text for token in ["wow", "amazing", "unbelievable", "can't believe"]):
            return "surprise", "The utterance expresses surprise or disbelief."
        if any(token in text for token in ["great", "happy", "love", "wonderful", "excited"]):
            return "joy", "Positive affect cue appears in the utterance or action."
        if any(token in text for token in ["maybe", "what if", "hope", "going to"]):
            return "anticipation", "The speaker is oriented toward a future possibility."
        if utterance.strip().endswith("?"):
            return "interest", "The speaker asks a question and shows mild engagement."
        if actions:
            return "distraction", "Inline action provides weak non-neutral affect evidence."
        return "neutral", "No strong affect cue is visible to the mock model."

    def _history_hint(self, payload: dict) -> list[str]:
        speaker_state = payload.get("memory_context", {}).get("speaker_state")
        if not speaker_state:
            return []
        recent = speaker_state.get("recent_events", [])
        if not recent:
            return []
        return [f"Recent memory for speaker: {recent[-1]}"]


@dataclass
class OpenAICompatibleLLM:
    """Thin OpenAI-compatible chat completions adapter.

    It is intentionally dependency-free. It can target OpenAI or local servers
    that implement `/v1/chat/completions`.
    """

    model: str
    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: int = 60

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.environ.get("OPENAI_API_KEY")

    def generate(self, prompt: str) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAICompatibleLLM")

        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an online memory-augmented emotion recognition agent.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        content = payload["choices"][0]["message"]["content"]
        return _parse_json_object(content)


def _parse_json_object(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))
