"""Prompt construction for emotion reasoning."""

from __future__ import annotations

import json
from typing import Any

from ac.schema import PLUTCHIK_LABELS, UtteranceInput


def build_emotion_prompt(item: UtteranceInput, memory_context: dict[str, Any]) -> str:
    """Build the reasoning prompt for one online prediction step."""

    payload = {
        "task": "Predict the speaker's true emotion for the current utterance.",
        "online_constraint": (
            "Use only the current utterance, observable context, and memory that was "
            "built from previous inputs. Do not assume future plot information."
        ),
        "label_space": list(PLUTCHIK_LABELS),
        "output_contract": {
            "emotion": "one label from label_space",
            "reason": "short explanation supporting the label",
            "evidence": ["context snippets used"],
            "observable_facts": ["facts directly visible in current or prior inputs"],
            "historical_inferences": ["inferences from accumulated memory"],
            "uncertain_assumptions": ["hypotheses that are not directly proven"],
            "confidence": "float from 0 to 1",
        },
        "current_input": item.to_dict(),
        "memory_context": memory_context,
        "important_instruction": (
            "Distinguish observable facts, history-based inferences, and uncertain "
            "assumptions. The target is the speaker's true emotion, not only the "
            "surface wording or the listener's perception."
        ),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
