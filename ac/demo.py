"""CLI demo for the emotion recognition agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ac.agent import EmotionRecognitionAgent, load_jsonl
from ac.llm import MockLLM, OpenAICompatibleLLM


DEFAULT_INPUT = Path(__file__).parent / "examples" / "mock_utterances.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the online memory-augmented emotion recognition agent."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input JSONL utterance file.")
    parser.add_argument("--llm", choices=["mock", "openai-compatible"], default="mock")
    parser.add_argument("--model", default="gpt-4.1-mini", help="Model for openai-compatible mode.")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument(
        "--feedback",
        choices=["none", "label"],
        default="none",
        help="Whether memory update can use gold emotion/reason fields.",
    )
    parser.add_argument("--dump-memory", action="store_true", help="Print final memory after results.")
    args = parser.parse_args()

    llm = (
        MockLLM()
        if args.llm == "mock"
        else OpenAICompatibleLLM(model=args.model, base_url=args.base_url)
    )
    agent = EmotionRecognitionAgent(llm, use_label_feedback=args.feedback == "label")

    for record in load_jsonl(args.input):
        result = agent.step(record).to_dict()
        print(json.dumps(result, ensure_ascii=False))

    if args.dump_memory:
        print(json.dumps({"final_memory": agent.memory.to_dict()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
