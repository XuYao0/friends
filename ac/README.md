# Emotion Recognition Agent Prototype

> Historical Python prototype. The active TypeScript rewrite is documented in `../README.md`; it does not use this prototype's memory scheme or label taxonomy.

This directory contains a minimal online emotion recognition agent prototype based on `task/todo.md`.

It is an agent loop, not a data annotation script:

1. Receive one utterance plus observable context.
2. Retrieve memory built only from previous utterances.
3. Build an emotion reasoning prompt.
4. Predict the speaker's true emotion.
5. Update in-memory character and event memory after prediction.

Run the mock demo:

```bash
python -m ac.demo --input ac/examples/mock_utterances.jsonl --dump-memory
```

Use the OpenAI-compatible adapter:

```bash
OPENAI_API_KEY=... python -m ac.demo \
  --llm openai-compatible \
  --model gpt-4.1-mini \
  --input ac/examples/mock_utterances.jsonl
```

Use supervised memory feedback ablation:

```bash
python -m ac.demo --feedback label --input your_labeled_utterances.jsonl
```

The input JSONL format is compatible with the utterance-level schema in `task/todo.md`.
