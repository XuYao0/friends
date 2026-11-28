"""Small shared I/O and accounting primitives for threaded runs."""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from .llm import LLMResponse


class JsonLines:
    def __init__(self, path: Path, *, append: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = Lock()
        if append:
            # Repair an interrupted last write, preserving a complete unterminated JSON row.
            with path.open("a+b") as stream:
                end = stream.tell()
                if not end:
                    return
                stream.seek(-1, 2)
                if stream.read() == b"\n":
                    return
                start = end
                while start:
                    size = min(8192, start)
                    start -= size
                    stream.seek(start)
                    offset = stream.read(size).rfind(b"\n")
                    if offset >= 0:
                        start += offset + 1
                        break
                stream.seek(start)
                try:
                    json.loads(stream.read())
                except (ValueError, UnicodeDecodeError):
                    stream.truncate(start)
                else:
                    stream.write(b"\n")
        else:
            path.write_bytes(b"")

    def write(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)

    def rows(self):
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


@dataclass
class CallStats:
    usage: Counter = field(default_factory=Counter)
    response_models: set[str] = field(default_factory=set)

    def add(self, response: LLMResponse) -> None:
        self.usage.update(response.usage)
        self.response_models.add(response.model)

    def fields(self) -> dict:
        return {"usage": dict(self.usage), "response_models": sorted(self.response_models)}
