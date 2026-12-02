"""Clean ephemeral Codex CLI transport, adapted from experiment 023."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any

_setup_lock = threading.Lock()
_launch_lock = threading.Lock()
_last_launch_mono: float | None = None


def _note_rate_limit_cooldown(cooldown_s: float = 25.0) -> None:
    """Push the shared launch gate forward when any worker observes HTTP 429."""
    global _last_launch_mono
    if cooldown_s <= 0:
        return
    with _launch_lock:
        target = time.monotonic() + cooldown_s
        if _last_launch_mono is None or _last_launch_mono < target:
            _last_launch_mono = target


def _wait_launch_slot(min_interval_s: float) -> None:
    """Enforce a minimum gap between consecutive codex subprocess launches."""
    global _last_launch_mono
    if min_interval_s <= 0:
        return
    with _launch_lock:
        now = time.monotonic()
        if _last_launch_mono is not None:
            wait_s = min_interval_s - (now - _last_launch_mono)
            if wait_s > 0:
                time.sleep(wait_s)
                now = time.monotonic()
        _last_launch_mono = now

FEATURES_OFF = [
    "shell_tool",
    "shell_snapshot",
    "plugins",
    "apps",
    "browser_use",
    "computer_use",
    "memories",
    "hooks",
    "multi_agent_v2",
    "view_image",
    "image_generation",
    "goals",
    "sleep_tool",
    "recommended_plugins",
    "executor_capability_discovery",
    "executor_capability_discovery_v2",
    "skill_catalog_deltas",
    "code_mode",
    "code_mode_only",
]

STRIPPED_ENV_KEYS = {
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "CODEX_SQLITE_HOME",
}


def prepare_shared_clean_env(run_dir: Path, system_prompt: str) -> tuple[Path, Path, Path]:
    """Create a single clean isolated CODEX_HOME reused across all stateless --ephemeral turns."""
    run_dir = Path(run_dir).resolve()
    with _setup_lock:
        auth_src = Path.home() / ".codex" / "auth.json"
        if not auth_src.is_file():
            raise FileNotFoundError(f"Missing Codex auth file: {auth_src}")
        for sub in ("tmp", "home", "codex", "work"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        auth_dst = run_dir / "codex" / "auth.json"
        if not auth_dst.exists():
            auth_dst.symlink_to(auth_src)
        # Reuse the existing installation_id & models_cache.json so every turn doesn't register a brand-new installation UUID
        for fname in ("installation_id", "models_cache.json"):
            src = Path.home() / ".codex" / fname
            dst = run_dir / "codex" / fname
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)
        role_file = run_dir / f"role_{hashlib.sha256(system_prompt.encode()).hexdigest()}.md"
        if not role_file.exists():
            role_file.write_text(system_prompt, encoding="utf-8")
        return run_dir, role_file, run_dir / "work"


def run_clean_codex(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str = "medium",
    timeout_s: int = 360,
    shared_run_dir: Path | None = None,
    min_launch_interval_s: float = 7.0,
) -> dict[str, Any]:
    _wait_launch_slot(min_launch_interval_s)
    t0 = time.monotonic()
    temp_ctx = None
    if shared_run_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="friends-step1a-")
        run_dir = Path(temp_ctx.name)
    else:
        run_dir = shared_run_dir

    try:
        run_dir, role_file, work_dir = prepare_shared_clean_env(run_dir, system_prompt)

        cmd = [
            "codex",
            "exec",
            "-C",
            str(work_dir),
            "--skip-git-repo-check",
            "--ephemeral",
            "--strict-config",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--json",
            "-m",
            model,
            "-c",
            f"model_reasoning_effort={json.dumps(reasoning_effort)}",
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="disabled"',
            "-c",
            f"model_instructions_file={json.dumps(str(role_file))}",
            "-c",
            'developer_instructions=""',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            "include_permissions_instructions=false",
            "-c",
            "include_apps_instructions=false",
            "-c",
            "include_collaboration_mode_instructions=false",
            "-c",
            "include_environment_context=false",
            "-c",
            "skills.include_instructions=false",
            "-c",
            "skills.bundled.enabled=false",
            "-c",
            "cloud.skills.enabled=false",
            "-c",
            "orchestrator.mcp.enabled=false",
            "-c",
            "agents.enabled=false",
            "-c",
            "tools.update_plan.enabled=false",
            "-c",
            "tools.experimental_request_user_input.enabled=false",
        ]
        for feat in FEATURES_OFF:
            cmd.extend(["-c", f"features.{feat}=false"])
        cmd.append("-")

        env = {k: os.environ[k] for k in os.environ
               if k not in STRIPPED_ENV_KEYS and k != "API_KEY" and not k.endswith("_API_KEY")}
        env.update(
            {
                "TMPDIR": str(run_dir / "tmp"),
                "HOME": str(run_dir / "home"),
                "CODEX_HOME": str(run_dir / "codex"),
                "CODEX_EXEC_SERVER_URL": "none",
            }
        )

        timed_out = False
        stdout_str = ""
        stderr_str = ""
        returncode = -1
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=work_dir,
            env=env,
            start_new_session=True,
        )
        try:
            stdout_str, stderr_str = proc.communicate(input=user_prompt, timeout=timeout_s)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout_str, stderr_str = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout_str, stderr_str = proc.communicate()
            returncode = -124
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    latency_s = round(time.monotonic() - t0, 3)
    raw_events: list[Any] = []
    messages: list[str] = []
    usage: dict[str, Any] = {}
    response_model: str | None = None
    event_errors: list[str] = []
    if timed_out:
        event_errors.append(f"timeout_after_{timeout_s}s")
        _note_rate_limit_cooldown(30.0)

    for line in io.StringIO(stdout_str):
        line_s = line.strip()
        if not line_s:
            continue
        try:
            ev = json.loads(line_s)
        except json.JSONDecodeError:
            raw_events.append({"_unparsed_line": line_s})
            continue
        raw_events.append(ev)
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                messages.append(item["text"])
        elif etype == "turn.completed":
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
        elif etype == "error":
            msg = str(ev.get("message") or ev)
            event_errors.append(msg)
            if "429" in msg or "Too Many Requests" in msg:
                _note_rate_limit_cooldown(25.0)
        if isinstance(ev.get("model"), str) and not response_model:
            response_model = ev["model"]

    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "latency_s": latency_s,
        "text": messages[-1] if messages else "",
        "usage": usage,
        "response_model": response_model,
        "event_errors": event_errors,
        "raw_events": raw_events,
        "stderr": stderr_str,
        "stdout": stdout_str,
    }


class ThreadSafeJsonlWriter:
    """Append and close under a common lock so a completed write is immediately resumable."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if self.path.exists():
            self._recover_interrupted_tail()

    def _recover_interrupted_tail(self):
        # Called under the run-directory lock, before workers start. Inspect only the last
        # physical line. Preserve interrupted bytes beside the journal for forensic review.
        with self.path.open("rb+") as stream:
            end = stream.seek(0, os.SEEK_END)
            if not end:
                return
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) == b"\n":
                return
            offset = end
            while offset:
                start = max(0, offset - 8192)
                stream.seek(start)
                newline = stream.read(offset - start).rfind(b"\n")
                if newline >= 0:
                    offset = start + newline + 1
                    break
                offset = start
            stream.seek(offset)
            tail = stream.read()
            try:
                json.loads(tail)
            except (UnicodeDecodeError, json.JSONDecodeError):
                fragment = self.path.with_name(f"{self.path.name}.{hashlib.sha256(tail).hexdigest()}.partial")
                fragment.write_bytes(tail)
                stream.truncate(offset)
            else:
                stream.write(b"\n")

    def write(self, row):
        line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
