"""Subprocess bot sandbox adapter for 4-Independent-PlayerBot 3D Volleyball."""
from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

WORKER_CODE = r'''
import importlib.util, json, sys, traceback

bot_path = sys.argv[1]
bot_name = sys.argv[2]
arena_root = sys.argv[3]
if arena_root not in sys.path:
    sys.path.insert(0, arena_root)

spec = importlib.util.spec_from_file_location("submitted_player_bot", bot_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cls = getattr(mod, "PlayerBot", None) or getattr(mod, "VolleyBot", None)
if cls is None:
    raise RuntimeError("Bot module must define class PlayerBot")
bot = cls(bot_name, {})

out = sys.stdout
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        state = json.loads(line)
        act = bot.decide(state)
        out.write(json.dumps({"ok": True, "action": act}, separators=(",", ":")) + "\n")
    except Exception:
        out.write(json.dumps({"ok": False, "error": traceback.format_exc(limit=3)}) + "\n")
    out.flush()
'''


class BotProcess:
    """Isolated subprocess for ONE player (`PlayerBot`)."""

    def __init__(self, name: str, bot_path: Path, timeout_s: float = 0.08) -> None:
        self.name = name
        self.bot_path = Path(bot_path).resolve()
        self.timeout_s = timeout_s
        self._arena_root = str(Path(__file__).resolve().parent.parent)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", WORKER_CODE, str(self.bot_path), self.name, self._arena_root],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

    def _restart(self) -> None:
        self.close()
        self._start()

    def decide(self, state: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
        if self._proc is None or self._proc.poll() is not None:
            self._restart()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(json.dumps(state, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            self._restart()
            return None, f"write_error: {exc}"

        deadline = time.monotonic() + self.timeout_s
        fd = self._proc.stdout.fileno()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._restart()
                return None, f"timeout>{int(self.timeout_s * 1000)}ms"
            r, _, _ = select.select([fd], [], [], rem)
            if not r:
                self._restart()
                return None, f"timeout>{int(self.timeout_s * 1000)}ms"
            line = self._proc.stdout.readline()
            if not line:
                err = ""
                if self._proc.stderr is not None:
                    try:
                        err = self._proc.stderr.read().strip()[-240:]
                    except Exception:
                        pass
                self._restart()
                return None, f"bot_crashed: {err}"
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                return None, f"invalid_json: {line[:120]}"
            if msg.get("ok"):
                return msg.get("action"), None
            return None, str(msg.get("error", "unknown_bot_error"))

    def close(self) -> None:
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=0.5)
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> "BotProcess":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
