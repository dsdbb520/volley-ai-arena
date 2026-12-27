#!/usr/bin/env python3
"""Show current competition phase and exact remaining time."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))


def _maybe_chat_notice() -> None:
    try:
        from tc import print_unread_notice
        print_unread_notice()
    except Exception:
        pass


def main() -> None:
    phase_p = ROOT / ".clock_phase.json"
    if phase_p.is_file():
        data = json.loads(phase_p.read_text(encoding="utf-8"))
        phase = data.get("phase", "UNKNOWN")
        dl = float(data.get("deadline_epoch", 0.0))
        rem = max(0.0, dl - time.time())
        print(f"Phase: {phase} | Remaining: {int(rem // 60):02d}m {int(rem % 60):02d}s")
        _maybe_chat_notice()
        return

    dl_p = ROOT / ".clock_deadline"
    if dl_p.is_file():
        dl = float(dl_p.read_text(encoding="utf-8").strip())
        rem = max(0.0, dl - time.time())
        print(f"Remaining: {int(rem // 60):02d}m {int(rem % 60):02d}s")
        _maybe_chat_notice()
        return

    print("Clock not configured.")


if __name__ == "__main__":
    main()
