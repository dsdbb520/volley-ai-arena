#!/usr/bin/env python3
"""Lightweight Team Chat CLI (tc.py) for 2v2 AI Tactical Meeting & In-Match Coordination.

Commands:
  python3 workspace/tc.py say "我建议我守后排，msg低2位表示接一传"
  python3 workspace/tc.py inbox
  python3 workspace/tc.py history
  python3 workspace/tc.py wait [--timeout 60]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_DIR = Path(__file__).resolve().parent
PLAYER_ROOT = WORKSPACE_DIR.parent


def _judge_call(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    judge_dir = PLAYER_ROOT / ".judge"
    if not judge_dir.is_dir():
        return None
    req_id = f"tc_{uuid.uuid4().hex[:10]}"
    req_p = judge_dir / f"{req_id}.req.json"
    res_p = judge_dir / f"{req_id}.res.json"
    req_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if res_p.is_file():
            data = json.loads(res_p.read_text(encoding="utf-8"))
            try:
                res_p.unlink()
            except OSError:
                pass
            return data
        time.sleep(0.08)
    raise SystemExit("tc.py: host judge chat bridge timed out")


def _resolve_room() -> Tuple[Path, str, Path]:
    cfg_path = PLAYER_ROOT / ".team_chat.json"
    if not cfg_path.is_file():
        raise SystemExit("tc.py: .team_chat.json not found (not running in a team league workspace)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    room_file = Path(cfg["chat_file"])
    sender = str(cfg["sender"])
    cursor_file = PLAYER_ROOT / ".tc_cursor"
    return room_file, sender, cursor_file


def _read_messages(room_file: Path) -> List[Dict[str, Any]]:
    jres = _judge_call({"cmd": "tc_read"})
    if jres is not None:
        return list(jres.get("messages", []))
    if not room_file.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in room_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _get_cursor(cursor_file: Path) -> int:
    if not cursor_file.is_file():
        return 0
    try:
        return int(cursor_file.read_text(encoding="utf-8").strip())
    except ValueError:
        return 0


def _set_cursor(cursor_file: Path, val: int) -> None:
    cursor_file.write_text(f"{val}\n", encoding="utf-8")


def print_unread_notice() -> None:
    """Print a non-destructive notice if teammate or host sent unread messages."""
    try:
        if not (PLAYER_ROOT / ".team_chat.json").is_file():
            return
        room_file, sender, cursor_file = _resolve_room()
        msgs = _read_messages(room_file)
        cur = _get_cursor(cursor_file)
        unread = [m for m in msgs[cur:] if m.get("sender") != sender]
        if unread:
            print(f"💬 [队聊提醒] 你有 {len(unread)} 条未读队友/主办方消息，请运行 `python3 workspace/tc.py inbox` 查看！")
    except Exception:
        pass


def _fmt_msg(m: Dict[str, Any]) -> str:
    ts = m.get("ts_str", "")
    who = m.get("sender", "?")
    text = m.get("text", "")
    return f"[{ts}] {who}: {text}"


def append_message(room_file: Path, sender: str, text: str, kind: str = "chat") -> Dict[str, Any]:
    room_file.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": round(time.time(), 2),
        "ts_str": time.strftime("%H:%M:%S"),
        "sender": sender,
        "kind": kind,
        "text": text.strip(),
    }
    with open(room_file, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description="2v2 Team Chat CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("say", help="Send a message to your teammate")
    ps.add_argument("text", nargs="+")

    sub.add_parser("inbox", help="Read unread messages from teammate and host")
    sub.add_parser("history", help="Show full team chat history")

    pw = sub.add_parser("wait", help="Wait for new message from teammate or host")
    pw.add_argument("--timeout", type=float, default=45.0)

    args = p.parse_args()
    room_file, sender, cursor_file = _resolve_room()

    if args.cmd == "say":
        text = " ".join(args.text).strip()
        if not text:
            raise SystemExit("Empty message ignored.")
        jres = _judge_call({"cmd": "tc_say", "text": text})
        if jres is not None:
            rec = jres.get("rec", {})
            _set_cursor(cursor_file, int(jres.get("count", 0)))
        else:
            rec = append_message(room_file, sender, text)
            msgs = _read_messages(room_file)
            _set_cursor(cursor_file, len(msgs))
        print(f"Sent: {_fmt_msg(rec)}")
        return

    if args.cmd == "history":
        msgs = _read_messages(room_file)
        if not msgs:
            print("(尚无队聊记录)")
        else:
            for m in msgs:
                print(_fmt_msg(m))
        _set_cursor(cursor_file, len(msgs))
        return

    if args.cmd == "inbox":
        msgs = _read_messages(room_file)
        cur = _get_cursor(cursor_file)
        unread = msgs[cur:]
        if not unread:
            print("(无新消息)")
        else:
            for m in unread:
                print(_fmt_msg(m))
        _set_cursor(cursor_file, len(msgs))
        return

    if args.cmd == "wait":
        deadline = time.time() + max(1.0, min(180.0, args.timeout))
        cur = _get_cursor(cursor_file)
        while True:
            msgs = _read_messages(room_file)
            unread = [m for m in msgs[cur:] if m.get("sender") != sender]
            if unread:
                for m in msgs[cur:]:
                    print(_fmt_msg(m))
                _set_cursor(cursor_file, len(msgs))
                return
            if time.time() >= deadline:
                print("(等待超时，暂无新消息)")
                return
            time.sleep(0.5)


if __name__ == "__main__":
    main()
