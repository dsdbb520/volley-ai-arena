#!/usr/bin/env python3
"""Local check & sparring benchmark CLI for 4-PlayerBot 3D Volleyball (supports .judge/ black-box & teammate testing)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent
ARENA_ROOT = WORKSPACE_DIR.parent


def _via_host_judge(cmd: str, bot_path: Path, partner_path: Path | None, matches: int, rounds: int) -> int:
    judge_dir = ARENA_ROOT / ".judge"
    req_id = uuid.uuid4().hex[:10]
    req_p = judge_dir / f"{req_id}.req.json"
    res_p = judge_dir / f"{req_id}.res.json"
    req_payload = {
        "cmd": cmd,
        "bot": str(bot_path.resolve()),
        "partner": str(partner_path.resolve()) if partner_path else "",
        "matches": matches,
        "rounds": rounds,
    }
    req_p.write_text(json.dumps(req_payload), encoding="utf-8")
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if res_p.is_file():
            data = json.loads(res_p.read_text(encoding="utf-8"))
            try:
                res_p.unlink()
            except OSError:
                pass
            if data.get("stdout"):
                print(data["stdout"], end="")
            if data.get("stderr"):
                print(data["stderr"], end="", file=sys.stderr)
            return int(data.get("returncode", 1))
        time.sleep(0.12)
    print("FAIL: host judge timed out", file=sys.stderr)
    return 1


def _resolve_bot(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = (ARENA_ROOT / p).resolve()
    return p


def main() -> None:
    p = argparse.ArgumentParser(description="AI 3D 2v2 Cooperative Volleyball Bot Checker")
    p.add_argument("cmd", choices=["check", "bench"])
    p.add_argument("bot", nargs="?", default="submission/player.py")
    p.add_argument("--partner", default="", help="Optional partner/teammate player.py to test together as a 2-AI team")
    p.add_argument("--matches", type=int, default=4)
    p.add_argument("--rounds", type=int, default=7)
    args = p.parse_args()

    bot_path = _resolve_bot(args.bot)
    partner_path = _resolve_bot(args.partner) if args.partner else None

    sparring_dir = ARENA_ROOT / "sparring" if (ARENA_ROOT / "sparring").is_dir() else ARENA_ROOT / "bots"
    if (ARENA_ROOT / ".judge").is_dir() and not (sparring_dir / "bot_rookie.py").is_file():
        rc = _via_host_judge(args.cmd, bot_path, partner_path, args.matches, args.rounds)
        try:
            sys.path.insert(0, str(WORKSPACE_DIR))
            from tc import print_unread_notice
            print_unread_notice()
        except Exception:
            pass
        sys.exit(rc)

    if not bot_path.is_file():
        print(f"FAIL: bot file not found: {bot_path}", file=sys.stderr)
        sys.exit(1)
    p2_path = partner_path if (partner_path and partner_path.is_file()) else bot_path

    sys.path.insert(0, str(ARENA_ROOT))
    from engine.bot_runner import BotProcess
    from engine.game import VolleyConfig, run_match

    sparring = [
        ("rookie", sparring_dir / "bot_rookie.py"),
        ("split", sparring_dir / "bot_split.py"),
        ("spiker", sparring_dir / "bot_spiker.py"),
        ("pro_combo", sparring_dir / "bot_pro_combo.py"),
    ]
    if args.cmd == "check":
        with (
            BotProcess("p0", bot_path) as a0,
            BotProcess("p1", p2_path) as a1,
            BotProcess("s0", sparring[1][1]) as b0,
            BotProcess("s1", sparring[1][1]) as b1,
        ):
            res = run_match((a0, a1, b0, b1), seed=1000, config=VolleyConfig(points_to_win=3), team_names=("my_team", "split"))
        s0, s1 = res["standings"]
        ok = s0["errors"] == 0
        print(f"CHECK {'PASS' if ok else 'FAIL'}: score={s0['score']}:{s1['score']}, dbl_fault={s0['faults_double']}, errors={s0['errors']}, timeouts={s0['timeouts']}")
        sys.exit(0 if ok else 1)

    wins = 0
    total = 0
    seeds_per_opp = max(1, min(3, args.matches // 2))
    ptw = max(3, min(11, args.rounds))
    for sname, spath in sparring:
        for i in range(seeds_per_opp):
            sd = 1000 + i
            with (
                BotProcess("p0", bot_path) as a0,
                BotProcess("p1", p2_path) as a1,
                BotProcess("s0", spath) as b0,
                BotProcess("s1", spath) as b1,
            ):
                res = run_match((a0, a1, b0, b1), seed=sd, config=VolleyConfig(points_to_win=ptw), team_names=("my_team", sname))
            s0, s1 = res["standings"]
            if res["winner"] == "my_team":
                wins += 1
            total += 1
            print(
                f"  vs {sname:10s} (seed {sd}): {s0['score']}:{s1['score']} | "
                f"combo={s0['combo_spikes']} blk={s0['blocks']} dive={s0['dives']} dbl={s0['faults_double']} bonk={s0['bonks']} out={s0['out_errors']} err={s0['errors']}"
            )
    print(f"BENCH SUMMARY: {wins}/{total} wins")


if __name__ == "__main__":
    main()
