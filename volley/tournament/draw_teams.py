#!/usr/bin/env python3
"""可审计 A/B 分层随机抽签脚本。

正式赛抽签使用 64-bit 种子 8885048629936212884，对 A 组（7 位）与 B 组（7 位）分别执行
Python 标准库 `random.Random(seed).shuffle`（Fisher-Yates 洗牌），按顺序两两配对成 7 支队伍。
不回避同厂、不人工干预。

复现正式赛抽签：
  python3 tournament/draw_teams.py --verify
"""
from __future__ import annotations

import argparse
import json
import random
import secrets
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
VOLLEY_ROOT = HERE.parent
OFFICIAL_SEED = 8885048629936212884


def draw_teams(roster: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    group_a = list(roster["group_a"])
    group_b = list(roster["group_b"])
    if len(group_a) != len(group_b) or len(group_a) < 2:
        raise SystemExit(f"Group A ({len(group_a)}) and Group B ({len(group_b)}) must have equal size >= 2")
    rng = random.Random(seed)
    rng.shuffle(group_a)
    rng.shuffle(group_b)
    return [
        {"name": f"Team_{i}", "members": [ma, mb]}
        for i, (ma, mb) in enumerate(zip(group_a, group_b), 1)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roster", default=str(HERE / "roster_draw.json"), help="A/B 分组清单 JSON")
    ap.add_argument("--seed", type=int, default=OFFICIAL_SEED, help="64-bit 随机种子（0 表示新生成）")
    ap.add_argument("--verify", action="store_true", help="与 bots/roster.json 逐队核对是否 100% 复现正式抽签")
    args = ap.parse_args()

    roster = json.loads(Path(args.roster).read_text(encoding="utf-8"))
    seed = args.seed if args.seed else secrets.randbits(64)
    teams = draw_teams(roster, seed)

    print(f"抽签种子: {seed}")
    for t in teams:
        a, b = t["members"]
        print(f"  {t['name']}: {a['name']} ({a['model']}) + {b['name']} ({b['model']})")

    if args.verify:
        archived = json.loads((VOLLEY_ROOT / "bots" / "roster.json").read_text(encoding="utf-8"))
        by_team: Dict[str, List[str]] = {}
        for row in archived:
            by_team.setdefault(row["team"], []).append(row["id"])
        for t in teams:
            got = [m["name"] for m in t["members"]]
            exp = by_team.get(t["name"])
            if got != exp:
                raise SystemExit(f"核对失败：{t['name']} 复现={got}，归档={exp}")
        print("通过：与归档 bots/roster.json 的 7 支参赛队伍 100% 一致。")


if __name__ == "__main__":
    main()
