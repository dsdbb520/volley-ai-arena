#!/usr/bin/env python3
"""用你的 Python 球员程序一键挑战 14 位 AI 个人队 + 4 档陪练（跨平台零编译）。

用法（在 volley/ 目录下运行）：
  python3 challenge.py                                     用起步模板 workspace/bot_template.py 试跑
  python3 challenge.py 我的bot.py                          双开挑战全部 14 位 AI 个人队 + 4 档陪练（每对手 2 种子）
  python3 challenge.py 我的bot.py --partner 搭档bot.py     指定两份独立程序组成个人队挑战
  python3 challenge.py 我的bot.py --full                   每对手 4 种子（与正式个人赛完全同规格，共 72 局）

接口与规则见 workspace/RULES.md、workspace/bot_template.py。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

VOLLEY_ROOT = Path(__file__).resolve().parent
if str(VOLLEY_ROOT) not in sys.path:
    sys.path.insert(0, str(VOLLEY_ROOT))

from engine.runner import TeamEntry, _run_team_match  # noqa: E402

SPARRING = [
    ("ref_rookie", "sparring/bot_rookie.py"),
    ("ref_split", "sparring/bot_split.py"),
    ("ref_spiker", "sparring/bot_spiker.py"),
    ("ref_pro_combo", "sparring/bot_pro_combo.py"),
]


def league_pts(score: int) -> int:
    return 3 if score >= 7 else (1 if score in (5, 6) else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bot", nargs="?", default="workspace/bot_template.py", help="你的 player.py 路径")
    ap.add_argument("--partner", default="", help="可选：个人队搭档 partner.py（不填则双开主程序）")
    ap.add_argument("--full", action="store_true", help="每对手 4 种子（与正式个人赛相同；默认 2 种子）")
    ap.add_argument("--seeds", type=int, default=0, help="自定义每对手种子数（覆盖默认与 --full）")
    ap.add_argument("--workers", type=int, default=4, help="并行进程数")
    ap.add_argument("--timeout", type=float, default=0.08, help="每步超时秒数（赛时 0.08s）")
    ap.add_argument("--no-sparring", action="store_true", help="只挑战 14 位 AI 个人队，不打 4 档陪练")
    args = ap.parse_args()

    p1 = Path(args.bot)
    if not p1.is_absolute():
        p1 = (VOLLEY_ROOT / p1).resolve() if (VOLLEY_ROOT / p1).is_file() else p1.resolve()
    if not p1.is_file():
        raise SystemExit(f"找不到选手程序：{args.bot}")

    if args.partner:
        p2 = Path(args.partner)
        if not p2.is_absolute():
            p2 = (VOLLEY_ROOT / p2).resolve() if (VOLLEY_ROOT / p2).is_file() else p2.resolve()
        if not p2.is_file():
            raise SystemExit(f"找不到搭档程序：{args.partner}")
    else:
        p2 = p1

    roster = json.loads((VOLLEY_ROOT / "bots" / "roster.json").read_text(encoding="utf-8"))
    with gzip.open(VOLLEY_ROOT / "results" / "individual" / "results.json.gz", "rt", encoding="utf-8") as f:
        ind_data = json.load(f)

    n_seeds = args.seeds if args.seeds > 0 else (4 if args.full else 2)
    challenger = TeamEntry("YOU", "YOU_0", p1, "YOU_1", p2)

    opponents: List[Tuple[str, str, bool, TeamEntry]] = []
    for row in roster:
        ai = row["id"]
        opponents.append((
            ai,
            row["model"],
            True,
            TeamEntry(
                ai,
                ai, VOLLEY_ROOT / row["half2_player_src"],
                f"{ai}_P2", VOLLEY_ROOT / row["half2_partner_src"],
            ),
        ))
    if not args.no_sparring:
        for sname, srel in SPARRING:
            sp = VOLLEY_ROOT / srel
            opponents.append((sname, f"陪练 {sname}", False, TeamEntry(sname, sname, sp, f"{sname}_2", sp)))

    jobs: List[Tuple[TeamEntry, TeamEntry, int, int, float, bool]] = []
    meta: List[Tuple[str, bool, bool]] = []
    for opp_id, _, is_ai, entry in opponents:
        for i in range(n_seeds):
            seed = 1000 + i
            ta, tb = (challenger, entry) if i % 2 == 0 else (entry, challenger)
            jobs.append((ta, tb, seed, 7, args.timeout, False))
            meta.append((opp_id, is_ai, i % 2 == 0))

    print(f"开始挑战：{p1.name}" + (f" + {p2.name}" if p2 != p1 else "（双开）"))
    print(f"对手：{len(opponents)} 支 × {n_seeds} 种子 = {len(jobs)} 局（并行 {args.workers}，超时 {args.timeout*1000:.0f}ms/步）\n")

    t0 = time.time()
    by_opp: Dict[str, Dict[str, int]] = {oid: {"w": 0, "cl": 0, "bl": 0, "pts": 0, "pf": 0, "pa": 0, "err": 0} for oid, _, _, _ in opponents}
    ai_totals = {"m": 0, "w": 0, "cl": 0, "bl": 0, "pts": 0, "pf": 0, "pa": 0, "err": 0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for (opp_id, is_ai, you_left), res in zip(meta, ex.map(_run_team_match, jobs)):
            s0, s1 = res["standings"]
            su, sv = (s0, s1) if you_left else (s1, s0)
            p = league_pts(int(su["score"]))
            st = by_opp[opp_id]
            st["w"] += int(p == 3)
            st["cl"] += int(p == 1)
            st["bl"] += int(p == 0)
            st["pts"] += p
            st["pf"] += int(su["score"])
            st["pa"] += int(sv["score"])
            st["err"] += int(su["errors"])
            if is_ai:
                ai_totals["m"] += 1
                ai_totals["w"] += int(p == 3)
                ai_totals["cl"] += int(p == 1)
                ai_totals["bl"] += int(p == 0)
                ai_totals["pts"] += p
                ai_totals["pf"] += int(su["score"])
                ai_totals["pa"] += int(sv["score"])
                ai_totals["err"] += int(su["errors"])

    print(f"{'对手':<20} {'战绩(胜/惜/败)':>13}  {'积分':>7}  {'小分':>9}  {'我方异常':>6}")
    for opp_id, label, _, _ in opponents:
        st = by_opp[opp_id]
        rec = f"{st['w']}/{st['cl']}/{st['bl']}"
        pts_s = f"{st['pts']}/{n_seeds*3}"
        sc_s = f"{st['pf']}:{st['pa']}"
        print(f"{label:<20} {rec:>13}  {pts_s:>7}  {sc_s:>9}  {st['err']:>6d}")

    rate = 100.0 * ai_totals["pts"] / max(1, ai_totals["m"] * 3)
    higher = sum(1 for r in ind_data["standings"] if r["rate"] > rate)
    ref_rank = higher + 1
    print(
        f"\n对 14 位 AI 个人队合计：{ai_totals['w']} 胜 / {ai_totals['cl']} 惜败 / {ai_totals['bl']} 大败，"
        f"积分 {ai_totals['pts']}/{ai_totals['m']*3}（得分率 {rate:.1f}%），"
        f"小分 {ai_totals['pf']}:{ai_totals['pa']}，异常 {ai_totals['err']}，耗时 {time.time()-t0:.1f}s。"
    )
    print(f"按个人榜得分率口径，你的参考位置约在 14 位 AI 中的第 {ref_rank} / 15 位（仅作横向参考）。")


if __name__ == "__main__":
    main()
