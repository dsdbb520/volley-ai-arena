#!/usr/bin/env python3
"""从公开逐局数据（results/*/results.json.gz）复算统一 3/1/0 积分榜，并与归档成绩核对。

统一积分口径（每局先得 7 分胜）：
  - 获胜（7 分）：+3 分
  - 惜败（5~6 分）：+1 分
  - 大败（0~4 分）：0 分
  - 得分率 = 积分 / (局数 × 3)
  - 终场综合总分 = 团队得分率 × 50% + 个人得分率 × 50%
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
VOLLEY_ROOT = HERE.parent


def read_phase(phase: str) -> Dict[str, Any]:
    path = VOLLEY_ROOT / "results" / phase / "results.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def league_pts(score: int) -> int:
    return 3 if score >= 7 else (1 if score in (5, 6) else 0)


def compute_standings(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    table: Dict[str, Dict[str, Any]] = {}
    for g in data["games"]:
        for u, v in ((g["sides"][0], g["sides"][1]), (g["sides"][1], g["sides"][0])):
            n = u["name"]
            r = table.setdefault(
                n,
                {
                    "team": n, "matches": 0, "w": 0, "close_l": 0, "big_l": 0,
                    "pts": 0, "pf": 0, "pa": 0, "diff": 0, "rate": 0.0,
                    "spikes": 0, "combo_spikes": 0, "blocks": 0, "dives": 0,
                    "faults_double": 0, "bonks": 0, "out_errors": 0, "errors": 0,
                },
            )
            p = league_pts(int(u["score"]))
            r["matches"] += 1
            r["w"] += int(p == 3)
            r["close_l"] += int(p == 1)
            r["big_l"] += int(p == 0)
            r["pts"] += p
            r["pf"] += int(u["score"])
            r["pa"] += int(v["score"])
            r["spikes"] += int(u["spikes"])
            r["combo_spikes"] += int(u["combo_spikes"])
            r["blocks"] += int(u["blocks"])
            r["dives"] += int(u["dives"])
            r["faults_double"] += int(u["faults_double"])
            r["bonks"] += int(u["bonks"])
            r["out_errors"] += int(u["out_errors"])
            r["errors"] += int(u["errors"])

    for r in table.values():
        r["max_pts"] = r["matches"] * 3
        r["diff"] = r["pf"] - r["pa"]
        r["rate"] = round(100.0 * r["pts"] / r["max_pts"], 4)

    rows = sorted(table.values(), key=lambda r: (-r["pts"], -r["diff"], -r["pf"], r["team"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


def compute_combined(final_rows: List[Dict[str, Any]], solo_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    roster = json.loads((VOLLEY_ROOT / "bots" / "roster.json").read_text(encoding="utf-8"))
    f_map = {r["team"]: r for r in final_rows}
    s_map = {r["team"]: r for r in solo_rows}
    comb: List[Dict[str, Any]] = []
    for item in roster:
        ai = item["id"]
        tid = item["team"]
        tr = f_map[tid]["rate"]
        sr = s_map[ai]["rate"]
        comb.append({
            "id": ai,
            "model": item["model"],
            "team": tid,
            "team_rate": round(tr, 4),
            "solo_rate": round(sr, 4),
            "total": round(0.5 * (tr + sr), 4),
            "solo_diff": s_map[ai]["diff"],
        })
    comb.sort(key=lambda r: (-r["total"], -r["solo_diff"], -r["solo_rate"], r["id"]))
    for rank, r in enumerate(comb, 1):
        r["rank"] = rank
    return comb


def verify_phase(phase: str) -> List[Dict[str, Any]]:
    data = read_phase(phase)
    calc = compute_standings(data)
    stored = data["standings"]
    if len(calc) != len(stored):
        raise ValueError(f"{phase}: 行数不符 {len(calc)} vs {len(stored)}")
    keys = ["rank", "team", "matches", "w", "close_l", "big_l", "pts", "max_pts", "pf", "pa", "diff", "rate",
            "spikes", "combo_spikes", "blocks", "dives", "faults_double", "bonks", "out_errors", "errors"]
    for a, b in zip(calc, stored):
        for k in keys:
            if a[k] != b[k]:
                raise ValueError(f"{phase}/{a['team']} 字段 {k} 复算不符：{a[k]} vs {b[k]}")
    return calc


def print_table(title: str, rows: List[Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'名次':>4}  {'队伍/选手':<16} {'得分率':>7}  {'积分':>7}  {'胜/惜败/大败':>11}  {'小分(净胜)':>15}  {'扣杀(配合)':>11}  {'拦网':>4}  {'鱼跃':>4}  {'撞头':>4}")
    for r in rows:
        wcl = f"{r['w']}/{r['close_l']}/{r['big_l']}"
        diff_s = f"{r['diff']:+d}"
        pfpa = f"{r['pf']}:{r['pa']}({diff_s})"
        sp = f"{r['spikes']}({r['combo_spikes']})"
        print(f"{r['rank']:>4}  {r['team']:<16} {r['rate']:>6.1f}%  {r['pts']:>3d}/{r['max_pts']:<3d}  {wcl:>11}  {pfpa:>15}  {sp:>11}  {r['blocks']:>4d}  {r['dives']:>4d}  {r['bonks']:>4d}")


def print_combined(rows: List[Dict[str, Any]]) -> None:
    print("\n=== 终场综合总榜（团队 50% + 个人 50%）===")
    print(f"{'名次':>4}  {'选手':<16} {'模型':<20} {'队伍':<7} {'团队(50%)':>9}  {'个人(50%)':>9}  {'综合总分':>8}")
    for r in rows:
        print(f"{r['rank']:>4}  {r['id']:<16} {r['model']:<20} {r['team']:<7} {r['team_rate']:>8.1f}%  {r['solo_rate']:>8.1f}%  {r['total']:>7.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["halftime", "final", "individual", "combined", "all"], default="all", nargs="?")
    ap.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    ap.add_argument("--verify", action="store_true", help="与归档 results.json.gz 逐项断言核对")
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    if args.phase in ("halftime", "all"):
        out["halftime"] = verify_phase("halftime") if args.verify else compute_standings(read_phase("halftime"))
    if args.phase in ("final", "combined", "all"):
        out["final"] = verify_phase("final") if args.verify else compute_standings(read_phase("final"))
    if args.phase in ("individual", "combined", "all"):
        out["individual"] = verify_phase("individual") if args.verify else compute_standings(read_phase("individual"))
    if args.phase in ("combined", "all"):
        out["combined"] = compute_combined(out["final"], out["individual"])

    if args.json:
        payload = out if args.phase == "all" else {args.phase: out[args.phase]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.phase in ("halftime", "all"):
        print_table("中场团队积分榜（126 局 · 统一 3/1/0 制）", out["halftime"])
    if args.phase in ("final", "all"):
        print_table("终场团队积分榜（126 局 · 占总分 50%）", out["final"])
    if args.phase in ("individual", "all"):
        print_table("终场个人积分榜（364 局 · 占总分 50%）", out["individual"])
    if args.phase in ("combined", "all"):
        print_combined(out["combined"])
    if args.verify:
        print("\n核对通过：全部逐局复算结果与归档 standings 100% 一致。")


if __name__ == "__main__":
    main()
