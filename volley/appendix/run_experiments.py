#!/usr/bin/env python3
"""复现赛后 4 项对照实验（共 266 场，不计入正式成绩）。

1. teammate_civil_war：从正式个人赛结果提取 7 对原队友之间的直接交锋。
2. half2_vs_half1：7 支队伍的下半场终版阵容 vs 各自上半场中场阵容（7 队 × 10 局 = 70 局）。
3. ablation_solo_vs_team：7 支队伍 A+A vs A+B vs B+B 消融对照（7 队 × 3 阵容 × 4 参照队 × 2 种子 = 168 局）。
4. court_heatmaps：14 位 AI 个人队对固定参照队（Team_2 上半场）的真实 8×8 球场站位热图（14 × 2 = 28 局）。

在 volley/ 目录下运行：
  python3 appendix/run_experiments.py --out out/experiments.json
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

HERE = Path(__file__).resolve().parent
VOLLEY_ROOT = HERE.parent
if str(VOLLEY_ROOT) not in sys.path:
    sys.path.insert(0, str(VOLLEY_ROOT))

from engine.runner import TeamEntry, _run_team_match  # noqa: E402

H1_DIR = VOLLEY_ROOT / "bots" / "half1"
H2_DIR = VOLLEY_ROOT / "bots" / "half2"

TEAMS: List[Tuple[str, str, str]] = [
    ("Team_1", "deepseek_flash", "glm_54"),
    ("Team_2", "gpt_sol", "hy4"),
    ("Team_3", "gemini_neon", "grok_47"),
    ("Team_4", "claude_opus", "minimax_m4"),
    ("Team_5", "gpt_astra", "kimi_k31"),
    ("Team_6", "doubao_seed", "step_5"),
    ("Team_7", "gemini_carbon", "claude_haiku"),
]


def _h1(ai: str) -> Path:
    return H1_DIR / f"{ai}.py"


def _h2_player(ai: str) -> Path:
    return H2_DIR / ai / "player.py"


def _h2_partner(ai: str) -> Path:
    p = H2_DIR / ai / "partner.py"
    return p if p.is_file() else _h2_player(ai)


def extract_teammate_civil_war() -> List[Dict[str, Any]]:
    with gzip.open(VOLLEY_ROOT / "results" / "individual" / "results.json.gz", "rt", encoding="utf-8") as f:
        solo = json.load(f)
    out = []
    for tname, a, b in TEAMS:
        wa = wb = pa = pb = 0
        for g in solo["games"]:
            s0, s1 = g["sides"]
            if {s0["name"], s1["name"]} != {a, b}:
                continue
            sa, sb = (s0, s1) if s0["name"] == a else (s1, s0)
            pa += int(sa["score"])
            pb += int(sb["score"])
            if sa["won"]:
                wa += 1
            elif sb["won"]:
                wb += 1
        out.append({"team": tname, "a": a, "b": b, "wins_a": wa, "wins_b": wb, "pts_a": pa, "pts_b": pb})
    return out


def run_half2_vs_half1(workers: int = 8) -> List[Dict[str, Any]]:
    jobs = []
    meta = []
    for tname, a, b in TEAMS:
        t_h2 = TeamEntry(f"{tname}_H2", a, _h2_player(a), b, _h2_player(b))
        t_h1 = TeamEntry(f"{tname}_H1", a, _h1(a), b, _h1(b))
        for i in range(10):
            seed = 7000 + i
            ta, tb = (t_h2, t_h1) if i % 2 == 0 else (t_h1, t_h2)
            jobs.append((ta, tb, seed, 7, 0.12, False))
            meta.append((tname, i % 2 == 0))

    agg = {t: {"team": t, "h2_wins": 0, "h1_wins": 0, "h2_pts": 0, "h1_pts": 0} for t, _, _ in TEAMS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for (tname, h2_is_0), res in zip(meta, ex.map(_run_team_match, jobs)):
            s0, s1 = res["standings"]
            sh2, sh1 = (s0, s1) if h2_is_0 else (s1, s0)
            agg[tname]["h2_pts"] += int(sh2["score"])
            agg[tname]["h1_pts"] += int(sh1["score"])
            if sh2["won"]:
                agg[tname]["h2_wins"] += 1
            elif sh1["won"]:
                agg[tname]["h1_wins"] += 1
    out = []
    for tname, a, b in TEAMS:
        row = agg[tname]
        row["a"] = a
        row["b"] = b
        row["h2_win_pct"] = round(row["h2_wins"] / 10.0 * 100.0, 1)
        out.append(row)
    return out


def run_ablation_solo_vs_team(workers: int = 8) -> List[Dict[str, Any]]:
    gauntlet = [
        TeamEntry("G_T4", "claude_opus", _h1("claude_opus"), "minimax_m4", _h1("minimax_m4")),
        TeamEntry("G_T2", "gpt_sol", _h1("gpt_sol"), "hy4", _h1("hy4")),
        TeamEntry("G_T3", "gemini_neon", _h1("gemini_neon"), "grok_47", _h1("grok_47")),
        TeamEntry("G_T7", "gemini_carbon", _h1("gemini_carbon"), "claude_haiku", _h1("claude_haiku")),
    ]
    jobs = []
    meta = []
    for tname, a, b in TEAMS:
        variants = [
            ("AA", TeamEntry(f"{a}_clone", a, _h2_player(a), f"{a}_2", _h2_player(a))),
            ("AB", TeamEntry(f"{tname}_duo", a, _h2_player(a), b, _h2_player(b))),
            ("BB", TeamEntry(f"{b}_clone", b, _h2_player(b), f"{b}_2", _h2_player(b))),
        ]
        for vkey, vteam in variants:
            for gidx, gopp in enumerate(gauntlet):
                for s_off in range(2):
                    seed = 8000 + gidx * 10 + s_off
                    ta, tb = (vteam, gopp) if s_off == 0 else (gopp, vteam)
                    jobs.append((ta, tb, seed, 7, 0.12, False))
                    meta.append((tname, vkey, s_off == 0))

    agg: Dict[str, Dict[str, Dict[str, int]]] = {
        t: {vk: {"wins": 0, "matches": 0, "pf": 0, "pa": 0} for vk in ("AA", "AB", "BB")}
        for t, _, _ in TEAMS
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for (tname, vkey, v_is_0), res in zip(meta, ex.map(_run_team_match, jobs)):
            s0, s1 = res["standings"]
            sv, so = (s0, s1) if v_is_0 else (s1, s0)
            st = agg[tname][vkey]
            st["matches"] += 1
            st["pf"] += int(sv["score"])
            st["pa"] += int(so["score"])
            if sv["won"]:
                st["wins"] += 1

    out = []
    for tname, a, b in TEAMS:
        row: Dict[str, Any] = {"team": tname, "a": a, "b": b}
        for vk in ("AA", "AB", "BB"):
            st = agg[tname][vk]
            m = max(1, st["matches"])
            row[vk] = {
                "wins": st["wins"],
                "matches": m,
                "win_pct": round(st["wins"] / m * 100.0, 1),
                "avg_diff": round((st["pf"] - st["pa"]) / m, 2),
                "pf": st["pf"],
                "pa": st["pa"],
            }
        out.append(row)
    return out


def run_court_heatmaps(workers: int = 8) -> Dict[str, Any]:
    opp = TeamEntry("Bench_T2", "gpt_sol", _h1("gpt_sol"), "hy4", _h1("hy4"))
    ais = [ai for _, a, b in TEAMS for ai in (a, b)]
    jobs = []
    meta = []
    for ai in ais:
        sq = TeamEntry(ai, ai, _h2_player(ai), f"{ai}_p2", _h2_partner(ai))
        for s_off in range(2):
            jobs.append((sq, opp, 9000 + s_off, 7, 0.12, True))
            meta.append(ai)

    grids = {ai: [[0] * 8 for _ in range(8)] for ai in ais}
    totals = {ai: {"samples": 0, "front_samples": 0, "sum_x": 0.0, "sum_y": 0.0} for ai in ais}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for ai, res in zip(meta, ex.map(_run_team_match, jobs)):
            for rally in res.get("replay", {}).get("rallies", []):
                for fr in rally.get("frames", []):
                    for p in fr.get("players", [])[:2]:
                        px, py = float(p["x"]), float(p["y"])
                        ix, iy = max(0, min(7, int(px))), max(0, min(7, int(py)))
                        grids[ai][iy][ix] += 1
                        totals[ai]["samples"] += 1
                        totals[ai]["sum_x"] += px
                        totals[ai]["sum_y"] += py
                        if px >= 4.0:
                            totals[ai]["front_samples"] += 1

    out = {}
    for ai in ais:
        n = max(1, totals[ai]["samples"])
        g = grids[ai]
        mx = max(max(row) for row in g) or 1
        out[ai] = {
            "samples": totals[ai]["samples"],
            "avg_x": round(totals[ai]["sum_x"] / n, 2),
            "front_pct": round(totals[ai]["front_samples"] / n * 100.0, 1),
            "grid_8x8": [[round(cell / mx, 3) for cell in row] for row in g],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="输出 JSON 路径（留空则打印摘要）")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    print("[1/4] 提取正式个人赛 7 组原队友内战记录...", flush=True)
    civil_war = extract_teammate_civil_war()
    print("[2/4] 运行下半场终版 vs 上半场中场进化赛（70 局）...", flush=True)
    h2_vs_h1 = run_half2_vs_half1(workers=args.workers)
    print("[3/4] 运行 A+A vs A+B vs B+B 消融实验（168 局）...", flush=True)
    ablation = run_ablation_solo_vs_team(workers=args.workers)
    print("[4/4] 采集 14 位 AI 真实 8×8 球场站位热图（28 局）...", flush=True)
    heatmaps = run_court_heatmaps(workers=args.workers)

    payload = {
        "elapsed_s": round(time.time() - t0, 1),
        "teammate_civil_war": civil_war,
        "half2_vs_half1": h2_vs_h1,
        "ablation_solo_vs_team": ablation,
        "court_heatmaps": heatmaps,
    }
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"完成（{payload['elapsed_s']}s），已写入 {out_p}")
    else:
        print(json.dumps({"elapsed_s": payload["elapsed_s"], "half2_vs_half1": h2_vs_h1}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
