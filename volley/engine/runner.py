"""CLI tournament & match runner for 4-Independent-PlayerBot 3D 2v2 Volleyball.

Supports:
- Cross-AI Teams: `--teams TeamA=p0_name:path0,p1_name:path1 TeamB=p2_name:path2,p3_name:path3`
- Solo / Individual Squads: `--bots Name=path` (runs 2 independent processes of `path`, or `Name=player.py,partner.py`)
- Slot Rotation: every seed swaps slot 0 / slot 1 within each team AND swaps court sides for strict fairness!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

VOLLEY_ROOT = Path(__file__).resolve().parent.parent
if str(VOLLEY_ROOT) not in sys.path:
    sys.path.insert(0, str(VOLLEY_ROOT))

from engine.bot_runner import BotProcess  # noqa: E402
from engine.game import VolleyConfig, run_match  # noqa: E402


@dataclass
class TeamEntry:
    team_name: str
    p0_name: str
    p0_path: Path
    p1_name: str
    p1_path: Path


def parse_team_spec(raw: str) -> TeamEntry:
    """Parse formats:
      - `TeamName=alice:/path/a.py,bob:/path/b.py`
      - `SoloName=/path/player.py,/path/partner.py`
      - `SoloName=/path/player.py` (uses same script for both slots as 2 independent processes!)
      - `/path/bot.py`
    """
    if "=" in raw and not Path(raw).exists():
        tname, rhs = raw.split("=", 1)
        tname = tname.strip()
    else:
        rhs = raw
        tname = Path(rhs.split(",")[0].split(":")[-1]).stem

    parts = [p.strip() for p in rhs.split(",") if p.strip()]
    if len(parts) == 1:
        p0_n, p0_p = _parse_player(parts[0], fallback_name=tname)
        return TeamEntry(tname, p0_n, p0_p, f"{p0_n}_2", p0_p)
    if len(parts) == 2:
        p0_n, p0_p = _parse_player(parts[0], fallback_name=f"{tname}_1")
        p1_n, p1_p = _parse_player(parts[1], fallback_name=f"{tname}_2")
        return TeamEntry(tname, p0_n, p0_p, p1_n, p1_p)
    raise ValueError(f"Invalid team spec: {raw!r}")


def _parse_player(raw: str, fallback_name: str) -> Tuple[str, Path]:
    if ":" in raw and not Path(raw).exists():
        name, p = raw.split(":", 1)
        return name.strip(), Path(p).resolve()
    p = Path(raw).resolve()
    return fallback_name, p


def _run_team_match(job: Tuple[TeamEntry, TeamEntry, int, int, float, bool]) -> Dict[str, Any]:
    ta, tb, seed, ptw, timeout_s, record = job
    cfg = VolleyConfig(points_to_win=ptw, record_replay=record)
    # Rotate internal slots (0 vs 1) on odd seeds just like Ep8 2v2 Football!
    if seed % 2 == 0:
        a0n, a0p, a1n, a1p = ta.p0_name, ta.p0_path, ta.p1_name, ta.p1_path
        b0n, b0p, b1n, b1p = tb.p0_name, tb.p0_path, tb.p1_name, tb.p1_path
    else:
        a0n, a0p, a1n, a1p = ta.p1_name, ta.p1_path, ta.p0_name, ta.p0_path
        b0n, b0p, b1n, b1p = tb.p1_name, tb.p1_path, tb.p0_name, tb.p0_path

    with (
        BotProcess(a0n, a0p, timeout_s=timeout_s) as p0,
        BotProcess(a1n, a1p, timeout_s=timeout_s) as p1,
        BotProcess(b0n, b0p, timeout_s=timeout_s) as p2,
        BotProcess(b1n, b1p, timeout_s=timeout_s) as p3,
    ):
        return run_match((p0, p1, p2, p3), seed=seed, config=cfg, team_names=(ta.team_name, tb.team_name))


def cmd_play(args: argparse.Namespace) -> None:
    specs = args.teams or args.bots
    if not specs or len(specs) != 2:
        raise SystemExit("play requires exactly 2 team/bot entries")
    ta, tb = parse_team_spec(specs[0]), parse_team_spec(specs[1])
    res = _run_team_match((ta, tb, args.seed, args.points, args.timeout, True))

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    s0, s1 = res["standings"]
    print(
        f"Match seed={args.seed} dur={res['duration']}s winner={res['winner']} | "
        f"{s0['name']}({s0['score']}pt, combo={s0['combo_spikes']}, blk={s0['blocks']}, dbl={s0['faults_double']}, bonk={s0['bonks']}) vs "
        f"{s1['name']}({s1['score']}pt, combo={s1['combo_spikes']}, blk={s1['blocks']}, dbl={s1['faults_double']}, bonk={s1['bonks']}) -> {out_p}"
    )


def cmd_tournament(args: argparse.Namespace) -> None:
    raw_specs = args.teams or args.bots
    if not raw_specs or len(raw_specs) < 2:
        raise SystemExit("tournament requires >= 2 teams/bots")
    teams = [parse_team_spec(s) for s in raw_specs]

    out_dir = Path(args.out).resolve()
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[TeamEntry, TeamEntry, int, int, float, bool]] = []
    pair_list = list(itertools.combinations(teams, 2))
    saved_budget = args.save_replays
    for ta, tb in pair_list:
        for i in range(args.seeds):
            seed = args.seed_start + i
            a, b = (ta, tb) if (i % 2 == 0) else (tb, ta)
            rec = (i == 0 and saved_budget > 0)
            if rec:
                saved_budget -= 1
            jobs.append((a, b, seed, args.points, args.timeout, rec))

    t0 = time.time()
    matches: List[Dict[str, Any]] = []
    replays_saved: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_run_team_match, jobs):
            if "replay" in res:
                s0, s1 = res["standings"]
                safe0 = s0["name"].replace("/", "_").replace(" ", "_")
                safe1 = s1["name"].replace("/", "_").replace(" ", "_")
                fname = f"v3d_s{res['seed']}_{safe0}_vs_{safe1}_{s0['score']}-{s1['score']}.json"
                (replays_dir / fname).write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                replays_saved.append(fname)
                matches.append({k: v for k, v in res.items() if k != "replay"})
            else:
                matches.append(res)
    elapsed = round(time.time() - t0, 1)

    agg: Dict[str, Dict[str, Any]] = {
        t.team_name: {
            "name": t.team_name, "members": [t.p0_name, t.p1_name],
            "wins": 0, "draws": 0, "losses": 0, "matches": 0, "match_pts": 0,
            "pts_for": 0, "pts_against": 0, "spikes": 0, "combo_spikes": 0,
            "blocks": 0, "dives": 0, "bonks": 0, "faults_double": 0, "out_errors": 0, "errors": 0,
        }
        for t in teams
    }
    for m in matches:
        s0, s1 = m["standings"]
        for me, opp in ((s0, s1), (s1, s0)):
            a = agg[me["name"]]
            a["matches"] += 1
            if m["winner"] == me["name"]:
                a["wins"] += 1
                a["match_pts"] += 3
            elif m["winner"] == "draw":
                a["draws"] += 1
                a["match_pts"] += 1
            else:
                a["losses"] += 1
            a["pts_for"] += me["score"]
            a["pts_against"] += opp["score"]
            a["spikes"] += me["spikes"]
            a["combo_spikes"] += me["combo_spikes"]
            a["blocks"] += me["blocks"]
            a["dives"] += me["dives"]
            a["bonks"] += me["bonks"]
            a["faults_double"] += me.get("faults_double", 0)
            a["out_errors"] += me["out_errors"]
            a["errors"] += me["errors"]

    board = sorted(
        agg.values(),
        key=lambda x: (x["match_pts"] / max(1, x["matches"] * 3), x["pts_for"] - x["pts_against"], x["combo_spikes"]),
        reverse=True,
    )

    title = args.title or "AI 3D 2v2 沙滩排球 · 合作循环赛排行榜"
    md_lines = [
        f"# {title}",
        "",
        f"- 总对局：{len(matches)} 场（每场 4 独立进程，每局先得 {args.points} 分胜）· 耗时：{elapsed} 秒",
        "",
        "| 名次 | 队伍 | 得分率 | 胜/平/负 | 净胜分 | 扣杀(配合) | 拦网 | 鱼跃 | 连击违例 | 撞头 | 出界 | 异常 |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(board, 1):
        rate = round(100.0 * r["match_pts"] / max(1, r["matches"] * 3), 1)
        diff = r["pts_for"] - r["pts_against"]
        diff_s = f"+{diff}" if diff > 0 else str(diff)
        md_lines.append(
            f"| {rank} | {r['name']} | **{rate}%** | {r['wins']}/{r['draws']}/{r['losses']} | {diff_s} ({r['pts_for']}:{r['pts_against']}) | "
            f"{r['spikes']} ({r['combo_spikes']}) | {r['blocks']} | {r['dives']} | {r['faults_double']} | {r['bonks']} | {r['out_errors']} | {r['errors']} |"
        )
    md = "\n".join(md_lines) + "\n"
    (out_dir / "leaderboard.md").write_text(md, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"game": "volley_2v2_3d_coop", "elapsed_s": elapsed, "leaderboard": board, "matches": matches, "replays": replays_saved}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(md)
    print(f"Saved outputs to {out_dir} ({len(replays_saved)} replays)")


def main() -> None:
    p = argparse.ArgumentParser(description="AI 3D 2v2 Cooperative Volleyball Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("tournament")
    pt.add_argument("--bots", nargs="+", default=None)
    pt.add_argument("--teams", nargs="+", default=None)
    pt.add_argument("--title", default="")
    pt.add_argument("--seeds", type=int, default=4)
    pt.add_argument("--seed-start", type=int, default=1000)
    pt.add_argument("--points", type=int, default=7)
    pt.add_argument("--workers", type=int, default=2)
    pt.add_argument("--timeout", type=float, default=0.08)
    pt.add_argument("--save-replays", type=int, default=6)
    pt.add_argument("--out", default="demo_results")

    pp = sub.add_parser("play")
    pp.add_argument("--bots", nargs="+", default=None)
    pp.add_argument("--teams", nargs="+", default=None)
    pp.add_argument("--seed", type=int, default=1000)
    pp.add_argument("--points", type=int, default=7)
    pp.add_argument("--timeout", type=float, default=0.08)
    pp.add_argument("--out", default="replay.json")

    args = p.parse_args()
    if args.cmd == "tournament":
        cmd_tournament(args)
    else:
        cmd_play(args)


if __name__ == "__main__":
    main()
