#!/usr/bin/env python3
"""按归档冻结赛程、原种子、实际座位与封存原样源码重打单局或整场正式赛。

示例（在 volley/ 目录下运行）：
  python3 tournament/reproduce.py final --game Team_4-Team_5-s1000 --out out/sample.json
  python3 tournament/reproduce.py final --game Team_4-Team_5-s1000 --out out/sample.json.gz
  python3 tournament/reproduce.py final --all --out out/final_rerun --workers 4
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

from engine.bot_runner import BotProcess  # noqa: E402
from engine.game import VolleyConfig, run_match  # noqa: E402


def load_phase(phase: str) -> Dict[str, Any]:
    with gzip.open(VOLLEY_ROOT / "results" / phase / "results.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def replay_one(
    game: Dict[str, Any],
    programs: Dict[str, Dict[str, Any]],
    *,
    timeout_s: float = 0.08,
    record_replay: bool = True,
) -> Dict[str, Any]:
    seats = game["seats"]
    p_info = [programs[s] for s in seats]
    p_paths = [VOLLEY_ROOT / info["src"] for info in p_info]
    p_names = list(game["individual_names"])
    cfg = VolleyConfig(points_to_win=7, record_replay=record_replay)

    with (
        BotProcess(p_names[0], p_paths[0], timeout_s=timeout_s) as p0,
        BotProcess(p_names[1], p_paths[1], timeout_s=timeout_s) as p1,
        BotProcess(p_names[2], p_paths[2], timeout_s=timeout_s) as p2,
        BotProcess(p_names[3], p_paths[3], timeout_s=timeout_s) as p3,
    ):
        return run_match(
            (p0, p1, p2, p3),
            seed=int(game["seed"]),
            config=cfg,
            team_names=(game["A"], game["B"]),
        )


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if path.suffix == ".gz":
        with path.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as f:
                f.write(raw)
    else:
        path.write_bytes(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["halftime", "final", "individual"])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--game", help="单局 ID（如 Team_5-Team_4-s1000）")
    group.add_argument("--all", action="store_true", help="重打该阶段全部对局")
    ap.add_argument("--out", required=True, help="输出路径（--game 为 .json 或 .json.gz 文件；--all 为新目录）")
    ap.add_argument("--timeout", type=float, default=0.08, help="每步超时秒数（赛时默认 0.08）")
    ap.add_argument("--workers", type=int, default=4, help="--all 并行进程数")
    args = ap.parse_args()

    data = load_phase(args.phase)
    programs = data["programs"]

    if args.game:
        matches = [g for g in data["games"] if g["id"] == args.game]
        if not matches:
            sample = ", ".join(g["id"] for g in data["games"][:5])
            raise SystemExit(f"找不到对局 ID: {args.game}（示例：{sample}）")
        g = matches[0]
        res = replay_one(g, programs, timeout_s=args.timeout, record_replay=True)
        out_p = Path(args.out).resolve()
        _write_json(out_p, res)
        got_score = [int(res["standings"][0]["score"]), int(res["standings"][1]["score"])]
        exp_score = g["score"]
        match_flag = "一致" if got_score == exp_score else f"差异（归档 {exp_score[0]}:{exp_score[1]}）"
        print(f"完成 {g['id']} (seed={g['seed']}): {got_score[0]}:{got_score[1]} [{match_flag}] -> {out_p}")
        return

    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        raise SystemExit(f"--out 必须是尚未存在的新目录，防止混入旧结果：{out_dir}")
    out_dir.mkdir(parents=True)

    t0 = time.time()
    jobs: List[Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], float]] = [
        (g, programs, args.timeout) for g in data["games"]
    ]

    def _run(item: Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], float]) -> Tuple[str, List[int], List[int], Dict[str, Any]]:
        g, progs, to = item
        res = replay_one(g, progs, timeout_s=to, record_replay=False)
        got = [int(res["standings"][0]["score"]), int(res["standings"][1]["score"])]
        return g["id"], got, g["score"], res

    exact = 0
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for idx, (gid, got, exp, res) in enumerate(ex.map(_run, jobs), 1):
            if got == exp:
                exact += 1
            results.append({"id": gid, "archived_score": exp, "rerun_score": got, "result": res})
            if idx % 20 == 0 or idx == len(jobs):
                print(f"[{args.phase}] {idx}/{len(jobs)} 局完成，比分逐局一致 {exact}/{idx} ({time.time()-t0:.1f}s)", flush=True)

    _write_json(out_dir / "rerun_summary.json.gz", {
        "phase": args.phase,
        "elapsed_s": round(time.time() - t0, 1),
        "total_games": len(jobs),
        "exact_score_matches": exact,
        "games": results,
    })
    print(f"整场重打完成：{exact}/{len(jobs)} 局比分与正式赛归档完全一致，结果已写入 {out_dir / 'rerun_summary.json.gz'}")


if __name__ == "__main__":
    main()
