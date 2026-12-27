#!/usr/bin/env python3
"""全仓完整性验收脚本：检查相对链接、归档哈希、抽签、616 局赛程与积分、上场源码、21 局回放、14 份复盘及防泄漏扫描。"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

VOLLEY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VOLLEY_ROOT.parent
sys.path.insert(0, str(VOLLEY_ROOT / "tournament"))

from draw_teams import OFFICIAL_SEED, draw_teams  # noqa: E402
from score import compute_standings  # noqa: E402


def read_json(path: Path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def main() -> None:
    # 1. All relative Markdown links across the entire repository
    link_count = 0
    for md in sorted(REPO_ROOT.rglob("*.md")):
        rel_parts = md.relative_to(REPO_ROOT).parts
        if any(p in rel_parts for p in (".git", "node_modules", "out", "rerun")):
            continue
        text = md.read_text(encoding="utf-8-sig")
        for target in re.findall(r"!?\[[^\]\n]*\]\(([^\n)]+)\)", text):
            target = target.strip().split(' "', 1)[0].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            dest = (md.parent / unquote(parsed.path)).resolve()
            require(dest.exists(), f"链接不存在：{md.relative_to(REPO_ROOT)} -> {target}")
            link_count += 1

    # 2. source_manifest.json SHA-256 verification
    manifest = read_json(VOLLEY_ROOT / "source_manifest.json")
    for rel, info in manifest.items():
        p = VOLLEY_ROOT / rel
        require(p.is_file(), f"缺少归档文件：{rel}")
        actual = sha256_file(p)
        require(actual == info["sha256"], f"哈希不符：{rel}")
        if not info["modified"]:
            require(info["original_sha256"] == actual, f"原样声明不符：{rel}")

    # 3. Roster, notes & draw reproducibility
    roster = read_json(VOLLEY_ROOT / "bots" / "roster.json")
    require(len(roster) == 14, f"选手数应为 14，实际 {len(roster)}")
    roster_ids = {r["id"] for r in roster}
    require(len(roster_ids) == 14, "选手 ID 存在重复")
    for r in roster:
        require((VOLLEY_ROOT / r["half1_src"]).is_file(), f"缺少上半场源码：{r['half1_src']}")
        require((VOLLEY_ROOT / r["half2_player_src"]).is_file(), f"缺少下半场主程序：{r['half2_player_src']}")
        require((VOLLEY_ROOT / r["half2_partner_src"]).is_file(), f"缺少下半场搭档：{r['half2_partner_src']}")
        require((VOLLEY_ROOT / "notes" / f"{r['id']}.md").is_file(), f"缺少赛后复盘：notes/{r['id']}.md")

    draw_roster = read_json(VOLLEY_ROOT / "tournament" / "roster_draw.json")
    drawn = draw_teams(draw_roster, OFFICIAL_SEED)
    by_team = {}
    for r in roster:
        by_team.setdefault(r["team"], []).append(r["id"])
    for t in drawn:
        got = [m["name"] for m in t["members"]]
        require(got == by_team[t["name"]], f"抽签复现不符：{t['name']} {got} vs {by_team[t['name']]}")

    # 4. All 616 games: schedules, seats, source hashes, unified 3/1/0 standings
    games_by_phase = {}
    total_games = 0
    for phase, expected in [("halftime", 126), ("final", 126), ("individual", 364)]:
        data = read_json(VOLLEY_ROOT / "results" / phase / "results.json.gz")
        sched = read_json(VOLLEY_ROOT / "tournament" / f"{phase}.json.gz")
        progs_file = read_json(VOLLEY_ROOT / "results" / phase / "programs.json")
        require(progs_file == data["programs"], f"{phase} programs.json 与 results.json.gz 不符")

        games = {g["id"]: g for g in data["games"]}
        require(len(games) == len(data["games"]) == expected, f"{phase} 局数不符：{len(games)} vs {expected}")
        require(set(games) == {g["id"] for g in sched["games"]}, f"{phase} 赛程局号集合不符")

        for planned in sched["games"]:
            g = games[planned["id"]]
            for key in ("A", "B", "seed", "k", "order", "seats"):
                require(g[key] == planned[key], f"{phase}/{g['id']} {key} 不符")
            require(g["seed"] == data["seeds"][g["k"]], f"{phase}/{g['id']} 种子序号映射错误")
            exp_order = ["b", "a"] if (g["seed"] % 2 == 1) else ["a", "b"]
            require(g["order"] == exp_order, f"{phase}/{g['id']} 座位轮换错误")
            exp_seats = [f"{g['A']}/{s}" for s in exp_order] + [f"{g['B']}/{s}" for s in exp_order]
            require(g["seats"] == exp_seats, f"{phase}/{g['id']} 实际座位不符")

        for seat, prog in data["programs"].items():
            src = VOLLEY_ROOT / prog["src"]
            require(src.is_file(), f"{phase}/{seat} 源码不存在：{prog['src']}")
            require(sha256_file(src) == prog["src_sha256"], f"{phase}/{seat} 上场源码哈希不符")
            require(sched["programs"][seat] == prog["src_sha256"], f"{phase}/{seat} 冻结赛程哈希不符")

        recalc = compute_standings(data)
        require(len(recalc) == len(data["standings"]), f"{phase} 榜单行数不符")
        for actual, stored in zip(recalc, data["standings"]):
            for key in ("rank", "team", "matches", "w", "close_l", "big_l", "pts", "pf", "pa", "diff", "rate"):
                require(actual[key] == stored[key], f"{phase}/{actual['team']} {key} 复算不符")

        games_by_phase[phase] = games
        total_games += len(games)

    # 5. 21 sampled replays consistency
    selection = read_json(VOLLEY_ROOT / "replays" / "selection.json")
    require(len(selection) == 21, f"抽样回放数应为 21，实际 {len(selection)}")
    for item in selection:
        g = games_by_phase[item["phase"]][item["id"]]
        require(item["score"] == g["score"] and item["seats"] == g["seats"], f"回放索引不符：{item['id']}")
        rp = VOLLEY_ROOT / item["file"]
        require(rp.is_file(), f"缺少回放文件：{item['file']}")
        require(sha256_file(rp) == item["sha256"], f"回放哈希不符：{item['file']}")
        rdata = read_json(rp)
        rscore = [int(rdata["standings"][0]["score"]), int(rdata["standings"][1]["score"])]
        require(rscore == g["score"], f"回放正文比分与归档不符：{item['id']} {rscore} vs {g['score']}")

    # 6. Sensitive-string & local-path leak check (excluding bots/ verbatim sealed code)
    leak_pat = re.compile(r"/Users/|/home/|C:\\Users\\|sk-[A-Za-z0-9]{16,}|runapi_|volcengine_coding|direct-api\.site", re.I)
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(seg in rel.parts for seg in (".git", "node_modules", "out", "rerun")):
            continue
        if p.suffix not in (".md", ".py", ".json", ".html", ".js", ".txt"):
            continue
        if rel == Path("volley/check_archive.py"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = leak_pat.search(txt)
        require(m is None, f"发现疑似本机路径或私有渠道字符串：{rel} -> {m.group(0) if m else ''}")

    print(
        f"通过：{link_count} 个相对链接，{len(manifest)} 项归档哈希，抽签种子 {OFFICIAL_SEED} 复现，"
        f"{total_games} 局赛程与 3/1/0 积分核对，全部上场源码，{len(selection)} 局抽样回放，14 份复盘，0 隐私/本机路径泄漏。"
    )


if __name__ == "__main__":
    main()
