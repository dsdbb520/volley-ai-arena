# 抽签公证、赛程、复算与重打

本目录包含正式赛的随机抽签公证材料、3 个阶段的冻结赛程、一键复算榜单脚本以及按原种子重打对局的入口。

| 文件 | 内容 |
|---|---|
| [draw_teams.py](draw_teams.py) | 可审计 A/B 分层随机抽签脚本（支持 `--verify` 核对） |
| [roster_draw.json](roster_draw.json) | 脱敏版 A/B 分组抽签输入（与原种子 `8885048629936212884` 100% 复现 7 支战队） |
| [draw_record.md](draw_record.md) | 脱敏版正式抽签公证记录 |
| `halftime.json.gz`、`final.json.gz`、`individual.json.gz` | 三个阶段的冻结赛程：每局 ID、对阵、种子、种子序号、号位轮换顺序、实际座位与上场程序源码 SHA-256 |
| [score.py](score.py) | 一条命令从 `results/*/results.json.gz` 复算统一 3/1/0 制中场、终场团队、终场个人与综合全部四张榜，并逐项核对 |
| [reproduce.py](reproduce.py) | 按归档冻结赛程、原种子、实际座位与原样源码重打单局（可输出 3D 回放）或整场 |

## 常用命令

全部在 `volley/` 目录下运行（仅需 Python 3.10+ 标准库）：

```bash
# 1. 复现并核对 7 支战队随机抽签（1 秒内）
python3 tournament/draw_teams.py --verify

# 2. 从 616 局公开逐局结果复算并逐项核对全部四张榜（1 秒内）
python3 tournament/score.py all --verify
python3 tournament/score.py final --json

# 3. 按原种子和座位重打单局并导出回放 JSON（可拖入 renderer/viewer_2d.html 或 3D 查看器）
python3 tournament/reproduce.py final --game Team_4-Team_5-s1000 --out out/t4_vs_t5.json
python3 tournament/reproduce.py individual --game gemini_neon-gpt_astra-s1000 --out out/neon_vs_astra.json.gz

# 4. 重打整场（--out 必须是尚未存在的新目录）
python3 tournament/reproduce.py halftime --all --out out/rerun_halftime --workers 4
python3 tournament/reproduce.py final --all --out out/rerun_final --workers 4
python3 tournament/reproduce.py individual --all --out out/rerun_individual --workers 4
```

- 重打用时参考（4 核现代 CPU）：中场 126 局约 50–60 秒，终场团队 126 局约 60 秒，终场个人 364 局约 3–4 分钟。
- 物理引擎本身 100% 确定性；但部分 AI 在程序内实现了按单步耗时提前截止的搜索预算（或接近 `80ms` 步时上限），因此在不同机器或 CPU 负载下个别对局可能出现小幅比分浮动，属正常现象（正式赛原结果见 `results/`）。
- 主办方多 CLI 调度器与实时队聊服务端属于赛场运营工具，不随开源发布。
