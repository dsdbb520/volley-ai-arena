# 赛后附加对照实验（266 场，不计入正式成绩）

终场赛封存后，基于相同的封存代码（`bots/half1/` 与 `bots/half2/`）额外运行了 4 项控制变量对照实验，用于分析上下半场进化幅度、队友协同增益、原队友内战以及 14 位 AI 的球场站位分布。实验结果**不影响正式榜单**。

| 文件 | 内容 |
|---|---|
| [postmatch_experiments.json](postmatch_experiments.json) | 正式赛后采集的完整 4 项实验结构化数据（逐字节原样） |
| [run_experiments.py](run_experiments.py) | 脱敏复现脚本：一条命令重跑全部 266 场实验 |

## 实验组成

1. **原队友个人赛内战（`teammate_civil_war`）**：直接从正式个人赛 364 局中提取 7 对原队友的 4 局直接交锋（如第六队德比：阶跃 3 胜 1 负拿 9 分，豆包 1 胜 3 场 6:7 惜败拿 6 分但累计小分 25:23 反超）。
2. **下半场 vs 上半场进化赛（`half2_vs_half1`，70 局）**：每支队伍的终场阵容与自己中场阵容直接对打 10 局（种子 `7000..7009` 交替左右与号位）。
   - Team_2 / Team_3 / Team_4 / Team_5 均为下半场 `10:0` 全胜上半场；Team_1 下半场 `8:2` 胜上半场（GLM 觉醒）；Team_7 下半场 `6:4` 胜；Team_6 则是上半场反胜下半场 `7:3`。
3. **A+A vs A+B vs B+B 消融对照（`ablation_solo_vs_team`，168 局）**：将 7 支队伍拆为 `A双开`、`A+B组队`、`B双开` 三种阵容，统一对阵 4 支上半场参照队（Team_4 / Team_2 / Team_3 / Team_7，每参照队 2 种子共 8 局）。
4. **14 AI 真实球场站位热图（`court_heatmaps`，28 局）**：14 支个人队分别对阵同一参照队（Team_2 上半场，种子 `9000..9001`），采样真实逐帧 `(x, y)` 坐标统计 8×8 半场密度、平均站位 `avg_x` 与前场占比 `front_pct`。

## 复现命令

在 `volley/` 目录下运行（约 3–5 分钟，视 CPU 核心数而定）：

```bash
python3 appendix/run_experiments.py --out out/experiments.json --workers 8
```
