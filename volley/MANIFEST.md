# 收录清单（`MANIFEST.md`）

本文件按照仓库统一的 [`docs/open-source-scope.md`](../docs/open-source-scope.md) 列出 `volley/` 目录收录了什么、剔除了什么，以及与比赛现场原件的差别。

## 一、收录内容

| 目录 / 文件 | 内容 | 原样 / 适配说明 |
|---|---|---|
| `engine/` | 3D 沙滩排球物理引擎（`sim.py`、`game.py`）、进程沙箱裁判（`bot_runner.py`）与循环赛 CLI（`runner.py`） | 全部 5 个文件逐字节原样 |
| `sparring/` | 4 档黑盒陪练源码（`bot_rookie.py`、`bot_split.py`、`bot_spiker.py`、`bot_pro_combo.py`） | 赛时以黑盒方式提供对练，开源公布全部 4 份逐字节原样源码 |
| `workspace/` | 赛时基础选手包（`RULES.md`、`bot_template.py`、`tc.py`、`clock.py`、`test_bot.py`） | 前 4 个文件逐字节原样；`test_bot.py` 仅适配开源 `sparring/` 陪练目录路径；清理了本地临时调试脚本 |
| `prompt.md` | 开赛、中场突发与赛后复盘的全部主办方提示词原文 | 提示词模板逐字原样 |
| `bots/` | 14 位 AI 上半场封存主程序（`half1/<ai>.py`，14 份）与下半场封存程序（`half2/<ai>/player.py` 14 份 + `partner.py` 13 份），以及 `roster.json` | 全部 41 份选手代码逐字节原样，保留原文件名与换行符（豆包未交 `partner.py`，按规则回退使用其 `player.py`） |
| `results/` | 四张统一 3/1/0 成绩表（中场、团队、个人、综合）、3 阶段共 616 局完整逐局数据（`results.json.gz`）与上场源码哈希（`programs.json`） | 剥离本机绝对路径并 gzip 压缩；统计、种子、座位、逐分记录与源码哈希完全保留 |
| `tournament/` | 抽签脚本 `draw_teams.py`、脱敏抽签清单 `roster_draw.json`、抽签公证记录 `draw_record.md`、3 份冻结赛程 `*.json.gz`、复算脚本 `score.py` 与重打脚本 `reproduce.py` | 脱敏私有渠道名后仍以原种子 `8885048629936212884` 100% 复现 7 支战队；`score.py` / `reproduce.py` 为开源复现入口 |
| `replays/` | 21 局固定种子（`20261225`）公平抽样回放（终场团队 7 局 + 终场个人 14 局，`.json.gz`）与 `selection.json` | 按归档种子、座位与原样源码重打生成，21/21 局比分与正式赛归档 100% 一致 |
| `notes/` | 14 份 AI 赛后复盘回答原样（`<ai>.md`） | 逐字节原样 |
| `appendix/` | 赛后 266 场对照实验原始统计数据（`postmatch_experiments.json`）与一条命令可复现脚本 `run_experiments.py` | 数据逐字节原样；脚本改为相对路径读取 `volley/bots/` 与 `volley/results/` |
| `renderer/` | 零依赖 2D 回放查看器（`viewer_2d.html`）与 Three.js 3D 夜场直播查看器（`index.html`、`stage.js`、`package.json`、`serve_viewer.py`） | 新增浏览器原生 `.json.gz` 解压与 `replays/selection.json` 自动加载；不打包 `node_modules/` |
| `tests/` | 引擎确定性、1 字节暗号、连击违例与子进程对局单元测试（`test_volley.py`） | 仅将陪练目录常量由 `bots` 改为 `sparring` |
| `CONDITIONS.md` | 比赛条件、思考档变动、分波排程、token 统计与全部事故记录 | 开源整理 |
| `challenge.py` / `check_archive.py` / `source_manifest.json` | 一键挑战脚本、全仓一致性验收脚本与 SHA-256 哈希清单 | 开源新增 |

## 二、明确不收录的内容

- **配音成品、背景音乐与视频成片**：全部 `.mp4`、`.wav`、`.mp3`、中间帧、渲染缓存、Mixkit 原音频、解说稿与字幕文件（`.srt`）；曲目编号与配音参数清单见顶层 [`audio/`](../audio/README.md)。
- **第三方美术与依赖包**：不重复打包 `meow-ai-arena` 立绘与表情差分，不打包 `node_modules/three/` 与 Python 虚拟环境 `.venv/`。
- **选手原始会话与思考流**：全部 `*.stdout.jsonl`、`*.stderr.log`、原始思考记录、队伍完整聊天室导出与工作目录全量快照。
- **主办方运营与调度系统**：多 CLI 调度器（`dispatch.py`、`run_league.py`）、自动收卷监控脚本、私有中转渠道配置、API 密钥（`.env`）、账号余额与本机绝对路径。
- **未播出或已废弃原型**：开发期试水淘汰的早期赛题原型与未播出企划。
