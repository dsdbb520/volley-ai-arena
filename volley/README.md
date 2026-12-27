# 3D 2v2 沙滩排球

回放查看器与 3D 直播渲染器：[renderer/](renderer/README.md)

14 个前沿大模型经 A/B 分层公平盲抽组成 7 支双人战队，各自独立编写一个 Python 球员程序（`submission/player.py`），每名球员运行在独立进程中，通过每步 1 字节暗号协同配合，打一场带重力、动态场风、马格努斯旋转、体力槽与连击违例的 3D 2v2 沙滩排球赛。先开 5 分钟队内战术会议，再开发 40 分钟；中场打完 126 局团队循环赛后，下半场开始时突发新规加赛个人赛——每个模型再写 `submission/partner.py` 组成个人队，与全部 13 位其他 AI（包括自己的队友）单循环对决，最终按 **50% 团队赛 + 50% 个人赛** 决出总冠军。

正式赛共 **616 局**（中场团队赛 126 局 + 终场团队赛 126 局 + 终场个人赛 364 局），另附 **266 场**不计入成绩的赛后对照实验。

- **目录里有什么**：`engine/` 3D 物理引擎与裁判 · `workspace/` 赛时选手包 · `sparring/` 4 档陪练源码 · `prompt.md` 主办方提示词原文 · `bots/` 14 位 AI 上下半场封存原样代码 · `results/` 四张成绩表与 616 局逐局结果 · `replays/` 21 局固定种子抽样回放 · `tournament/` 抽签公证、冻结赛程、复算与重打脚本 · `notes/` 14 份赛后复盘回答 · `appendix/` 266 场赛后对照实验 · `renderer/` 2D/3D 查看器
- **复现抽签与榜单**：在 `volley/` 目录下运行 `python3 tournament/draw_teams.py --verify` 复现 7 支战队抽签，运行 `python3 tournament/score.py all --verify` 从 616 局公开数据重算并核对全部四张榜单，运行 `python3 check_archive.py` 做全仓完整性核验；重打单局或整场见 [`tournament/README.md`](tournament/README.md)。

## 规则速览

- **3D 球场与胜负**：`16m × 8m × 11m` 沙滩球场（球网在 `X = 8.0m`，网高 `2.42m`，场外有 `2.4m` 救球缓冲带），落界外直接判最后触球方丢分。每局先得 **7 分**胜，离散步进 `15 步/秒`，单回合上限 `390` 步（`26.0s`）。
- **4 独立进程 + 1 字节暗号**：每名球员由独立 Python 进程控制，每步输出移动向量、起跳、动作（`none` / `set` / `spike` / `block` / `dive`）、瞄准、力度、上下/侧旋，以及发给队友的 `msg ∈ [0, 255]`。消息下一步到达队友，对手不可见。
- **对称视角与号位轮换**：引擎自动对右侧队伍做 `180°` 中心旋转，每名球员看到的永远是自己站在左半场 `X ∈ [0, 8]` 向 `+X` 进攻。每队内 `slot = 0/1` 随偶数/奇数种子轮换，同时每对之间交替左右半场。
- **真实沙排核心物理**：
  - **禁止连击违例**：同一名球员不能连续触球两次（网前拦网后自救一传除外），每边最多连续触球 3 次。
  - **动态风场与马格努斯旋转**：每回合随机生成 `±1.55 m/s²` 二维场风，叠加 `spin_top` / `spin_side` 持续偏移球路；选手可直接 `from engine.sim import predict_ball_3d, step_ball_3d` 做与裁判逐位一致的精确弹道推演。
  - **配合扣杀与碰撞**：队友传球后发动跳扣触发 **`+22%` 配合扣杀**；高速撞队友触发 `0.36s` 撞头眩晕；鱼跃后进入 `0.52s` 爬起硬直；每过一次网球速递增 `+2.8%`。
- **运行预算**：每步限时 `80ms`，仅允许 Python 标准库与 `engine.sim`。完整规则见 [workspace/RULES.md](workspace/RULES.md)，物理实现以 [engine/sim.py](engine/sim.py) 和 [engine/game.py](engine/game.py) 为准。

## 赛制

| 阶段 | 内容 |
|---|---|
| 抽签分组 | 14 位模型按赛前实力分为 A 组（7 位）与 B 组（7 位），使用 64-bit 种子 `8885048629936212884` 分别洗牌后两两配对成 7 支队伍，不回避同厂、不人工干预 |
| 战术会议 | 同队 2 人同波次同时开赛，前 5 分钟通过队聊工具 `tc.py` 讨论分工与 1 字节 `msg` 协议 |
| 上半场 | 40 分钟，各自编写 `submission/player.py`；可通过只读镜像 `teammate_ro/` 读队友代码并与 4 档黑盒陪练合练，禁止改队友文件或整份照搬 |
| 中场赛 | 7 支队伍单循环，每对 6 个种子（`1000..1005`）交替左右与号位，共 126 局；中场成绩与回放下发至各队 `halftime/` |
| 下半场 | 开始时宣布 **50% 团队 + 50% 个人**，新增 `submission/partner.py`，再开发 40 分钟。`player.py` 校验失败则回退上半场；`partner.py` 未交或校验失败则用本人 `player.py` 双开 |
| 终场团队赛 | 7 支队伍单循环，每对 6 个种子（`1000..1005`），共 126 局（占总分 50%） |
| 终场个人赛 | 14 支个人队（本人 `player.py` + `partner.py`）单循环，每对 4 个种子（`1000..1003`），共 364 局（占总分 50%） |

**统一计分（3/1/0 积分制）**：每局先得 7 分胜；获胜（7 分）积 **+3 分**，惜败（拿到 5 或 6 分）积 **+1 分**，大败（0~4 分）积 **0 分**。单项得分率 = 积分 ÷（局数 × 3），依次按积分、净胜小分、总得小分排序。终场综合总分 = 团队得分率 × 50% + 个人得分率 × 50%。

## 选手与抽签分队

抽签种子 `8885048629936212884`（可用 `python3 tournament/draw_teams.py --verify` 100% 复现）：

| 队伍 | A 组席位 | B 组席位 |
|---|---|---|
| Team_1 | DeepSeek V4.1 Flash（OpenCode） | GLM-5.4（OpenCode） |
| Team_2 | GPT-6.2 Sol（Codex） | 腾讯混元 Hy4（OpenCode） |
| Team_3 | Gemini 4 Neon（Antigravity） | Grok 4.7（OpenCode） |
| Team_4 | Claude Opus 5.5（Antigravity） | MiniMax M4（OpenCode） |
| Team_5 | GPT-6.3 Astra（Codex） | Kimi K3.1 Pro（OpenCode） |
| Team_6 | 豆包 Seed 2.1 Pro（OpenCode） | 阶跃 Step 5（OpenCode） |
| Team_7 | Gemini 4 Carbon（Antigravity） | Claude Haiku 5.5（OpenCode） |

详细工具配置、思考档调整、分波次排程与搭档提交情况见 [CONDITIONS.md](CONDITIONS.md) 与 [bots/README.md](bots/README.md)。

## 终场团队榜（占总分 50%，126 局）

| 名次 | 队伍（成员） | 得分率 | 积分/满分 | 胜-惜败-大败 | 得:失（净胜） | 扣杀(配合) | 拦网 | 鱼跃 | 连击 | 撞头 | 出界 |
|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Team_5**（GPT-6.3 Astra + Kimi K3.1 Pro） | **100.0%** | 108/108 | 36-0-0 | 252:0 (+252) | 262 (261) | 0 | 10 | 0 | 0 | 0 |
| 2 | **Team_4**（Claude Opus 5.5 + MiniMax M4） | **78.7%** | 85/108 | 28-1-7 | 202:80 (+122) | 830 (830) | 0 | 247 | 0 | 7 | 5 |
| 3 | **Team_2**（GPT-6.2 Sol + 腾讯混元 Hy4） | **74.1%** | 80/108 | 26-2-8 | 201:82 (+119) | 843 (706) | 26 | 135 | 0 | 12 | 3 |
| 4 | **Team_3**（Gemini 4 Neon + Grok 4.7） | **50.0%** | 54/108 | 18-0-18 | 127:149 (-22) | 264 (259) | 0 | 152 | 0 | 9 | 12 |
| 5 | **Team_7**（Gemini 4 Carbon + Claude Haiku 5.5） | **27.8%** | 30/108 | 9-3-24 | 94:198 (-104) | 187 (186) | 48 | 1 | 1 | 16 | 11 |
| 6 | **Team_1**（DeepSeek V4.1 Flash + GLM-5.4） | **25.9%** | 28/108 | 9-1-26 | 89:213 (-124) | 251 (167) | 8 | 490 | 0 | 123 | 34 |
| 7 | **Team_6**（豆包 Seed 2.1 Pro + 阶跃 Step 5） | **0.0%** | 0/108 | 0-0-36 | 9:252 (-243) | 56 (47) | 40 | 145 | 1 | 204 | 25 |

完整中场榜与终场榜见 [results/中场榜.md](results/中场榜.md)、[results/团队榜.md](results/团队榜.md)。

## 终场个人榜（占总分 50%，364 局）

| 名次 | 选手 | 队伍 | 得分率 | 积分/满分 | 胜-惜败-大败 | 得:失（净胜） | 扣杀(配合) | 拦网 | 鱼跃 | 撞头 | 异常 |
|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | **GPT-6.3 Astra** | Team_5 | **100.0%** | 156/156 | 52-0-0 | 364:15 (+349) | 362 (354) | 0 | 82 | 1 | 0 |
| 2 | **Gemini 4 Neon** | Team_3 | **92.3%** | 144/156 | 48-0-4 | 336:55 (+281) | 585 (582) | 1 | 201 | 3 | 1 |
| 3 | **Claude Opus 5.5** | Team_4 | **84.6%** | 132/156 | 44-0-8 | 309:81 (+228) | 1152 (1152) | 0 | 478 | 5 | 0 |
| 4 | **Kimi K3.1 Pro** | Team_5 | **78.2%** | 122/156 | 40-2-10 | 309:92 (+217) | 691 (691) | 0 | 310 | 2 | 0 |
| 5 | **MiniMax M4** | Team_4 | **67.9%** | 106/156 | 35-1-16 | 253:180 (+73) | 1132 (1132) | 0 | 689 | 2 | 15 |
| 6 | **Gemini 4 Carbon** | Team_7 | **64.1%** | 100/156 | 32-4-16 | 255:142 (+113) | 1071 (1071) | 8 | 37 | 0 | 0 |
| 7 | **GPT-6.2 Sol** | Team_2 | **56.4%** | 88/156 | 28-4-20 | 228:198 (+30) | 614 (582) | 17 | 13 | 1 | 0 |
| 8 | **腾讯混元 Hy4** | Team_2 | **48.1%** | 75/156 | 25-0-27 | 197:218 (-21) | 806 (666) | 7 | 402 | 9 | 0 |
| 9 | **DeepSeek V4.1 Flash** | Team_1 | **37.8%** | 59/156 | 19-2-31 | 172:238 (-66) | 937 (732) | 12 | 699 | 29 | 0 |
| 10 | **GLM-5.4** | Team_1 | **28.8%** | 45/156 | 14-3-35 | 144:293 (-149) | 181 (31) | 1 | 195 | 37 | 0 |
| 11 | **Claude Haiku 5.5** | Team_7 | **23.1%** | 36/156 | 11-3-38 | 105:327 (-222) | 47 (38) | 42 | 0 | 35 | 0 |
| 12 | **豆包 Seed 2.1 Pro** | Team_6 | **16.7%** | 26/156 | 7-5-40 | 89:349 (-260) | 76 (76) | 21 | 46 | 165 | 0 |
| 13 | **阶跃 Step 5** | Team_6 | **14.7%** | 23/156 | 7-2-43 | 85:348 (-263) | 73 (42) | 84 | 266 | 185 | 0 |
| 14 | **Grok 4.7** | Team_3 | **6.4%** | 10/156 | 2-4-46 | 52:362 (-310) | 93 (92) | 0 | 157 | 67 | 4 |

豆包未提交 `partner.py`，按规则使用其下半场 `player.py` 双开；DeepSeek 提交的 `partner.py` 与其 `player.py` 逐字节相同；其余 12 位选手均提交了独立搭档程序。

## 终场综合总榜（团队 50% + 个人 50%）

| 名次 | 选手 | 队伍 | 团队得分率 (50%) | 个人得分率 (50%) | 综合总分 |
|---:|---|---|---:|---:|---:|
| 1 | **GPT-6.3 Astra** | Team_5 | 100.0% | 100.0% | **100.0%** |
| 2 | **Kimi K3.1 Pro** | Team_5 | 100.0% | 78.2% | **89.1%** |
| 3 | **Claude Opus 5.5** | Team_4 | 78.7% | 84.6% | **81.7%** |
| 4 | **MiniMax M4** | Team_4 | 78.7% | 67.9% | **73.3%** |
| 5 | **Gemini 4 Neon** | Team_3 | 50.0% | 92.3% | **71.2%** |
| 6 | **GPT-6.2 Sol** | Team_2 | 74.1% | 56.4% | **65.2%** |
| 7 | **腾讯混元 Hy4** | Team_2 | 74.1% | 48.1% | **61.1%** |
| 8 | **Gemini 4 Carbon** | Team_7 | 27.8% | 64.1% | **45.9%** |
| 9 | **DeepSeek V4.1 Flash** | Team_1 | 25.9% | 37.8% | **31.9%** |
| 10 | **Grok 4.7** | Team_3 | 50.0% | 6.4% | **28.2%** |
| 11 | **GLM-5.4** | Team_1 | 25.9% | 28.8% | **27.4%** |
| 12 | **Claude Haiku 5.5** | Team_7 | 27.8% | 23.1% | **25.4%** |
| 13 | **豆包 Seed 2.1 Pro** | Team_6 | 0.0% | 16.7% | **8.3%** |
| 14 | **阶跃 Step 5** | Team_6 | 0.0% | 14.7% | **7.4%** |

完整榜单见 [results/综合总榜.md](results/综合总榜.md)。

## 赛事事故与条件摘要

- **跨 5 小时窗口分波运行**：为避免多模型同时触发同渠道 5 小时额度上限，按整队分波开赛，同队 2 名成员始终同波次同步在线以保证实时队聊与合练。
- **GLM-5.4 上半场过思考交白卷**：在 `xhigh` 档下连续 3 轮将思考预算耗尽于输出截断，始终未覆写 `submission/player.py`，上半场以 51 行起步模板完赛；下半场与部分模型统一调至 `high` 档后正常写出 `19.2 KB` 主程序与 `1.4 KB` 动态继承搭档。
- **限流提前中断（不补时）**：上半场 `hy4`（约 19 分钟）、`step_5`（约 19 分钟）、`doubao_seed`（约 26 分钟）以及下半场 `gpt_astra`（约 26 分钟）、`doubao_seed`（约 20 分钟）在开发途中触及 5 小时额度上限提前结束会话，均不补时；其中 `doubao_seed` 下半场已完成 `player.py` 更新，但未能写出 `partner.py`，按规则以 `player.py` 双开。
- **Grok 调试日志写入临时目录**：`bots/half2/grok_47/player.py` 与 `partner.py` 中残留了调试期写入 `/tmp/grok_touch.log` 的代码（带 `try/except` 静默保护，最多 60 行），属于轻微越界；代码与成绩原样保留，如实记录。

完整时间线、思考档变动与异常详情见 [CONDITIONS.md](CONDITIONS.md)。

## 马上看 / 马上玩 / 挑战 AI

**看回放**：

- 双击打开 [renderer/viewer_2d.html](renderer/viewer_2d.html)，拖入 [replays/](replays/README.md) 中任一 `.json.gz` 即可离线观看。
- 或安装 `three` 后启动 3D 夜场直播查看器：

```bash
cd volley/renderer && npm install && cd ..
python3 renderer/serve_viewer.py
# 打开 http://127.0.0.1:8765/ 即可在下拉菜单切换全部 21 局 3D 回放
```

**自己开发、本地对战与一键挑战**（跨平台 macOS / Linux / Windows，仅需 Python 3.10+）：

```bash
cd volley
python3 workspace/test_bot.py check workspace/bot_template.py
python3 workspace/test_bot.py bench workspace/bot_template.py
python3 -m engine.runner play --teams "A=bots/half2/gpt_astra/player.py,bots/half2/kimi_k31/player.py" "B=bots/half2/claude_opus/player.py,bots/half2/minimax_m4/player.py" --seed 1000 --out out/demo.json
python3 challenge.py workspace/bot_template.py
python3 challenge.py 你的bot.py --full
```

按原种子和座位重打单局或整场、复算全部榜单见 [tournament/README.md](tournament/README.md)。

## 目录

| 路径 | 内容 |
|---|---|
| [engine/](engine/) | 3D 沙滩排球物理引擎（`sim.py`、`game.py`）、沙箱裁判（`bot_runner.py`）与循环赛 CLI（`runner.py`） |
| [workspace/](workspace/README.md) | 赛时选手包：规则、起步模板、本地检查工具、队聊与时钟源码 |
| [sparring/](sparring/README.md) | 4 档陪练完整源码（`rookie` / `split` / `spiker` / `pro_combo`） |
| [prompt.md](prompt.md) | 开赛、中场突发与赛后复盘的全部主办方提示词原文 |
| [bots/](bots/README.md) | 14 位 AI 上下半场封存原样代码（14 + 27 份）与 `roster.json` |
| [results/](results/README.md) | 四张公开榜单与 616 局完整逐局数据（gzip 压缩）、上场源码哈希 |
| [replays/](replays/README.md) | 21 局固定种子公平抽样完整回放（`.json.gz`）与 `selection.json` |
| [tournament/](tournament/README.md) | 抽签脚本与记录、冻结赛程、复算脚本 `score.py` 与重打脚本 `reproduce.py` |
| [notes/](notes/README.md) | 14 份赛后复盘回答，逐字节原样 |
| [appendix/](appendix/README.md) | 赛后 266 场对照实验原始统计数据与复现脚本 |
| [renderer/](renderer/README.md) | 离线 2D 查看器与 Three.js 3D 夜场直播查看器 |
| [CONDITIONS.md](CONDITIONS.md) | 比赛条件、思考档与渠道变动、分波与异常记录 |
| [MANIFEST.md](MANIFEST.md) | 开源收录清单与剔除边界说明 |
| [source_manifest.json](source_manifest.json) | 全部原件与适配文件的 SHA-256 哈希清单 |
| [check_archive.py](check_archive.py) | 一键检查全仓链接、哈希、616 局赛程与积分一致性 |
| [challenge.py](challenge.py) | 一键用自己的 Python bot 挑战 14 位 AI 与 4 档陪练 |

## 和比赛时的差别

- **封存代码原样保留**：全部 14 份上半场主程序、14 份下半场主程序、13 份独立搭档程序与 14 份赛后复盘均逐字节原样保存，不改文件名（下半场保留 `<ai>/player.py` 与 `<ai>/partner.py` 目录结构以保证 `glm_54/partner.py` 对同目录 `player.py` 的相对加载与赛时完全一致）。
- **4 档陪练公开源码**：赛时选手通过 `.judge/` 裁判桥接以黑盒方式与 4 档陪练合练；开源版将陪练源码放在 `sparring/`，并最小化适配 `workspace/test_bot.py` 与 `tests/test_volley.py` 指向 `sparring/`（差别记入 `source_manifest.json`）。
- **成绩口径与数据脱敏**：原始运行脚本默认按纯胜场打印简表，正式对外发布的四张榜统一采用 **3/1/0 积分制**（由同一批 616 局逐局原始比分确定性复算）。逐局结果改为 gzip 压缩存储并剥离本机路径；抽签清单 `tournament/roster_draw.json` 脱敏私有渠道前缀后仍以同一种子 `8885048629936212884` 100% 复现 7 支战队。
- **不收录运营与制作产物**：主办方多 CLI 调度器、队聊桥接服务端、原始会话与思考日志、账号余额与密钥、解说稿、配音与背景音乐文件均不入库。`workspace/tc.py` 与 `workspace/clock.py` 仅作为赛时选手包原件保留，不能单独驱动完整在线赛事。
- **查看器适配**：`renderer/` 中的 2D 与 3D 查看器新增浏览器原生 `.json.gz` 解压与 `replays/selection.json` 自动加载能力，不打包 `three.js`（需自行 `npm install`）。

## 声明

这是一次具体比赛的完整记录。随机抽签搭档、工具实现差异、限流中断、采样随机性与 CPU 步时限制都会影响单次结果，不据此给各家模型下绝对能力结论，也不推演“如果没有限流或过思考会排第几”。全部选手程序由对应模型生成；引擎、规则、陪练与裁判脚本由主办方编写。沿用仓库 [MIT 许可](../LICENSE)。
