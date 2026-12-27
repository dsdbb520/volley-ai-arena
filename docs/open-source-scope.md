# 开源范围

这份说明写清楚本仓库公开什么、不公开什么、各部分用什么许可，以及目录如何组织。结构与边界参照 [`meow-ai-arena`](https://github.com/chen-006/meow-ai-arena) 的开源范围规范制定。

目标只有一个：拿到这个仓库的人，能看懂这场比赛比的是什么，能用一条命令核对抽签并重算出全部榜单，也能拿自己的程序按同样的引擎与规则直接挑战这 14 位 AI。

## 公开什么

**游戏本体**

- 3D 沙滩排球物理引擎源码（`engine/sim.py`、`game.py`）、进程沙箱裁判（`bot_runner.py`）与循环赛命令行入口（`runner.py`）。
- 4 档陪练完整源码（`sparring/`：赛时通过黑盒桥接给选手对练，开源公开源码）。
- 引擎单元测试（`tests/`）。

**比赛材料**

- 赛时选手包文件（`workspace/`：`RULES.md`、`bot_template.py`、`tc.py`、`clock.py` 逐字节原样；`test_bot.py` 仅适配开源 `sparring/` 目录路径，差别记录在 `volley/README.md` 与 `source_manifest.json`）。
- 提示词原文（`prompt.md`）：开赛（战术会议 + 上半场）、中场突发（下半场 + 个人赛）与赛后复盘问卷的全部主办方消息。
- 比赛条件（`CONDITIONS.md`）：14 位选手的模型、工具、思考档配置、分波次跑法、有效用时与全部异常/事故记录。

**选手作品与复盘**

- 14 位 AI 上半场封存程序（`bots/half1/`）与下半场封存主程序、个人搭档程序（`bots/half2/<ai>/player.py`、`partner.py`），逐字节原样、不改文件名、不改换行符。
- 14 份赛后复盘回答（`notes/`），逐字节原样。

**抽签、裁判、赛程与结果**

- 可审计随机抽签脚本与 64-bit 种子（`tournament/draw_teams.py`、`roster_draw.json`、`draw_record.md`），一条命令复现 7 支战队配对。
- 冻结赛程（`tournament/*.json.gz`）、616 局完整逐局数据（`results/*/results.json.gz`）、上场程序哈希清单（`programs.json`）与四张成绩表（中场、团队、个人、综合）。
- 复算脚本 `tournament/score.py`、单局/整场重打脚本 `tournament/reproduce.py`、一键挑战脚本 `challenge.py` 与全仓一致性验收脚本 `check_archive.py`。

**代表性回放与赛后实验**

- 固定种子公平抽样的 21 局完整逐帧回放（`replays/`：终场团队每队 1 局 + 个人赛每人 1 局，不挑反杀与名场面）。
- 赛后 266 场对照实验原始统计数据与一条命令可复现脚本（`appendix/`）。

**查看器与声音配置**

- 零依赖离线 2D 回放查看器与 Three.js 3D 夜场直播查看器（`renderer/`），不打包 `node_modules/` 等第三方依赖。
- 视频背景音乐清单（Mixkit 编号与作者）、自制音效做法与配音音色/参数说明（`audio/`）。

## 不公开什么

- **配音成品、音乐文件、解说稿、字幕与成片视频**：第三方配乐素材许可不允许再分发原文件，TTS 音频、台本与剪辑工程也不随代码仓库发布（配置和曲目清单见 `audio/`）。
- **选手原始会话记录与思考日志**：`*.stdout.jsonl`、`*.stderr.log`、原始思考流、工具调用明细与队伍完整聊天导出均不收录。
- **主办方运营与调度脚本**：多 CLI 并发调度器（`dispatch.py`、`run_league.py`）、自动收卷/看门狗脚本、私有中转渠道名、账号余额、API 密钥（`.env`）与本机绝对路径均不收录。
- **未播出或已废弃的内部原型与企划**：开发阶段试水淘汰的原型与未播出企划不收录。
- **第三方图片素材与依赖包**：不重复打包 `meow-ai-arena` 立绘与 `three.js` 安装包，分别注明出处与获取方式。

## 许可与署名

- 整个仓库采用 [MIT 许可](../LICENSE)。
- 第三方依赖按各自许可使用，见 [`volley/renderer/THIRD_PARTY_NOTICES.md`](../volley/renderer/THIRD_PARTY_NOTICES.md)。
- 角色名里的模型名与公司名属于各自权利人，仅用于标识参赛模型。
