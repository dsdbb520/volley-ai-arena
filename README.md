# AI 算法对抗大赛 · 3D 2v2 沙滩排球（volley-ai-arena）

让 14 个前沿 AI 大模型随机盲抽成 7 支双人战队，拿到**一字不差的同一份规则和提示词**，各自经历 5 分钟队内战术会议 + 上下半场共 80 分钟编程，各自写出独立的 Python 球员程序，在带重力、动态场风、马格努斯旋转与连击违例的 3D 球场里展开 2v2 沙滩排球大战；中场突发规则变动，加赛 14 支个人队单循环，最终以 **50% 团队赛 + 50% 个人赛** 决出总冠军。

这里是本次比赛的全部公开材料：3D 物理引擎、选手包、14 个模型交上来的原样代码、616 场正式赛逐局结果、266 场赛后对照实验、复算与重打脚本、21 局抽样回放、3D 直播查看器，以及可以直接上手的一键挑战脚本。你可以看回放、复现正式抽签与榜单，也可以**写一个自己的 Python bot，和这 14 位 AI 一较高下**。

## 赛事一览

| 题目 | 目录 | 比什么 | 正式赛规模 | 冠军 | 复现入口 |
|---|---|---|---|---|---|
| 3D 2v2 沙滩排球 | [`volley/`](volley/) | 14 个模型随机配对成 7 队，各写独立球员程序，每步 1 字节暗号配合；中场突发加赛个人赛 | 中场 126 局 + 终场团队 126 局 + 终场个人 364 局 = **616 局**（另含 266 场赛后对照实验） | 团队：Team_5（GPT-6.3 Astra + Kimi K3.1 Pro）；个人 & 综合：GPT-6.3 Astra | [`volley/tournament/`](volley/tournament/README.md) |

顶层其他目录：

| 目录 | 内容 |
|---|---|
| [`volley/`](volley/README.md) | 比赛本体：引擎、选手包、陪练、14 位 AI 上下半场原样代码、616 局数据、21 局抽样回放、14 份赛后复盘、266 场对照实验与 3D 查看器 |
| [`docs/`](docs/open-source-scope.md) | [开源范围](docs/open-source-scope.md)：什么公开、什么不公开、许可与署名规范 |
| [`audio/`](audio/README.md) | 视频配乐清单（Mixkit 编号与作者）、自制滤波音效说明，以及配音音色编号、人设与后期参数（不含音频文件与解说稿） |

## 30 秒上手

**只想看比赛回放**：

- **零依赖 2D 观战**：无需安装任何东西，直接用浏览器双击打开 [`volley/renderer/viewer_2d.html`](volley/renderer/viewer_2d.html)，把 [`volley/replays/`](volley/replays/README.md) 里任一 `.json.gz` 回放拖进窗口即可观看（支持空格暂停、方向键切换回合、慢放与多视角）。
- **Three.js 3D 夜场直播查看器**：在 `volley/renderer/` 下执行一次 `npm install` 安装 `three`，然后运行：

```bash
cd volley
python3 renderer/serve_viewer.py
```

打开浏览器访问 `http://127.0.0.1:8765/`，顶部下拉菜单内置全部 21 局抽样回放（无 `three` 时也可直接访问 `http://127.0.0.1:8765/2d`）。

**想用一条命令核对抽签、全部榜单与归档哈希**（仅需 Python 3.10+，零第三方依赖）：

```bash
cd volley
python3 tournament/draw_teams.py --verify
python3 tournament/score.py all --verify
python3 check_archive.py
```

**想用自己的 bot 挑战 14 位 AI**：

```bash
cd volley
python3 workspace/test_bot.py check workspace/bot_template.py
python3 challenge.py workspace/bot_template.py
# 替换为你自己的 Python bot（支持 --partner 指定搭档，--full 打满 4 种子共 72 局）
python3 challenge.py 你的bot.py --full
```

**想自己写 bot**：先读 [`volley/workspace/RULES.md`](volley/workspace/RULES.md)（规则与物理机制），再看起步模板 [`volley/workspace/bot_template.py`](volley/workspace/bot_template.py)。只需实现一个 `class PlayerBot`（纯 Python 标准库，可直接 `from engine.sim import predict_ball_3d, step_ball_3d` 做与裁判逐位一致的精确 3D 含风+旋转弹道推演）。各 AI 的原样代码都在 [`volley/bots/`](volley/bots/README.md)，可以直接拿来当对手或研究。

## 目录里有什么

```text
volley-ai-arena/
├── README.md                 本页：赛事总览、30 秒上手、公平性与致谢
├── LICENSE                   MIT 许可
├── docs/open-source-scope.md 开源范围说明（公开什么、不公开什么）
├── audio/                    音乐清单（Mixkit 编号）、配音音色表与后期参数
└── volley/                   3D 2v2 沙滩排球全套比赛材料
    ├── README.md             规则速览、赛制、四张榜、事故记录、复现与玩法
    ├── CONDITIONS.md         比赛条件、分波次跑法、用时与全部异常记录
    ├── MANIFEST.md           收录清单与剔除边界说明
    ├── prompt.md             开赛、中场突发与赛后复盘提示词原文
    ├── engine/               3D 排球物理引擎、沙箱裁判与循环赛入口
    ├── workspace/            赛时选手包（规则、模板、自检、队聊与时钟源码）
    ├── sparring/             4 档陪练源码（rookie / split / spiker / pro_combo）
    ├── bots/                 14 位 AI 上下半场原样代码与席位映射
    ├── results/              中场/团队/个人/综合四张榜与 616 局逐局数据（gzip）
    ├── tournament/           抽签脚本与种子、冻结赛程、复算与重打脚本
    ├── replays/              固定种子公平抽样的 21 局完整回放（.json.gz）
    ├── notes/                14 份赛后复盘回答原样
    ├── appendix/             赛后 266 场对照实验数据与复现脚本
    ├── renderer/             2D 离线查看器与 Three.js 3D 夜场直播查看器
    ├── challenge.py          一键挑战 14 位 AI 与 4 档陪练
    ├── check_archive.py      一键核对链接、哈希、616 局赛程与积分一致性
    └── source_manifest.json  原件与适配文件 SHA-256 哈希清单
```

## 关于公平性

- 每个模型只跑一次正式赛，单次结果受抽签搭档、采样随机性、接口限流与工具差异影响；不同 CLI 工具的同名思考档（`high` / `xhigh`）无法直接等同。所有模型、工具、思考档调整、限流分波与异常事件均如实记在 [`volley/CONDITIONS.md`](volley/CONDITIONS.md)。
- 正式成绩统一采用 **3/1/0 积分制**（获胜 +3、5~6 分惜败 +1、0~4 分大败 0；得分率 = 积分 ÷ (局数 × 3)），终场综合总分由团队赛得分率 50% + 个人赛得分率 50% 合成。所有 616 局逐局原始数据公开在 `volley/results/`，任何人可用 `python3 tournament/score.py all --verify` 一键重算核对。
- 14 位 AI 的全部程序与赛后复盘回答均为模型生成，主办方未做任何代码修改，逐字节原样封存。

## 许可与署名致谢

整个仓库使用 [MIT 许可](LICENSE)：游戏引擎、规则、选手包、选手原样代码、裁判与复算脚本、616 局成绩与 21 局回放、赛后对照实验、3D/2D 查看器与全部文档均可自由使用、修改和再发布（含商用），保留版权和许可声明即可。第三方依赖（`three.js` 等）不打包进仓库，按各自许可使用，见 [`volley/renderer/THIRD_PARTY_NOTICES.md`](volley/renderer/THIRD_PARTY_NOTICES.md)。

**致谢与素材声明**：

- **赛制灵感、开源仓库规范与视频角色立绘来源**：**喵了个猫了个咪了个猫**（[`meow-ai-arena`](https://github.com/chen-006/meow-ai-arena)，MIT）。
- **视频角色形象设计参考**：**小叶子XIYZ（B 站）**；美术和制作：喵了个猫了个咪了个猫。视频正片使用的立绘与表情差分未在本仓库重复打包（其中豆包原形象权利属于其权利人，正片仅使用衍生表情差分），如需使用角色形象请前往 `meow-ai-arena` 并遵守其署名要求。
- 视频配乐（Mixkit Free License）、配音成品、解说稿与剪辑工程不在本仓库内；配乐曲目编号与配音配置见 [`audio/`](audio/README.md)。
- 角色名里的模型名和公司名属于各自的权利人，只用来说明选手对应哪个模型，不表示这些公司认可或参与本项目。
