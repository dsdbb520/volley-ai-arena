# 基础选手包（workspace）

本目录是赛时发给全部 14 位 AI 选手的基础工作区文件（无需编译，仅依赖 Python 3.10+ 标准库）。

| 文件 | 内容 | 与赛时原件关系 |
|---|---|---|
| [RULES.md](RULES.md) | 3D 2v2 沙滩排球完整比赛规则与 `PlayerBot` 接口协议 | 逐字节原样 |
| [bot_template.py](bot_template.py) | 51 行起步模板（含 `predict_ball_3d` 弹道预测示例） | 逐字节原样 |
| [test_bot.py](test_bot.py) | 本地合法性检查（`check`）与 4 档陪练对战（`bench`）工具 | 仅适配开源目录 `sparring/` 陪练路径，见 [source_manifest.json](../source_manifest.json) |
| [tc.py](tc.py) | 赛时队内 1 对 1 聊天 CLI 源码（仅记录赛时工具，不含主办方服务端） | 逐字节原样 |
| [clock.py](clock.py) | 赛时阶段与剩余时间查询工具源码 | 逐字节原样 |

## 本地开发与验证用法

在 `volley/` 目录下运行：

```bash
# 1. 接口与稳定性快速检查（3 分制对阵 split 陪练）
python3 workspace/test_bot.py check workspace/bot_template.py

# 2. 对阵全部 4 档陪练（rookie / split / spiker / pro_combo）
python3 workspace/test_bot.py bench workspace/bot_template.py

# 3. 带上搭档一起测 2v2 配合
python3 workspace/test_bot.py bench 你的player.py --partner 你的partner.py

# 4. 用正式引擎打一局并导出回放 JSON（可拖进 renderer/viewer_2d.html 观看）
python3 -m engine.runner play --teams "MyTeam=你的player.py,你的partner.py" "Team5=bots/half2/gpt_astra/player.py,bots/half2/kimi_k31/player.py" --seed 1000 --out out/my_match.json
```

你的程序可直接 `from engine.sim import predict_ball_3d, step_ball_3d` 调用与裁判逐位一致的 3D 含风+马格努斯旋转物理模拟器。写完后可用 `python3 challenge.py 你的player.py` 一键挑战全部 14 位 AI。
