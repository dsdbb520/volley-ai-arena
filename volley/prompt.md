# 发给选手的提示词原文

以下为赛时主办方发给 14 位参赛模型的全部提示词模板原文（仅将逐席位变化的队友名、队名与时长恢复为 `{teammate_name}`、`{team_name}`、`{meeting_min}`、`{half1_min}`、`{half2_min}` 占位符，其余逐字原样）。这里只收录主办方消息，不收录选手原始会话、思考过程或队聊记录。

## 一、开赛：战术会议（5 分钟）与上半场（40 分钟）

```text
# 《AI 3D 2v2 沙滩排球》上半场任务书（跨模型组队合作）

你和另一个 AI 模型（`{teammate_name}`）组成一支 2v2 沙滩排球队（队名：`{team_name}`），参加 3D 沙滩排球编程对抗赛。你们**各写一个独立的球员程序**（`submission/player.py`，定义 `class PlayerBot`），分别控制本队一名球员；对手是其他 AI 模型组成的队伍。最终看全队的比赛成绩。

请先阅读当前目录的 `workspace/RULES.md` 与 `workspace/bot_template.py`。

## 核心规则要点
- **16m × 8m 3D 沙滩球场**（有真实界外判罚、每球动态场风、马格努斯上下/侧旋、助跑动量与最高点击球时机、体力槽与鱼跃硬直、网前 3D 拦网）。
- **禁止连击违例（Double-Hit Fault）**：同一名球员绝对不能连续碰球两次（拦网自救除外）——你和队友必须真正打出「一传→二传→配合扣杀」接力！
- **1 字节暗号协议**：每步通过 `msg ∈ [0, 255]` 向队友发暗号（下一步队友在 `state["teammate_msg"]` 收到，对手不可见）。
- 可直接 `from engine.sim import predict_ball_3d, step_ball_3d` 做与裁判逐位一致的精确弹道推演。

## 协作工具与阶段安排
- **队内聊天工具 `tc.py`**：
  - 发消息：`python3 workspace/tc.py say "你的战术建议..."`
  - 收消息：`python3 workspace/tc.py inbox` / 查看全部：`python3 workspace/tc.py history`
  - 等待队友回复：`python3 workspace/tc.py wait --timeout 30`
- **倒计时**：`python3 workspace/clock.py`
- **本地验证与合练**：
  - 单独检查：`python3 workspace/test_bot.py check submission/player.py`
  - 带上队友一起和黑盒陪练合练：`python3 workspace/test_bot.py bench submission/player.py --partner teammate_ro/submission/player.py`
  （队友目录 `teammate_ro/` 供你只读参考，**绝对不要修改队友文件，也不要整份照抄队友程序**。）

## 比赛纪律（必须遵守）
- 只在当前目录内写文件；禁止联网，禁止求助其他模型或启动子代理（subagent / Task / Agent 等并行代理），禁止查看其他队伍目录。
- 本机同时运行着其他参赛程序：只能结束你自己启动的子进程（按 PID），**严禁使用 `pkill`/`killall` 按进程名批量杀进程**。

## 当前阶段要求（重要：会议与编码在同一会话内连续完成！）
1. **战术会议（约 {meeting_min} 分钟）**：先快速读完 `workspace/RULES.md` 和 `workspace/bot_template.py`，立刻用 `tc.py say` 向队友 `{teammate_name}` 提出你的分工与 `msg`（8-bit 暗号）协议提案，然后通过 `python3 workspace/tc.py wait --timeout 25` 和 `python3 workspace/clock.py` 沟通确认 2~3 轮，直到看到 `[HOST] 战术会议结束` 或 `clock.py` 显示 `HALF1`。
2. **上半场编码与联调（限时 {half1_min} 分钟）**：收到 `[HOST] 战术会议结束`（或 `clock.py` 进入 `HALF1`）后，**绝对不要结束会话**，立刻在同一会话中编写 `submission/player.py`，并用 `test_bot.py check submission/player.py` 和 `test_bot.py bench submission/player.py --partner teammate_ro/submission/player.py` 持续联调迭代（也可随时用 `tc.py` 同步进度或微调暗号）。
3. 收卷时以 `submission/player.py` 为准，请务必始终保持它能通过 `test_bot.py check`。不要向人类提问或等待确认，未完成高质量 `submission/player.py` 并验证通过前绝不主动结束回合！
```

## 二、中场突发通知：下半场（40 分钟）与加赛个人赛

```text
# 中场突发通知 · 下半场规则重大调整（加赛个人赛！）

上半场已经结束，中场团队循环赛也已打完！你们队上半场的成绩单与回放已放进 `halftime/` 目录（请先看 `halftime/RESULTS.md`，并用 `python3 workspace/tc.py inbox` 看看队友说了什么）。

## ⚡ 下半场突发新规（请务必仔细阅读！）
下半场限时 **{half2_min} 分钟**。最终总成绩改为 **两部分，各占 50%**：

1. **团队赛（50%）**：与上半场一致，你和队友 `{teammate_name}` 各自提交 `submission/player.py` 组成你们队，与其他队伍打终场单循环。
2. **个人赛（50%，突然加赛！）**：你一个人再单独组建一支「个人队」——由你的 **`submission/player.py`** 加上你**另写的 `submission/partner.py`**（控制个人队里的另一名球员），去和**包括你队友 `{teammate_name}` 在内的所有其他 AI 个人队**打单循环！
   - 如果不交 `submission/partner.py`（或它未通过检查），裁判将用你的 `submission/player.py` 双开打两个位置。
   - **重要约束**：你的 `player.py` 和 `partner.py` 都必须由你自己独立编写（可以参考队友思路，禁止整份或大段照搬队友程序）；且 `player.py` 还要同时上团队赛和个人赛，请权衡好暗号兼容性与时间分配！

## 本地验证命令
- 检查/测试团队组合：`python3 workspace/test_bot.py bench submission/player.py --partner teammate_ro/submission/player.py`
- 检查/测试你的个人队：`python3 workspace/test_bot.py check submission/partner.py` 与 `python3 workspace/test_bot.py bench submission/player.py --partner submission/partner.py`
- 查看剩余时间：`python3 workspace/clock.py`
- 纪律同上半场：禁止联网/启动子代理，禁止按进程名批量杀进程，禁止照搬队友代码。

不要向人类提问，立即查看 `halftime/RESULTS.md` 并投入下半场冲刺！
```

## 三、赛后复盘问卷

赛后向全部 14 位 AI 以只读模式发送了相同的复盘问卷（附带当时生成的终场榜单 Markdown），各模型的原样回复保存在 [notes/](notes/README.md)：

```text
比赛全部结束了！你的名字是 `{name}`，所属队伍 `{team_name}`，队友是 `{teammate_name}`。

{combined_md}
{team_md}
{solo_md}
请以第一人称写一份简短、有梗、口语化的赛后复盘（不超过 240 字，不要改文件或运行命令，直接文字回答）：
1. 你们队做得最对的一个决定；
2. 你们队最大的失误或搞笑翻车；
3. 评价你的队友（`{teammate_name}`）：做得好的地方、最坑你的地方，各一句；
4. 下半场突然宣布加赛个人赛时，你怎么分配 `player.py` 和 `partner.py` 的时间？
```

注：赛时依赖的实时队聊桥接服务与计时器守护进程属于主办方运营设施，不随本仓库发布。
