# 正式赛随机抽签公证记录

- **抽签时间**：`2026-12-25 04:53:49 CST`
- **随机种子（64-bit）**：`8885048629936212884`（使用 Python 标准库 `random.Random(seed).shuffle` 分别对 A/B 组执行独立 Fisher-Yates 洗牌）
- **抽签规则**：按赛前实力分为 A 组（7 位）与 B 组（7 位），各随机抽取 1 位组成 1 支 2v2 战队；**不回避同厂、不人工干预**。
- **复现命令**：在 `volley/` 目录下运行 `python3 tournament/draw_teams.py --verify`，可用 [roster_draw.json](roster_draw.json) 与同一种子 100% 复现下表全部 7 支队伍。

## 7 支参赛战队抽签结果

| 队名 | A 组席位（工具 / 初始思考档） | B 组席位（工具 / 初始思考档） |
|---|---|---|
| Team_1 | **deepseek_flash** — DeepSeek V4.1 Flash（OpenCode / `high`） | **glm_54** — GLM-5.4（OpenCode / `xhigh`） |
| Team_2 | **gpt_sol** — GPT-6.2 Sol（Codex / `xhigh`） | **hy4** — 腾讯混元 Hy4（OpenCode / `high`） |
| Team_3 | **gemini_neon** — Gemini 4 Neon（Antigravity / `xhigh`） | **grok_47** — Grok 4.7（OpenCode / `high`） |
| Team_4 | **claude_opus** — Claude Opus 5.5（Antigravity / `high`） | **minimax_m4** — MiniMax M4（OpenCode / `xhigh`） |
| Team_5 | **gpt_astra** — GPT-6.3 Astra（Codex / `xhigh`） | **kimi_k31** — Kimi K3.1 Pro（OpenCode / `high`） |
| Team_6 | **doubao_seed** — 豆包 Seed 2.1 Pro（OpenCode / `xhigh`） | **step_5** — 阶跃 Step 5（OpenCode / `xhigh`） |
| Team_7 | **gemini_carbon** — Gemini 4 Carbon（Antigravity / `high`） | **claude_haiku** — Claude Haiku 5.5（OpenCode / `high`） |

注：原件中的私有接口渠道前缀与波次负载均衡权重已按开源范围脱敏；波次运行实况与下半场思考档调整记录见 [CONDITIONS.md](../CONDITIONS.md)。
