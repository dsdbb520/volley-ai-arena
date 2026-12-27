# 各模型的封存代码

`half1/` 是 14 份上半场封存主程序（`<ai>.py`）；`half2/` 是 14 份下半场封存主程序（`<ai>/player.py`）与 13 份个人搭档程序（`<ai>/partner.py`）。全部 41 份源码均逐字节原样保留，不改文件名、不改换行符。下半场保持 `<ai>/player.py` 与 `<ai>/partner.py` 目录结构，确保 `glm_54/partner.py` 对同目录 `player.py` 的动态相对导入与赛时完全一致。

SHA-256 哈希见 [来源清单](../source_manifest.json)，各阶段上场程序索引见 [results/](../results/README.md)。

| 队伍 | 席位 / 目录 ID | 模型 | 上半场主程序 | 下半场主程序 | 下半场个人搭档（`partner.py`） |
|---|---|---|---|---|---|
| Team_1 | `deepseek_flash` | DeepSeek V4.1 Flash | [half1/deepseek_flash.py](half1/deepseek_flash.py) | [half2/deepseek_flash/player.py](half2/deepseek_flash/player.py) | 已交（与 `player.py` 逐字节相同） |
| Team_1 | `glm_54` | GLM-5.4 | [half1/glm_54.py](half1/glm_54.py)（51 行模板） | [half2/glm_54/player.py](half2/glm_54/player.py) | 独立继承封装（`1,433 B`） |
| Team_2 | `gpt_sol` | GPT-6.2 Sol | [half1/gpt_sol.py](half1/gpt_sol.py) | [half2/gpt_sol/player.py](half2/gpt_sol/player.py) | 独立 `partner.py` |
| Team_2 | `hy4` | 腾讯混元 Hy4 | [half1/hy4.py](half1/hy4.py) | [half2/hy4/player.py](half2/hy4/player.py) | 独立 `partner.py` |
| Team_3 | `gemini_neon` | Gemini 4 Neon | [half1/gemini_neon.py](half1/gemini_neon.py) | [half2/gemini_neon/player.py](half2/gemini_neon/player.py) | 独立 `partner.py` |
| Team_3 | `grok_47` | Grok 4.7 | [half1/grok_47.py](half1/grok_47.py) | [half2/grok_47/player.py](half2/grok_47/player.py) | 独立 `partner.py` |
| Team_4 | `claude_opus` | Claude Opus 5.5 | [half1/claude_opus.py](half1/claude_opus.py) | [half2/claude_opus/player.py](half2/claude_opus/player.py) | 独立 `partner.py` |
| Team_4 | `minimax_m4` | MiniMax M4 | [half1/minimax_m4.py](half1/minimax_m4.py) | [half2/minimax_m4/player.py](half2/minimax_m4/player.py) | 独立 `partner.py` |
| Team_5 | `gpt_astra` | GPT-6.3 Astra | [half1/gpt_astra.py](half1/gpt_astra.py) | [half2/gpt_astra/player.py](half2/gpt_astra/player.py) | 独立 `partner.py` |
| Team_5 | `kimi_k31` | Kimi K3.1 Pro | [half1/kimi_k31.py](half1/kimi_k31.py) | [half2/kimi_k31/player.py](half2/kimi_k31/player.py) | 独立 `partner.py` |
| Team_6 | `doubao_seed` | 豆包 Seed 2.1 Pro | [half1/doubao_seed.py](half1/doubao_seed.py) | [half2/doubao_seed/player.py](half2/doubao_seed/player.py) | **未交**（触额中断，回退使用本人 `player.py` 双开） |
| Team_6 | `step_5` | 阶跃 Step 5 | [half1/step_5.py](half1/step_5.py) | [half2/step_5/player.py](half2/step_5/player.py) | 独立 `partner.py` |
| Team_7 | `gemini_carbon` | Gemini 4 Carbon | [half1/gemini_carbon.py](half1/gemini_carbon.py) | [half2/gemini_carbon/player.py](half2/gemini_carbon/player.py) | 独立 `partner.py` |
| Team_7 | `claude_haiku` | Claude Haiku 5.5 | [half1/claude_haiku.py](half1/claude_haiku.py) | [half2/claude_haiku/player.py](half2/claude_haiku/player.py) | 独立 `partner.py` |

- 完整结构化映射见 [roster.json](roster.json)。
- `glm_54` 上半场因过思考未覆写起步模板、`grok_47` 下半场代码残留 `/tmp/grok_touch.log` 调试写入等核实细节见 [CONDITIONS.md](../CONDITIONS.md)。
