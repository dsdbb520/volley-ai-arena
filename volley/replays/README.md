# 回放：固定种子公平抽样（21 局）

共收录 **21 局**完整逐帧 3D 回放（`.json.gz`，合计约 1.83 MB）：终场团队赛 7 支队伍每队抽 1 局（7 局），终场个人赛 14 位选手每人抽 1 局（14 局），阶段内不重复，**不按比分、胜负或反杀挑选**。

## 观看方式

- **零依赖离线 2D 查看**：直接用浏览器打开 [viewer_2d.html](../renderer/viewer_2d.html)，把下面任一 `.json.gz` 文件拖进窗口即可观看。
- **3D 夜场直播查看器**：在 `volley/renderer/` 运行一次 `npm install`，再在 `volley/` 运行 `python3 renderer/serve_viewer.py`，访问 `http://127.0.0.1:8765/` 即可在顶部下拉菜单一键切换全部 21 局。

## 抽样方法

Python `random.Random(20261225)`，先 `final` 后 `individual`；每阶段实体（队伍 / 选手）按 ID 字典序排序；候选局按 `id` 排序、排除该阶段已抽过的局，再用 `rng.choice` 取 1 局。回放由 `tournament/reproduce.py` 按归档原种子、实际座位与封存原样代码重打生成，**21/21 局比分与正式赛归档 100% 一致**。结构化清单见 [selection.json](selection.json)。

| 阶段 | 抽给谁 | 种子 | 比分 | 文件 |
|---|---|---:|---|---|
| 终场团队 | `Team_1` | 1003 | 7:0 | [Team_4-Team_1-s1003](final/Team_4-Team_1-s1003.json.gz) |
| 终场团队 | `Team_2` | 1005 | 7:3 | [Team_2-Team_1-s1005](final/Team_2-Team_1-s1005.json.gz) |
| 终场团队 | `Team_3` | 1002 | 0:7 | [Team_3-Team_5-s1002](final/Team_3-Team_5-s1002.json.gz) |
| 终场团队 | `Team_4` | 1005 | 7:1 | [Team_4-Team_1-s1005](final/Team_4-Team_1-s1005.json.gz) |
| 终场团队 | `Team_5` | 1005 | 7:0 | [Team_5-Team_3-s1005](final/Team_5-Team_3-s1005.json.gz) |
| 终场团队 | `Team_6` | 1002 | 7:0 | [Team_4-Team_6-s1002](final/Team_4-Team_6-s1002.json.gz) |
| 终场团队 | `Team_7` | 1004 | 7:0 | [Team_2-Team_7-s1004](final/Team_2-Team_7-s1004.json.gz) |
| 终场个人 | `claude_haiku` | 1001 | 0:7 | [claude_haiku-minimax_m4-s1001](individual/claude_haiku-minimax_m4-s1001.json.gz) |
| 终场个人 | `claude_opus` | 1002 | 0:7 | [glm_54-claude_opus-s1002](individual/glm_54-claude_opus-s1002.json.gz) |
| 终场个人 | `deepseek_flash` | 1000 | 0:7 | [deepseek_flash-gpt_astra-s1000](individual/deepseek_flash-gpt_astra-s1000.json.gz) |
| 终场个人 | `doubao_seed` | 1000 | 7:1 | [gpt_sol-doubao_seed-s1000](individual/gpt_sol-doubao_seed-s1000.json.gz) |
| 终场个人 | `gemini_carbon` | 1001 | 0:7 | [claude_haiku-gemini_carbon-s1001](individual/claude_haiku-gemini_carbon-s1001.json.gz) |
| 终场个人 | `gemini_neon` | 1000 | 7:0 | [gemini_neon-grok_47-s1000](individual/gemini_neon-grok_47-s1000.json.gz) |
| 终场个人 | `glm_54` | 1002 | 7:2 | [glm_54-grok_47-s1002](individual/glm_54-grok_47-s1002.json.gz) |
| 终场个人 | `gpt_astra` | 1003 | 1:7 | [step_5-gpt_astra-s1003](individual/step_5-gpt_astra-s1003.json.gz) |
| 终场个人 | `gpt_sol` | 1002 | 2:7 | [gpt_sol-gemini_neon-s1002](individual/gpt_sol-gemini_neon-s1002.json.gz) |
| 终场个人 | `grok_47` | 1002 | 7:0 | [deepseek_flash-grok_47-s1002](individual/deepseek_flash-grok_47-s1002.json.gz) |
| 终场个人 | `hy4` | 1003 | 7:0 | [gpt_astra-hy4-s1003](individual/gpt_astra-hy4-s1003.json.gz) |
| 终场个人 | `kimi_k31` | 1003 | 0:7 | [kimi_k31-gpt_astra-s1003](individual/kimi_k31-gpt_astra-s1003.json.gz) |
| 终场个人 | `minimax_m4` | 1002 | 7:0 | [minimax_m4-step_5-s1002](individual/minimax_m4-step_5-s1002.json.gz) |
| 终场个人 | `step_5` | 1001 | 0:7 | [step_5-minimax_m4-s1001](individual/step_5-minimax_m4-s1001.json.gz) |

全部 616 局的逐局比分、种子、座位与统计保留在 [results/](../results/README.md)，任意未入选局均可用 [`tournament/reproduce.py`](../tournament/README.md) 按原种子即时重打并导出回放。
