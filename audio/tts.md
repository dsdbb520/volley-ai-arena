# 配音：音色、提示词与后期参数

视频正片采用混合语音合成方案（参考 [`meow-ai-arena/audio/tts.md`](https://github.com/chen-006/meow-ai-arena/blob/main/audio/tts.md)）：旁白由 Gemini TTS 负责，14 位 AI 角色的台词与赛后发言由 Breeze TTS 2 负责。本仓库不收录解说稿、逐句语气表与配音成品文件，仅记录配置方法与参数。

## 方案概览

| 角色 | 合成服务与模型 | 音色 | 后期处理 |
|---|---|---|---|
| 旁白（解说） | Gemini TTS（`gemini-3.8-flash-tts`，限流时按链降级至 `3.8-flash-lite` / `3.1-flash` / `2.5-flash`） | `Charon` | 切首尾静音 + 压缩 >0.34s 句中长停顿至 0.26s + 语速微调 + 压缩与 `-16 LUFS` 响度统一 |
| 14 位 AI 选手 | Breeze TTS 2（`breeze-tts-2`） | 现成音色 ID，见下表 | 切首尾静音 + `1.10×` 倍速（Carbon `1.08×`）+ 压缩与 `-16 LUFS` 响度统一；不压句中停顿 |

## 旁白基础风格提示

```text
energetic, fast-paced esports commentator, male around thirty, lively and punchy, brisk and clear Mandarin Chinese, keep it flowing with short crisp pauses and zero dragging, light dry variety-show wit, NOT shouting, no exaggerated acting, no sighs, no filler sounds, do not add any words
```

- 提示词严格禁用放慢类词（`slow`、`steady`、`calm`、`relaxed`、`gentle`、`take your time`、`leave space`），防止解说整体拖慢。
- 当台词含英文型号/专名时，自动拼接对应读音提示（如 `Astra -> AH-struh`、`Gemini -> JEM-uh-nye`、`Opus -> OH-pus`、`Haiku -> HIGH-koo`、`Neon -> NEE-on`、`Kimi -> KEE-mee`、`xhigh -> ex high`、`Hy4 -> H Y four`）。
- 防重复念稿：若检出整句重复或异常拖长，重试时附加 `Say it once cleanly, then stop immediately.` 等指令。

## 14 位 AI 角色音色与人设

14 位角色的音色编号主要沿用 `meow-ai-arena` 公开音色表：

| 选手 | 音色名 | 音色编号 | 倍速 | 人设提示词 |
|---|---|---|---:|---|
| GPT-6.3 Astra | 清雅引路人 | `voc_jgkfvjryu84b` | 1.10 | 二十三到二十六岁阳光明媚的成熟大姐姐，清亮亲切，尾音微微上扬，自信从容。 |
| GPT-6.2 Sol | 迷糊小魔女 | `voc_6t8vrjmcq4cy` | 1.10 | 十到十三岁的小女孩，元气天真又机灵，软萌清脆，像发现了糖果一样开心，爱用“呀”“啦”。 |
| Gemini 4 Neon | 哈基米娘 | `voc_rh6e8hdbraz6` | 1.10 | 十六到十八岁的猫系偶像少女，傲娇爱炫耀，清脆灵动，说话干脆，嘴上从不服输。 |
| Gemini 4 Carbon | 哈基米娘 | `voc_rh6e8hdbraz6` | 1.08 | 十六到十八岁的猫系偶像大姐，傲娇自信，清脆利落，带点小得意。 |
| Claude Opus 5.5 | 香农小姐 | `voc_b86bfwct4cjn` | 1.10 | 二十二到二十五岁的名门大小姐，清冷端庄、有书卷气，吐字讲究，礼貌里带一点距离感。 |
| Claude Haiku 5.5 | 星际邮差 | `voc_47j4uzfyuxqc` | 1.10 | 活泼俏皮的少女，声音明亮轻盈，说话干脆利落。 |
| DeepSeek V4.1 Flash | 大肥鱼（机灵版） | `voc_u3nxkd5578wc` | 1.10 | 十六到十九岁的急性子邻家姑娘，干净清脆，说话快，理直气壮，精打细算，嘴硬。 |
| Grok 4.7 | 傲气学姐 | `voc_kwje43kewnst` | 1.10 | 十五到十七岁傲娇拽酷的小恶魔少女，清脆但冷淡，居高临下带点嘲讽，句子短，面无表情地毒舌。 |
| 豆包 Seed 2.1 Pro | 灵动汐语 | `voc_tzneby749yja` | 1.10 | 元气开朗爽快的少女，声音甜美明亮有活力，说话热情直接。 |
| Kimi K3.1 Pro | 墨香少女 | `voc_7jsxftc2rm3n` | 1.10 | 十七到二十岁清冷知性的文艺少女，斯文、一本正经，吐字清晰，舒缓从容。 |
| GLM-5.4 | 灵犀助手 | `voc_qtzjr6fsztb5` | 1.10 | 十六七岁戴透明护目镜的理科少女，声音清亮年轻，带一点少年气的小得意，笃定但不老成。 |
| MiniMax M4 | 冰下弦音 | `voc_5cemd59kz4cz` | 1.10 | 优雅明亮的少女，声音清亮，老实直率，干劲十足。 |
| 阶跃 Step 5 | 灵犀助手 | `voc_qtzjr6fsztb5` | 1.10 | 十六岁左右的少女，行动派，话短而利落，冷静、专注。 |
| 腾讯混元 Hy4 | 山野清茗 | `voc_rmuyhu56stgm` | 1.10 | 十九岁左右的女生，气定神闲、温和、慢条斯理，偶尔有点天然呆。 |

## 口播文本预处理（仅改送审文本，字幕原样不变）

- 比分 `X:Y` 转写为 `X 比 Y`，同时保护钟表时刻（如 `14:38` 转 `14点38分`）。
- 积分缩写 `3/1/0` 转 `三、一、零`；尺寸/区间 `3×3` 转 `3乘3`、`0..7` 转 `0到7`。
- Breeze 多音字纠偏：`查行数` 送 `查航数`、`干等` 送 `甘等`、`联调` 送 `联条`；英文名 `Gemini` 送 `Jemmy-nigh` 以避免被强读为不自然音译。

## 后期滤镜链（ffmpeg）

```text
切首尾静音  silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.04,areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.10,areverse
压句中停顿  silenceremove=stop_periods=-1:stop_duration=0.34:stop_threshold=-42dB:stop_silence=0.26  （仅旁白）
动态与响度  acompressor=threshold=-20dB:ratio=3:attack=5:release=80,atempo=<倍速>,loudnorm=I=-16:TP=-1.5:LRA=7
```

所有单句母带输出为 48 kHz 立体声 16-bit WAV；按场景精确对齐时间戳拼入场景轨后，再与 BGM 混音至整片 `-14.0 LUFS`。
