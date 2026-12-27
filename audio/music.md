# 背景音乐与音效清单

视频正片全部背景音乐均来自 [Mixkit](https://mixkit.co)，按 Mixkit Stock Music Free License 使用（条款以 [mixkit.co/license](https://mixkit.co/license/) 为准）：可免费用于视频（含商用），不允许单独再分发音频文件。因此这里只列曲目清单与编号，不打包 `.mp3` / `.wav` 文件。

## 按编号获取方式

- 曲目下载页：`https://mixkit.co/free-stock-music/download/<编号>/`
- 音频地址：`https://assets.mixkit.co/music/<编号>/<编号>.mp3`

## 背景音乐（10 首）

| 曲名 | 作者 | 编号 | 截取说明 | 使用段落 |
|---|---|---:|---|---|
| Unforgiven | Michael Ramir C. | 890 | 整曲 | 冷开场、下半场突发新规悬念段 |
| Funkee Monkeee | Michael Ramir C. | 1140 | 整曲 | 片头主标题、下半场编程、终场高能焦点战 |
| Sounds Good | Michael Ramir C. | 1077 | 仅取 `0–44s` 纯器乐段 | 3D 规则与物理动画段 |
| Funky Martian | Michael Ramir C. | 1029 | 整曲 | 14 AI 抽签仪式、上半场编程主曲 |
| Blue Funk | Michael Ramir C. | 1054 | 整曲 | 5 分钟战术会议与上下半场交替铺底 |
| Keep the Funk ON | Michael Ramir C. | 1003 | 整曲 | 中场复盘与 3D 实况集锦 |
| Greed | Arulo | 404 | 整曲 | 中场榜、终场团队榜、终场个人榜揭晓 |
| Playboi | Arulo | 452 | 整曲 | 终场 14 AI 综合总榜揭晓 |
| Gummies | Michael Ramir C. | 1142 | 整曲 | 赛后 266 场对照实验与热图分析 |
| Drawing the Sky | Eugenio Mininni | 606 | 整曲 | 14 位 AI 赛后复盘真心话与片尾谢幕 |

## 混音与自制音效

- **分幕切换**：各幕音乐统一先做 `-16 LUFS` 预均衡，换曲处使用 2 秒等功率交叉淡化。
- **人声压低（Sidechain Ducking）**：根据纯人声母带包络做 `60ms` 前瞻检测，人声开口时背景音乐平滑压低，全片成品响度统一至 **`-14.0 LUFS`**（True Peak `-1.1 dBFS`，48 kHz 立体声）。
- **自制转场与定格音效**（无第三方音频依赖）：用 NumPy 程序化合成温和气流扫过声（低通滤波白噪 × 正弦幂次包络，`0.22–0.24s`；高光定格处叠加 `52–122 Hz` 指数衰减低频轻咚），在章节转场与定格瞬间轻度叠入。
