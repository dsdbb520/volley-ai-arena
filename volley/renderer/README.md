# 回放查看器与 3D 渲染器

本目录提供两套查看 `volley` 回放（`.json` 或 `.json.gz`）的工具：

| 文件 | 形态 | 依赖 | 用途 |
|---|---|---|---|
| [viewer_2d.html](viewer_2d.html) | 单文件离线 2D 观战回放器 | **零依赖**（任意现代浏览器双击即用） | 拖入 `replays/` 中任意 `.json.gz` 或本地打出的 `.json` 立即观看 |
| [index.html](index.html) + [stage.js](stage.js) | Three.js 电影级 3D 夜场沙滩排球直播查看器 | `three@0.170.0`（`npm install`）+ 本地 HTTP 服务 | 视频同款 3D 球场视角、实时抛物线、动态风标、网前拦网与扣杀特效 |
| [serve_viewer.py](serve_viewer.py) | 零依赖 Python 本地静态服务 | Python 3.10+ | 自动挂载 `replays/selection.json` 全部 21 局抽样回放 |
| [package.json](package.json) | `three` 版本声明 | Node.js / npm | 安装 `three@0.170.0` 到 `node_modules/`（不入库） |

## 快速使用

### 方式一：零安装离线 2D 观战

用浏览器直接打开 [`viewer_2d.html`](viewer_2d.html)，把 [`../replays/`](../replays/README.md) 里任意 `.json.gz` 文件拖进页面（或点右上角“打开回放”）即可播放。

### 方式二：Three.js 3D 夜场直播查看器

首次使用先安装 `three`（不入库）：

```bash
cd volley/renderer
npm install
cd ..
python3 renderer/serve_viewer.py
```

随后打开浏览器访问：

- **3D 直播查看器**：`http://127.0.0.1:8765/`（顶部下拉菜单可直接切换全部 21 局抽样回放，也支持拖拽任意 `.json` / `.json.gz` 回放文件）
- **2D 轻量查看器**：`http://127.0.0.1:8765/2d`

### 快捷键

- `Space`：播放 / 暂停
- `←` / `→`：切换上一回合 / 下一回合
- 顶部支持切换 `0.25x / 0.5x / 1x / 2x` 倍速、关键击球自动慢放开关与多机位视角。

## 和视频正片的差别

- 开源版不打包 `three.js` 安装包、音频素材（Mixkit BGM / 配音）与角色立绘；视频正片的解说台本、配音与图文动画包装不在本仓库内。
- 第三方依赖许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
