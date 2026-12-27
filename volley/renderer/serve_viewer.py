#!/usr/bin/env python3
"""零依赖本地 HTTP 服务，用于浏览 Three.js 3D 沙滩排球夜场查看器与 21 局公开抽样回放。

用法（在 volley/ 目录下运行）：
  cd renderer && npm install && cd ..
  python3 renderer/serve_viewer.py
"""
from __future__ import annotations

import argparse
import http.server
import socketserver
from pathlib import Path

RENDERER_DIR = Path(__file__).resolve().parent
VOLLEY_ROOT = RENDERER_DIR.parent
THREE_DIR = RENDERER_DIR / "node_modules" / "three"
REPLAYS_DIR = VOLLEY_ROOT / "replays"


class StadiumHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean in ("/", ""):
            return str(RENDERER_DIR / "index.html")
        if clean in ("/2d", "/2d/"):
            return str(RENDERER_DIR / "viewer_2d.html")
        if clean.startswith("/three/"):
            return str(THREE_DIR / clean[len("/three/"):])
        if clean.startswith("/replays/"):
            return str(REPLAYS_DIR / clean[len("/replays/"):])
        return str(RENDERER_DIR / clean.lstrip("/"))

    def end_headers(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean.endswith(".json.gz"):
            self.send_header("Content-Encoding", "gzip")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        if path.endswith(".json.gz"):
            return "application/json; charset=utf-8"
        return super().guess_type(path)

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if not (THREE_DIR / "build" / "three.module.js").is_file():
        print("提示：未检测到 renderer/node_modules/three。请先在 renderer/ 运行 `npm install` 以启用 3D 视图；", flush=True)
        print(f"      或直接访问轻量 2D 查看器：http://{args.host}:{args.port}/2d", flush=True)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((args.host, args.port), StadiumHandler) as httpd:
        print(f"3D 沙滩排球直播查看器：http://{args.host}:{args.port}/", flush=True)
        print(f"2D 零依赖查看器：      http://{args.host}:{args.port}/2d", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
