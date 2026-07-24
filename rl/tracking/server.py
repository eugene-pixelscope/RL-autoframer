#!/usr/bin/env python3
"""Serve the dependency-free autoframer RL training dashboard."""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse


WEB_ROOT = Path(__file__).with_name("web")


def handler_for(run_dir: Path):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

        def json_response(self, value, status=200):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in {"/api/run", "/api/training/run"}:
                values = {}
                for name in ("run.json", "latest.json"):
                    source = run_dir / name
                    values[name[:-5]] = (json.loads(source.read_text(encoding="utf-8"))
                                               if source.is_file() else {})
                return self.json_response(values)
            if path in {"/api/metrics", "/api/training/metrics"}:
                source = run_dir / "metrics.jsonl"
                rows = [] if not source.is_file() else [
                    json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
                return self.json_response(rows)
            return super().do_GET()

        def log_message(self, format, *args):
            if args and str(args[0]).startswith("GET /api/"):
                return
            super().log_message(format, *args)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(args.run_dir.resolve()))
    print(f"RL training dashboard: http://{args.host}:{args.port}")
    print(f"tracking: {args.run_dir.resolve()}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
