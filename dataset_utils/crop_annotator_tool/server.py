#!/usr/bin/env python3
"""Crop Annotator – zero-dependency web server (Python stdlib only).

Launch:
    python crop_annotator_tool/server.py --dir data --port 8787

Then open http://localhost:8787 in a browser.
For remote access via SSH tunnel:
    ssh -L 8787:localhost:8787 user@host
"""

import argparse
import json
import os
import socket
import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, unquote

IMG_DIR = BASE_DIR = HTML_PATH = None
FILE_LIST = []

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
IMG_EXTS = set(MIME.keys())


class Handler(BaseHTTPRequestHandler):
    """Serves the annotator UI and image API."""

    def do_GET(self):
        p = unquote(urlparse(self.path).path)
        if p in ("", "/", "/index.html", "/annotator.html"):
            self._serve_file(HTML_PATH, "text/html; charset=utf-8")
        elif p == "/api/files":
            self._json(FILE_LIST)
        elif p.startswith("/api/image/"):
            fname = os.path.basename(p[len("/api/image/"):])
            fp = IMG_DIR / fname
            if fp.is_file():
                ct = MIME.get(fp.suffix.lower(), "application/octet-stream")
                self._serve_file(fp, ct, cache=86400)
            else:
                self.send_error(404)
        elif p == "/api/progress":
            pf = BASE_DIR / "annotation_progress.json"
            self._json(json.loads(pf.read_text()) if pf.exists() else {})
        else:
            self.send_error(404)

    def do_POST(self):
        p = unquote(urlparse(self.path).path)
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length)) if length else {}
        except (json.JSONDecodeError, ValueError):
            self.send_error(400, "Invalid JSON")
            return
        if p == "/api/progress":
            dest = BASE_DIR / "annotation_progress.json"
            dest.write_text(json.dumps(body, indent=2))
            self._json({"saved": str(dest)})
        elif p == "/api/export":
            dest = BASE_DIR / "crop_annotations.json"
            dest.write_text(json.dumps(body, indent=2))
            self._json({"saved": str(dest), "count": len(body)})
        else:
            self.send_error(404)

    # ── helpers ──────────────────────────────────────────────────
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(b))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b)

    def _serve_file(self, fp, ct, cache=0):
        data = Path(fp).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", len(data))
        self.send_header("Access-Control-Allow-Origin", "*")
        if cache:
            self.send_header("Cache-Control", f"public, max-age={cache}")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        # Suppress noisy per-image request logs
        if args and "/api/image/" in str(args[0]):
            return
        super().log_message(fmt, *args)


class ThreadedHTTPServer(HTTPServer):
    """Handle each request in its own thread."""
    allow_reuse_address = True
    address_family = socket.AF_INET

    def process_request(self, request, client_address):
        t = threading.Thread(target=self._go, args=(request, client_address), daemon=True)
        t.start()

    def _go(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


def main():
    ap = argparse.ArgumentParser(description="Crop Annotator web server")
    ap.add_argument("--dir", default="data", help="Image directory (with images/ subfolder)")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="0.0.0.0", help="Bind address (use 127.0.0.1 for local only)")
    a = ap.parse_args()

    global IMG_DIR, BASE_DIR, HTML_PATH, FILE_LIST
    BASE_DIR = Path(a.dir).resolve()
    sub = BASE_DIR / "images"
    IMG_DIR = sub if sub.is_dir() else BASE_DIR
    HTML_PATH = Path(__file__).parent / "annotator.html"
    if not HTML_PATH.exists():
        sys.exit(f"Missing {HTML_PATH}")
    FILE_LIST = sorted(f for f in os.listdir(IMG_DIR) if Path(f).suffix.lower() in IMG_EXTS)
    if not FILE_LIST:
        sys.exit(f"No image files found in {IMG_DIR}")

    print(f"\n  Crop Annotator Server")
    print(f"  {'─' * 40}")
    print(f"  Images : {len(FILE_LIST)}")
    print(f"  Dir    : {IMG_DIR}")
    print(f"  URL    : http://localhost:{a.port}")
    print(f"  Remote : ssh -L {a.port}:localhost:{a.port} user@host")
    print(f"\n  Press Ctrl+C to stop.\n")

    srv = ThreadedHTTPServer((a.host, a.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        srv.shutdown()


if __name__ == "__main__":
    main()
