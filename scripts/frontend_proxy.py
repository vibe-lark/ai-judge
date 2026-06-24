#!/usr/bin/env python3
from __future__ import annotations

import argparse
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "app" / "templates" / "index.html"
STATIC_DIR = ROOT / "app" / "static"
LOG_DIR = ROOT / "logs"


class FrontendProxyHandler(BaseHTTPRequestHandler):
    backend_url = "http://127.0.0.1:3901"

    def do_GET(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy()
            return
        self._serve_static()

    def do_POST(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy()
            return
        self.send_error(404)

    def do_OPTIONS(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy()
            return
        self.send_response(204)
        self.end_headers()

    def do_PUT(self) -> None:
        self._proxy_or_404()

    def do_PATCH(self) -> None:
        self._proxy_or_404()

    def do_DELETE(self) -> None:
        self._proxy_or_404()

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), fmt % args))

    def _proxy_or_404(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy()
            return
        self.send_error(404)

    def _serve_static(self) -> None:
        path = urlsplit(self.path).path
        if path in {"", "/"}:
            self._send_file(INDEX_PATH, "text/html; charset=utf-8")
            return
        if path.startswith("/judge") or path.startswith("/arena") or path.startswith("/ai-judge"):
            self._proxy()
            return
        if path.startswith("/logs/"):
            rel = path.removeprefix("/logs/")
            target = (LOG_DIR / rel).resolve()
            if not _is_relative_to(target, LOG_DIR.resolve()) or not target.is_file():
                self.send_error(404)
                return
            self._send_file(target, "text/plain; charset=utf-8")
            return
        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            target = (STATIC_DIR / rel).resolve()
            if not _is_relative_to(target, STATIC_DIR.resolve()) or not target.is_file():
                self.send_error(404)
                return
            mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            if mime.startswith("text/") or mime in {"application/javascript", "application/json"}:
                mime += "; charset=utf-8"
            self._send_file(target, mime)
            return
        self.send_error(404)

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self) -> None:
        target_url = self.backend_url + self.path
        body = self._read_body()
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "connection", "content-length"}
        }
        request = Request(target_url, data=body, headers=headers, method=self.command)
        try:
            with urlopen(request, timeout=120) as response:
                response_body = response.read()
                self.send_response(response.status)
                self._copy_response_headers(response.headers.items(), len(response_body))
                self.end_headers()
                self.wfile.write(response_body)
        except HTTPError as error:
            response_body = error.read()
            self.send_response(error.code)
            self._copy_response_headers(error.headers.items(), len(response_body))
            self.end_headers()
            self.wfile.write(response_body)
        except URLError as error:
            message = ("Backend unavailable: %s" % error.reason).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

    def _read_body(self) -> bytes | None:
        content_length = int(self.headers.get("Content-Length") or "0")
        if content_length <= 0:
            return None
        return self.rfile.read(content_length)

    def _copy_response_headers(self, headers: object, content_length: int) -> None:
        for key, value in headers:
            lower = key.lower()
            if lower in {"connection", "transfer-encoding", "content-encoding", "content-length"}:
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(content_length))


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve InsightTalk frontend and proxy /api to backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3900)
    parser.add_argument("--backend", default="http://127.0.0.1:3901")
    args = parser.parse_args()

    FrontendProxyHandler.backend_url = args.backend.rstrip("/")
    server = ThreadingHTTPServer((args.host, args.port), FrontendProxyHandler)
    print("Frontend listening on http://%s:%s, proxying /api to %s" % (args.host, args.port, FrontendProxyHandler.backend_url), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
