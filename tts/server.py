#!/usr/bin/env python3
"""Serve a local speech form and return generated audio directly."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
from pathlib import Path
import tempfile
import threading

from synthesize import add_engine_arguments, create_engine


class LocalServer(ThreadingHTTPServer):
    def __init__(self, engine, port=0):
        self.engine = engine
        self.generation = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, format, *args):
        # Request paths and client details are private.
        pass

    def reply(self, status, body, content_type="text/plain; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                         "connect-src 'self'; media-src blob:; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in hosts and (origin is None or origin == f"http://{host}")

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, "Use the local server address.")
        if self.path == "/":
            return self.reply(200, Path(__file__).with_name("index.html").read_bytes(),
                              "text/html; charset=utf-8")
        if self.path == "/app.js":
            return self.reply(200, Path(__file__).with_name("app.js").read_bytes(),
                              "text/javascript; charset=utf-8")
        if self.path == "/api/status":
            return self.reply(200, json.dumps({"state": self.server.engine.state}), "application/json")
        self.reply(404, "Unknown endpoint.")

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, "Use the local server address.")
        if self.path != "/api/synthesize":
            return self.reply(404, "Unknown endpoint.")
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, "Use a JSON request.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8000:
                raise ValueError()
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError()
        except (ValueError, RecursionError):
            return self.reply(400, "Send a JSON object up to 8000 bytes.")
        text, language, seed = data.get("text"), data.get("language", "Auto"), data.get("seed", 42)
        engine = self.server.engine
        try:
            engine.validate(text, language, seed)
        except ValueError as exc:
            return self.reply(400, str(exc))
        if not self.server.generation.acquire(blocking=False):
            return self.reply(409, "Retry after the current generation finishes.")
        try:
            with tempfile.TemporaryDirectory(prefix="tts-") as directory:
                target = Path(directory) / "speech.wav"
                engine.synthesize(text, language, target, seed=seed)
                audio = target.read_bytes()
        except Exception:
            return self.reply(500, "Check model installation, reference audio and device support.")
        finally:
            self.server.generation.release()
        self.reply(200, audio, "audio/wav")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_arguments(parser)
    parser.add_argument("--port", type=int, default=0, help="Local port, defaults to an available port")
    args = parser.parse_args()
    engine = create_engine(args)
    with LocalServer(engine, args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
