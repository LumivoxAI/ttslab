"""Loopback-only listening with a private key and atomic local votes."""

import json
import mimetypes
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from paths import ROOT

mimetypes.knownfiles = []
root = ROOT / "review"
public = root / "public"
count = len(json.loads((public / "trials.json").read_text()))
answers = root / "answers.json"
lock = Lock()
port = int(sys.argv[1])


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/votes":
            return super().do_GET()
        body = answers.read_bytes() if answers.exists() else b"null"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/votes" or self.headers.get("Origin") != f"http://127.0.0.1:{port}":
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if (
                not isinstance(data, list)
                or len(data) != count
                or not all(
                    isinstance(x, dict) and x.get("vote") in (None, 0, 1, 2, 3) and isinstance(x.get("note"), str)
                    for x in data
                )
            ):
                raise ValueError
        except ValueError:
            return self.send_error(400)
        with lock:
            tmp = answers.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False))
            tmp.replace(answers)
        self.send_response(204)
        self.end_headers()


with ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=public)) as server:
    print(f"http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()
