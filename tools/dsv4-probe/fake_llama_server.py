#!/usr/bin/env python3
"""A fake llama-server for host-only tests of soak.py (no GPU, no model): `python -m fake_llama_server --port N -c CTX` answers /health and /completion.
Environment: FAKE_DIE_AFTER=N exits the process after N completions (a dead server); FAKE_WRONG=1 answers without the code; FAKE_DELAY=S sleeps S seconds per completion."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

N = {"done": 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
        n = int(body.get("n_predict", 8))
        content = "unknown" if os.environ.get("FAKE_WRONG") else ("7391-QX" if n <= 16 else "word " * n)
        N["done"] += 1
        sys.stderr.write("lm-prefill: pass %d\n" % N["done"])      # a pass line per request, like the real server with LLAMA_LM_LOG=1
        sys.stderr.flush()
        self._send({"content": content, "timings": {"prompt_n": 1500, "prompt_ms": 100.0, "predicted_n": n, "predicted_per_second": 10.0}})
        die = int(os.environ.get("FAKE_DIE_AFTER", "0"))
        if die and N["done"] >= die:
            os._exit(3)


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1])
    HTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
