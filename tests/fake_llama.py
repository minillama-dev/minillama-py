"""Tiny stand-in for llama-server used by the tests (no GPU, no model)."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
ctx = int(args[args.index("-c") + 1])
fail_above = int(os.environ.get("FAKE_FAIL_ABOVE", "0") or 0)
if fail_above and ctx > fail_above:
    print("ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory", flush=True)
    sys.exit(1)
prompt_tokens = int(os.environ.get("FAKE_PROMPT_TOKENS", "10"))


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": 2, "total_tokens": prompt_tokens + 2}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, (t, fin) in enumerate((("he", None), ("llo", "stop"))):
                ch = {"choices": [{"index": 0, "delta": {"content": t}, "finish_reason": fin}]}
                if fin:
                    ch["usage"] = usage
                self.wfile.write(b"data: " + json.dumps(ch).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            return
        out = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                                       "finish_reason": "stop"}], "usage": usage,
                          "ctx_seen": ctx}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()