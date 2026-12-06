#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runs test_llmserver against two fake OpenAI-compatible servers.

usage: test_llmserver.py <test_llmserver> <llmserver plugin> [reference plugin]

The fake server answers GET /v1/models and POST /v1/chat/completions (server-sent events). The reply to a prompt echoes
what the server received (model, options, key, prompt and media parts) so the C test can check the request without a real
model. It writes fixture media files into a temporary directory and passes that directory, plus a server URL ending in
/v1, to the C test. This verifies the backend against the API as documented, not against Ollama, LM Studio or SGLang
themselves.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["fake-model", "gone", "tagged:latest", "openai/gpt-4.1-mini", "auto", "models/gemini-test"]

# The directory the fake server writes the last /v1/embeddings request to, so the C test can check it.
RECORD = {"dir": None}


def record_request(name, body):
    directory = RECORD["dir"]
    if not directory:
        return
    path = os.path.join(directory, name)
    with open(path + ".tmp", "w") as f:
        json.dump(body, f)
    os.replace(path + ".tmp", path)


def describe(part):
    """Renders one content part so the C test can check what the backend sent."""
    kind = part.get("type")
    if kind == "text":
        return "text:" + part["text"]
    if kind == "image_url":
        url = part["image_url"]["url"]
        if url.startswith("http"):
            return "image:" + url
        prefix, data = url.split(",", 1)
        return "image:" + prefix + ",len=%d" % len(base64.b64decode(data, validate=True))
    if kind == "input_audio":
        audio = part["input_audio"]
        return "audio:%s,len=%d" % (audio["format"], len(base64.b64decode(audio["data"], validate=True)))
    raise ValueError("unexpected content part: %r" % (part,))


def make_handler(required_key):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            if required_key and self.headers.get("Authorization") != "Bearer " + required_key:
                self._json(401, {"error": {"message": "bad key"}})
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in MODELS]})
            elif self.path == "/v1/not-a-list":
                self._json(200, {"hello": "world"})
            else:
                self._json(404, {"error": "no such path"})

        def _event(self, payload):
            data = payload if isinstance(payload, str) else json.dumps(payload)
            self.wfile.write(b"data: " + data.encode() + b"\n\n")
            self.wfile.flush()

        def _embeddings(self, body):
            text = body["input"]
            model = body.get("model")
            if text == "bad-shape":
                self._json(200, {"object": "list", "data": [], "model": model})
                return
            if text == "big":
                vector = [1.0] * 70000
            elif text == "huge":
                vector = [1e300, 1.0]
            elif body.get("dimensions"):
                # The length follows `dimensions` so the C test can see it reached the server.
                vector = [float(i + 1) for i in range(int(body["dimensions"]))]
            elif text == "hi":
                vector = [3.0, 4.0]
            else:
                vector = [float(len(text))]
            self._json(200, {
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": vector}],
                "model": model,
                "usage": {"prompt_tokens": len(text), "total_tokens": len(text)},
            })

        def do_POST(self):
            if not self._authorized():
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/v1/embeddings":
                record_request("last_embeddings.json", body)
                self._embeddings(body)
                return
            if self.path != "/v1/chat/completions":
                self._json(404, {"error": "no such path"})
                return
            messages = body["messages"]
            content = messages[-1]["content"]
            if isinstance(content, list):
                prompt = "|".join(describe(part) for part in content)
            else:
                prompt = content
            if body["model"] == "gone":
                self._json(404, {"error": {"message": "model 'gone' not found"}})
                return
            if prompt == "__error500__":
                self._json(500, {"error": {"message": "boom"}})
                return
            if prompt == "__ratelimit__":
                self._json(429, {"error": {"message": "slow down"}})
                return
            if prompt == "__timeout408__":
                self._json(408, {"error": {"message": "request timeout"}})
                return
            if prompt == "__array_error__":
                self._json(400, [{"error": {"code": 400, "message": "array style error", "status": "INVALID_ARGUMENT"}}])
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if prompt == "__midstream__":
                self._event({"choices": [{"delta": {"content": "partial"}}]})
                self._event({"error": {"message": "out of memory"}})
                return
            if prompt == "__count__":
                text = "".join("%d " % i for i in range(50))
            else:
                system = messages[0]["content"] if messages[0]["role"] == "system" else ""
                text = "model=%s;sys=%s;max=%s;temp=%s;top_p=%s;seed=%s;key=%s;prompt=%s" % (
                    body["model"], system, body.get("max_tokens"), body.get("temperature"), body.get("top_p"),
                    body.get("seed"), (self.headers.get("Authorization") or "").replace("Bearer ", ""), prompt)
            self._event({"choices": [{"delta": {"role": "assistant"}}]})
            for i in range(0, len(text), 3):
                self._event({"choices": [{"delta": {"content": text[i:i + 3]}}]})
            self._event({"choices": [], "usage": {"total_tokens": 1}})
            self.wfile.write(b": comment\r\n\r\n")
            self._event("[DONE]")
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": "AFTER-DONE"}}]}).encode() + b"\n\n")

    return Handler


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A client that stops reading (the callback asked to stop) closes the connection mid-stream.
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


def serve(required_key):
    server = QuietServer(("127.0.0.1", 0), make_handler(required_key))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def write_fixtures(directory):
    """Writes the media files the C test sends; the bytes are known sizes the test checks."""
    with open(os.path.join(directory, "img.png"), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x00")
    with open(os.path.join(directory, "clip.wav"), "wb") as f:
        f.write(b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE")
    with open(os.path.join(directory, "notes.txt"), "wb") as f:
        f.write(b"not an image\n")


def main():
    exe, plugin = sys.argv[1], sys.argv[2]
    reference = sys.argv[3] if len(sys.argv) > 3 else ""
    plain, keyed = serve(None), serve("secret")
    plain_url = "http://127.0.0.1:%d" % plain.server_address[1]
    keyed_url = "http://127.0.0.1:%d" % keyed.server_address[1]
    with tempfile.TemporaryDirectory() as fixtures:
        write_fixtures(fixtures)
        RECORD["dir"] = fixtures
        result = subprocess.run([
            exe, plugin, reference or "-", plain_url, keyed_url, plain_url + "/v1", fixtures,
        ])
    plain.shutdown()
    keyed.shutdown()
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
