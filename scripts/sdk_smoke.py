# /// script
# requires-python = ">=3.10"
# dependencies = ["openai==3.68.0"]
# ///
"""Exercise both OpenAI SDK protocols against a local gateway and mock upstream."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

from openai import OpenAI
from pydantic import BaseModel


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(delta, reason=None):
            event = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

        if body.get("response_format"):
            send({"content": '{"value":42}'})
            send({}, "stop")
        elif body.get("tools"):
            fn = {"name": "lookup", "arguments": '{"q":"hi"}'}
            send({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": fn}]})
            send({}, "tool_calls")
        else:
            send({"content": "Hello"})
            send({"content": " world"})
            send({}, "stop")
        self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\ndata: [DONE]\n\n')


def check(client):
    model = "mock/demo"
    options = dict(model=model, input="hi", temperature=0, store=False)
    with client.responses.stream(**options) as stream:
        deltas = [event.delta for event in stream if event.type == "response.output_text.delta"]
        result = stream.get_final_response()
    assert deltas == ["Hello", " world"] and result.output_text == "Hello world"
    assert result.usage.total_tokens == 7
    hit = client.responses.with_raw_response.create(**options)
    assert hit.headers["x-modelrouter-cache"] == "HIT" and hit.parse().output_text == result.output_text
    messages = [{"role": "user", "content": "hi"}]
    chat = client.chat.completions.create(model=model, messages=messages, temperature=0)
    assert chat.choices[0].message.content == result.output_text
    class Answer(BaseModel):
        value: int

    parsed = client.responses.parse(**options, text_format=Answer)
    assert parsed.output_parsed.value == 42
    tools = [{"type": "function", "name": "lookup", "parameters": {"type": "object", "required": ["q"]}}]
    with client.responses.stream(**options, tools=tools, tool_choice="required") as stream:
        stream.until_done()
        call = stream.get_final_response().output[0]
    assert call.name == "lookup" and json.loads(call.arguments) == {"q": "hi"}
    history = [*messages, call.model_dump(exclude_none=True),
               {"type": "function_call_output", "call_id": call.call_id, "output": "ok"}]
    assert client.responses.create(model=model, input=history).output_text == "Hello world"
    print("OpenAI SDK chat, Responses, streaming, cache, usage, Pydantic and function loop passed")


def main():
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Mock) as upstream:
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            addr = f"127.0.0.1:{sock.getsockname()[1]}"
        config = Path(tmp) / "local.yaml"
        config.write_text(f"""listen: {addr}
learning: {{disabled: true}}
providers:
  extra:
    - name: mock
      base_url: http://127.0.0.1:{upstream.server_port}
models:
  - id: mock/demo
    provider: mock
    upstream_id: demo
    tier: terra
    context: 128000
    price: {{input: 1, output: 2}}
""")
        env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "TMPDIR", "XDG_CACHE_HOME", "MODELROUTER_EMBEDDER_DIR")}
        with subprocess.Popen([sys.argv[1], "serve", "-c", str(config)], env=env) as proc:
            try:
                with OpenAI(base_url=f"http://{addr}/v1", api_key="local", max_retries=0) as client:
                    for _ in range(200):
                        if proc.poll() is not None:
                            raise RuntimeError("gateway exited")
                        try:
                            client.models.list()
                            break
                        except Exception:
                            time.sleep(0.05)
                    check(client)
            finally:
                proc.terminate()
                upstream.shutdown()


if __name__ == "__main__":
    main()
