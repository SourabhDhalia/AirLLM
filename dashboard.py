"""
Minimal localhost dashboard for AirLLM.
Loads the local Llama-3.2-3B model once, then serves a tiny chat UI.

Run:  python dashboard.py
Open: http://localhost:8000

Note: AirLLM reloads weights layer-by-layer on every generation, so each
reply takes a while (often 1-3 min on a Mac). That's AirLLM, not the UI.
"""

import os
import sys
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from airllm import AutoModel

# Model path: 1st CLI arg, else $AIRLLM_MODEL, else a local ./Llama-3.2-3B-Instruct
MODEL_PATH = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get(
        "AIRLLM_MODEL",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "Llama-3.2-3B-Instruct"),
    )
)
HOST = os.environ.get("AIRLLM_HOST", "127.0.0.1")
PORT = int(os.environ.get("AIRLLM_PORT", "8000"))

# FAST mode: keep all layers resident in (unified) memory instead of reloading
# them from disk on every token. Huge speedup when the model fits in RAM, which
# is the case for small models on Apple Silicon. Set AIRLLM_FAST=0 to disable
# (needed only for models too large to fit in memory).
FAST = os.environ.get("AIRLLM_FAST", "1") != "0"

print(f"Loading model from {MODEL_PATH} (fast_mode={FAST}, please wait)...")
model = AutoModel.from_pretrained(MODEL_PATH, test_nonlayered=FAST)
_lock = threading.Lock()  # AirLLM isn't concurrency-safe: serialize requests
print(f"\n  Model ready ->  http://localhost:{PORT}\n")


def run_model(prompt, max_new_tokens):
    # Use the chat template if available (better answers): render to a string
    # first, then tokenize plainly so we always get a tensor of input_ids.
    text = prompt
    try:
        text = model.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:
        pass

    ids = model.tokenizer(
        text, return_tensors="pt", return_attention_mask=False
    )["input_ids"]

    # NOTE: AirLLM's MLX generate() returns an already-decoded string.
    return model.generate(ids, max_new_tokens=int(max_new_tokens))


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>AirLLM Dashboard</title>
<style>
  :root{color-scheme:dark}
  body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#0f1115;
       color:#e6e6e6;margin:0;display:flex;justify-content:center}
  .wrap{width:min(760px,92vw);padding:28px 0 60px}
  h1{font-size:20px;font-weight:600;margin:0 0 4px}
  .sub{color:#8a8f98;font-size:13px;margin-bottom:20px}
  textarea{width:100%;box-sizing:border-box;background:#1a1d24;color:#e6e6e6;
       border:1px solid #2a2e37;border-radius:10px;padding:12px;font-size:15px;
       resize:vertical;min-height:80px}
  .row{display:flex;gap:12px;align-items:center;margin:12px 0}
  button{background:#3b82f6;color:#fff;border:0;border-radius:9px;padding:10px 18px;
       font-size:15px;font-weight:600;cursor:pointer}
  button:disabled{opacity:.5;cursor:not-allowed}
  label{font-size:13px;color:#8a8f98}
  input[type=number]{width:70px;background:#1a1d24;color:#e6e6e6;border:1px solid #2a2e37;
       border-radius:7px;padding:6px}
  .out{white-space:pre-wrap;background:#1a1d24;border:1px solid #2a2e37;border-radius:10px;
       padding:16px;margin-top:18px;min-height:60px;font-size:15px;line-height:1.5}
  .hint{color:#b58900;font-size:12px;margin-top:8px}
</style></head>
<body><div class="wrap">
  <h1>AirLLM · Llama-3.2-3B</h1>
  <div class="sub">Running locally via layer-by-layer inference on Apple Silicon.</div>
  <textarea id="prompt" placeholder="Ask something...">What is the capital of France?</textarea>
  <div class="row">
    <button id="go" onclick="send()">Generate</button>
    <label>max new tokens</label>
    <input id="tok" type="number" value="40" min="1" max="512">
    <span id="status" style="color:#8a8f98;font-size:13px"></span>
  </div>
  <div class="hint">Each reply reloads all layers from disk, so expect ~1-3 min. Be patient.</div>
  <div class="out" id="out"></div>
</div>
<script>
async function send(){
  const btn=document.getElementById('go'), out=document.getElementById('out'),
        st=document.getElementById('status');
  const prompt=document.getElementById('prompt').value;
  const tok=document.getElementById('tok').value;
  btn.disabled=true; out.textContent=''; st.textContent='generating... (this is slow)';
  const t0=Date.now();
  try{
    const r=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({prompt:prompt,max_new_tokens:tok})});
    const j=await r.json();
    out.textContent = j.error ? ('ERROR: '+j.error) : j.text;
  }catch(e){ out.textContent='ERROR: '+e; }
  st.textContent='done in '+((Date.now()-t0)/1000).toFixed(1)+'s';
  btn.disabled=false;
}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE)
        else:
            self._send(404, "not found")

    def do_POST(self):
        if self.path != "/generate":
            self._send(404, '{"error":"not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            prompt = (payload.get("prompt") or "").strip()
            max_new = payload.get("max_new_tokens", 40)
            if not prompt:
                raise ValueError("empty prompt")
            with _lock:
                text = run_model(prompt, max_new)
            self._send(200, json.dumps({"text": text}), "application/json")
        except Exception as e:
            self._send(200, json.dumps({"error": str(e)}), "application/json")

    def log_message(self, *args):
        pass  # quiet


if __name__ == "__main__":
    HTTPServer((HOST, PORT), Handler).serve_forever()
