#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# ----------------------------
# Helpers
# ----------------------------

def guess_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()

def iso_now() -> str:
    # close enough for client tooling
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"

async def wait_ready(url: str, timeout_s: float = 20.0) -> None:
    t0 = time.time()
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.time() - t0 < timeout_s:
            try:
                r = await client.get(url)
                if r.status_code < 500:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.15)
    raise RuntimeError(f"Backend not ready: {url}")

def strip_hop_by_hop(headers: Dict[str, str]) -> Dict[str, str]:
    hop = {
        "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
        "te", "trailers", "transfer-encoding", "upgrade"
    }
    out = {}
    for k, v in headers.items():
        lk = k.lower()
        if lk in hop or lk == "content-length" or lk == "host":
            continue
        out[k] = v
    return out


# ----------------------------
# Process management
# ----------------------------

@dataclass
class ManagedProc:
    name: str
    cmd: list[str]
    ready_url: str
    proc: Optional[subprocess.Popen] = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def ensure_started(self) -> None:
        if self.running():
            return
        # Start process
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        await wait_ready(self.ready_url)

    def stop(self) -> None:
        if not self.running():
            self.proc = None
            return
        try:
            self.proc.send_signal(signal.SIGTERM)
        except Exception:
            pass
        self.proc = None


# ----------------------------
# App
# ----------------------------

app = FastAPI()

AUDIO: ManagedProc
LLAMA: ManagedProc

AUDIO_BASE: str
LLAMA_BASE: str

# Model name that Zed will put in its settings.json as edit_predictions.ollama.model
# (We’ll accept anything, but this is what we advertise via /api/tags)
PUBLIC_EDIT_MODEL: str

# Whether to start llama-server immediately (useful for "always warm" ghosts)
EAGER_LLAMA: bool
# Whether to start mlx_audio.server immediately (usually you want on-demand)
EAGER_AUDIO: bool


@app.on_event("startup")
async def _startup():
    if EAGER_LLAMA:
        await LLAMA.ensure_started()
    if EAGER_AUDIO:
        await AUDIO.ensure_started()


@app.on_event("shutdown")
async def _shutdown():
    # best-effort cleanup
    try:
        AUDIO.stop()
    finally:
        LLAMA.stop()


@app.get("/_status")
async def status():
    return {
        "audio": {"running": AUDIO.running(), "ready_url": AUDIO.ready_url, "cmd": AUDIO.cmd},
        "llama": {"running": LLAMA.running(), "ready_url": LLAMA.ready_url, "cmd": LLAMA.cmd},
        "public_edit_model": PUBLIC_EDIT_MODEL,
    }


# ----------------------------
# Proxy: /v1/audio/* -> mlx_audio.server
# ----------------------------

@app.api_route("/v1/audio/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy_audio(rest: str, request: Request):
    await AUDIO.ensure_started()
    target = f"{AUDIO_BASE}/v1/audio/{rest}"

    body = await request.body()
    headers = strip_hop_by_hop(dict(request.headers))

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            request.method,
            target,
            params=request.query_params,
            headers=headers,
            content=body,
        ) as r:
            resp_headers = strip_hop_by_hop(dict(r.headers))
            return StreamingResponse(
                r.aiter_bytes(),
                status_code=r.status_code,
                headers=resp_headers,
                media_type=resp_headers.get("content-type"),
            )


# ----------------------------
# OpenAI passthrough (debug / optional)
# /v1/completions -> llama-server
# ----------------------------

@app.post("/v1/completions")
async def proxy_openai_completions(request: Request):
    await LLAMA.ensure_started()
    target = f"{LLAMA_BASE}/v1/completions"
    body = await request.body()
    headers = strip_hop_by_hop(dict(request.headers))

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", target, headers=headers, content=body) as r:
            resp_headers = strip_hop_by_hop(dict(r.headers))
            return StreamingResponse(
                r.aiter_bytes(),
                status_code=r.status_code,
                headers=resp_headers,
                media_type=resp_headers.get("content-type"),
            )


# ----------------------------
# Ollama compatibility layer for Zed edit prediction
# - GET /api/tags
# - POST /api/generate
#
# Zed supports configuring edit prediction via "ollama" provider, where
# edit_predictions.ollama.api_url points at an Ollama-ish server.  [oai_citation:4‡GitHub](https://raw.githubusercontent.com/zed-industries/zed/main/assets/settings/default.json)
# ----------------------------

@app.get("/api/tags")
async def ollama_tags():
    # Minimal implementation matching Ollama’s documented schema.  [oai_citation:5‡Ollama Documentation](https://docs.ollama.com/api/tags)
    return {
        "models": [
            {
                "name": PUBLIC_EDIT_MODEL,
                "model": PUBLIC_EDIT_MODEL,
                "modified_at": iso_now(),
                "size": 0,
                "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "details": {
                    "format": "gguf",
                    "family": "llama.cpp",
                    "families": ["llama.cpp"],
                    "parameter_size": "",
                    "quantization_level": "",
                },
            }
        ]
    }


@app.post("/api/generate")
async def ollama_generate(request: Request):
    # Ollama /api/generate contract.  [oai_citation:6‡Ollama Documentation](https://docs.ollama.com/api/generate)
    payload = await request.json()

    model = payload.get("model") or PUBLIC_EDIT_MODEL
    prompt = payload.get("prompt") or ""
    suffix = payload.get("suffix") or ""
    stream = payload.get("stream", True)

    options = payload.get("options") or {}
    max_tokens = int(options.get("num_predict", payload.get("max_tokens", 64)))
    temperature = float(options.get("temperature", 0.2))
    top_p = float(options.get("top_p", 0.95))
    stop = options.get("stop", None)

    # Naive suffix handling: if caller provides suffix, we concatenate it
    # so the model at least "sees" it.
    # If you later want true FIM, we can swap this to llama.cpp's infill endpoint.
    full_prompt = prompt if not suffix else (prompt + "\n" + suffix)

    await LLAMA.ensure_started()

    openai_req: Dict[str, Any] = {
        "model": model,
        "prompt": full_prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": bool(stream),
    }
    if stop is not None:
        openai_req["stop"] = stop

    async with httpx.AsyncClient(timeout=None) as client:
        if not stream:
            r = await client.post(f"{LLAMA_BASE}/v1/completions", json=openai_req)
            if r.status_code >= 400:
                return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

            data = r.json()
            text = ""
            try:
                text = data["choices"][0].get("text", "")
            except Exception:
                text = ""

            return JSONResponse(
                {
                    "model": model,
                    "created_at": iso_now(),
                    "response": text,
                    "done": True,
                    "done_reason": "stop",
                }
            )

        # Streaming: translate OpenAI SSE -> Ollama NDJSON  [oai_citation:7‡Ollama Documentation](https://docs.ollama.com/api/streaming)
        async def ndjson_stream() -> AsyncIterator[bytes]:
            async with client.stream("POST", f"{LLAMA_BASE}/v1/completions", json=openai_req) as r:
                if r.status_code >= 400:
                    # Emit one final error object
                    yield (json.dumps({"done": True, "error": (await r.aread()).decode("utf-8", "ignore")}) + "\n").encode("utf-8")
                    return

                async for line in r.aiter_lines():
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk)
                        delta = obj.get("choices", [{}])[0].get("text", "")
                    except Exception:
                        delta = ""

                    if delta:
                        yield (json.dumps({
                            "model": model,
                            "created_at": iso_now(),
                            "response": delta,
                            "done": False,
                        }) + "\n").encode("utf-8")

            yield (json.dumps({
                "model": model,
                "created_at": iso_now(),
                "response": "",
                "done": True,
                "done_reason": "stop",
            }) + "\n").encode("utf-8")

        return StreamingResponse(ndjson_stream(), media_type="application/x-ndjson")


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser(description="Sidecar gateway: MLX-Audio + llama.cpp for Zed edit prediction.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)

    ap.add_argument("--audio-port", type=int, default=18000, help="Internal mlx_audio.server port (localhost).")
    ap.add_argument("--llama-port", type=int, default=18080, help="Internal llama-server port (localhost).")

    ap.add_argument("--edit-model", default=os.getenv("SIDECAR_EDIT_MODEL", "sweep-next-edit"),
                    help="Model name to advertise via /api/tags (and default if client omits model).")

    ap.add_argument("--llama-hf", default=os.getenv("LLAMA_HF", "ggml-org/gemma-3-1b-it-GGUF"),
                    help="HuggingFace repo for llama-server -hf ... (replace with your GGUF repo or model).")

    ap.add_argument("--eager-llama", action="store_true", help="Start llama-server immediately on boot.")
    ap.add_argument("--eager-audio", action="store_true", help="Start mlx_audio.server immediately on boot.")
    args = ap.parse_args()

    global AUDIO_BASE, LLAMA_BASE, AUDIO, LLAMA, PUBLIC_EDIT_MODEL, EAGER_LLAMA, EAGER_AUDIO

    PUBLIC_EDIT_MODEL = args.edit_model
    EAGER_LLAMA = args.eager_llama
    EAGER_AUDIO = args.eager_audio

    AUDIO_BASE = f"http://127.0.0.1:{args.audio_port}"
    LLAMA_BASE = f"http://127.0.0.1:{args.llama_port}"

    # Start mlx_audio.server locally on an internal port
    audio_cmd = [
        "mlx_audio.server",
        "--host", "127.0.0.1",
        "--port", str(args.audio_port),
        "--workers", "1",
    ]

    # Start llama-server (llama.cpp). llama.cpp docs show llama-server as OpenAI-compatible.  [oai_citation:8‡GitHub](https://github.com/ggml-org/llama.cpp)
    # We give it an alias so /v1/models reports something nicer (supported by llama-server).  [oai_citation:9‡Debian Mailing Lists](https://lists.debian.org/debian-user/2024/07/msg00421.html?utm_source=chatgpt.com)
    llama_cmd = [
        "llama-server",
        "-hf", args.llama_hf,
        "--host", "127.0.0.1",
        "--port", str(args.llama_port),
        "--alias", PUBLIC_EDIT_MODEL,
        "--nobrowser",
    ]

    AUDIO = ManagedProc(name="mlx_audio", cmd=audio_cmd, ready_url=f"{AUDIO_BASE}/v1/models")
    LLAMA = ManagedProc(name="llama_server", cmd=llama_cmd, ready_url=f"{LLAMA_BASE}/v1/models")

    lan_ip = guess_lan_ip()
    print("\nSidecar gateway will be reachable (from your LAN) at:")
    print(f"  http://{lan_ip}:{args.port}")
    print("\nEndpoints:")
    print("  STT/TTS:   /v1/audio/*   (proxied to mlx_audio.server)")
    print("  Zed ghosts:/api/generate (Ollama-compatible, backed by llama-server)")
    print("  Models:    /api/tags     (Ollama-compatible)\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
