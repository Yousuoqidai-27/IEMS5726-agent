"""
Fun-CosyVoice3 本地 HTTP 服务（与 streamlit Kokoro URL 形状兼容：POST JSON -> audio bytes）。

需克隆 CosyVoice 仓库并安装依赖，例如:
  git clone --depth 1 https://github.com/FunAudioLLM/CosyVoice.git third_party/CosyVoice
  cd third_party/CosyVoice && pip install -r requirements.txt

环境变量:
  COSYVOICE_REPO   CosyVoice 仓库根路径（默认: <项目>/third_party/CosyVoice）
  COSYVOICE_MODEL_DIR  模型目录（默认: model/Fun-CosyVoice3/.../Fun-CosyVoice3-0___5B-2512）
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import Response

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = _REPO / "model/Fun-CosyVoice3/FunAudioLLM/Fun-CosyVoice3-0___5B-2512"
MODEL_DIR = Path(os.environ.get("COSYVOICE_MODEL_DIR", str(_DEFAULT_MODEL))).resolve()
COSY_REPO = Path(os.environ.get("COSYVOICE_REPO", str(_REPO / "third_party/CosyVoice"))).resolve()

app = FastAPI(title="Fun-CosyVoice3", version="1.0")
_co = None


def _ensure_path():
    if COSY_REPO.is_dir():
        sys.path.insert(0, str(COSY_REPO))


def _load():
    global _co
    if _co is not None:
        return _co
    _ensure_path()
    try:
        from cosyvoice.cli.cosyvoice import AutoModel
    except ImportError as e:
        raise ImportError(
            "无法 import cosyvoice。请克隆 CosyVoice 到 third_party/CosyVoice 并安装依赖。"
        ) from e
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"模型目录不存在: {MODEL_DIR}")
    _co = AutoModel(model_dir=str(MODEL_DIR))
    return _co


@app.get("/health")
def health():
    from fastapi.responses import JSONResponse

    try:
        _load()
        return {"ok": True, "model_dir": str(MODEL_DIR), "cosy_repo": str(COSY_REPO)}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.post("/v1/audio/speech")
def speech(body: dict):
    """
    接受 streamlit 发来的字段: input, voice(忽略), model, lang_code。
    返回 WAV 二进制。
    """
    from fastapi.responses import JSONResponse

    text = (body or {}).get("input") or ""
    if not text.strip():
        return JSONResponse({"error": "empty input"}, status_code=400)
    try:
        co = _load()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    import torch
    import torchaudio

    instruct = os.environ.get(
        "COSYVOICE_INSTRUCT",
        "You are a helpful assistant. 请用自然、清晰的中文朗读。<|endofprompt|>",
    )
    buf = io.BytesIO()
    try:
        for _, j in enumerate(co.inference_instruct2(text, instruct)):
            torchaudio.save(buf, j["tts_speech"], co.sample_rate, format="wav")
            break
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    buf.seek(0)
    return Response(content=buf.read(), media_type="audio/wav")
