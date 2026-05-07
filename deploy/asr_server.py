"""
Fun-ASR-Nano 本地 HTTP 服务（与 streamlit 里 ASR URL 形状兼容）。

依赖: pip install funasr torchaudio soundfile
模型目录需含 Fun-ASR 官方 model.py（见 deploy/fetch_fun_asr_model_py.sh）。

说明：FunASR 默认的 remote_code 动态导入易触发「FunASRNano is not registered」
（import model 命中了错误的同名模块）。本服务在加载 AutoModel 前会修正 sys.path
并显式加载权重目录下的 model.py；ctc/tools 从 funasr 内置 fun_asr_nano 包解析。

显存：与 vLLM 同卡时易 CUDA OOM。默认**不会**自动改为 CPU（避免违背「全程 GPU」预期）。
若你接受 OOM 时改用 CPU，可显式设置 FUNASR_OOM_FALLBACK_CPU=1。
主动只用 CPU 跑 ASR：FUNASR_DEVICE=cpu。
"""
from __future__ import annotations

import importlib
import logging
import os
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = _REPO / "model/Fun-ASR-Nano/FunAudioLLM/Fun-ASR-Nano-2512"
MODEL_DIR = Path(os.environ.get("FUNASR_MODEL_DIR", str(_DEFAULT_MODEL))).resolve()
REMOTE_CODE = MODEL_DIR / "model.py"

app = FastAPI(title="Fun-ASR-Nano", version="1.0")
_model = None
# 最近一次成功加载所用的 device（cuda:0 / cpu 等），供 /health 展示
_load_device_used: str | None = None


def _ensure_funasr_nano_registered() -> None:
    """
    FunASR 在 trust_remote_code 时会 importlib.import_module('model')，且把模型目录 append 到
    sys.path 末尾，容易先命中其它路径上同名的 `model` 包，导致权重目录里的 model.py 从未执行，
    进而报错 FunASRNano is not registered。

    做法：把【权重目录】放在 sys.path 最前，并紧邻附上 funasr 自带的 fun_asr_nano（含 ctc、tools），
    再显式 import model，最后 AutoModel(..., trust_remote_code=False) 避免重复走有问题的动态导入。
    """
    if not REMOTE_CODE.is_file():
        raise FileNotFoundError(
            f"缺少 {REMOTE_CODE} ，请运行: bash deploy/fetch_fun_asr_model_py.sh"
        )
    from funasr import __file__ as _funasr_init

    md = str(MODEL_DIR)
    bundled = str(Path(_funasr_init).resolve().parent / "models" / "fun_asr_nano")
    for p in (md, bundled):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, md)
    sys.path.insert(1, bundled)
    # 清掉可能被错误加载过的顶层 `model`
    if "model" in sys.modules:
        del sys.modules["model"]
    importlib.import_module("model")


def _is_cuda_oom(exc: BaseException) -> bool:
    s = str(exc).lower()
    return "out of memory" in s or "cuda error: out of memory" in s


def _empty_cuda_cache() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _oom_fallback_to_cpu_enabled() -> bool:
    v = os.environ.get("FUNASR_OOM_FALLBACK_CPU", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _oom_gpu_hints() -> str:
    return (
        "CUDA 显存不足（OOM），且未启用 CPU 回退。"
        " 可行方案：① 调低 vLLM 的 --gpu-memory-utilization 或 --max-model-len；"
        "② 多 GPU 时用 CUDA_VISIBLE_DEVICES 让 ASR 与 vLLM 各占不同卡；"
        "③ 先起 ASR 再起 vLLM，或推理时暂时降低并发；"
        "④ 若接受 CPU 跑 ASR：export FUNASR_DEVICE=cpu；"
        "⑤ 仍要 GPU 但允许 OOM 时降级：export FUNASR_OOM_FALLBACK_CPU=1"
    )


def _load_impl(device: str) -> None:
    global _model, _load_device_used
    from funasr import AutoModel

    _model = AutoModel(
        model=str(MODEL_DIR),
        trust_remote_code=False,
        device=device,
        disable_update=True,
    )
    _load_device_used = device
    logger.info("Fun-ASR-Nano loaded on device=%s", device)


def _load():
    """
    加载模型。设备由 FUNASR_DEVICE 指定（未设则 cuda:0）。
    GPU OOM 时：默认同设备重试一次（empty_cache）；仍失败则抛出带说明的异常；
    仅当 FUNASR_OOM_FALLBACK_CPU=1 时才会改在 CPU 上加载。
    """
    global _model
    if _model is not None:
        return _model
    _ensure_funasr_nano_registered()
    preferred = os.environ.get("FUNASR_DEVICE", "").strip() or "cuda:0"
    try:
        _load_impl(preferred)
    except Exception as e:
        if _is_cuda_oom(e) and preferred.startswith("cuda"):
            _empty_cuda_cache()
            if _oom_fallback_to_cpu_enabled():
                logger.warning("Fun-ASR: GPU OOM，按 FUNASR_OOM_FALLBACK_CPU 在 CPU 上加载")
                _model = None
                try:
                    _load_impl("cpu")
                except Exception as e2:
                    raise RuntimeError(f"{e2}\n{_oom_gpu_hints()}") from e2
            else:
                try:
                    _load_impl(preferred)
                except Exception as e2:
                    if _is_cuda_oom(e2):
                        raise RuntimeError(f"{e2}\n{_oom_gpu_hints()}") from e2
                    raise
        else:
            raise
    return _model


def _reload_on_cpu_after_oom() -> None:
    """仅当 FUNASR_OOM_FALLBACK_CPU=1：推理 OOM 后卸掉模型并在 CPU 上重建。"""
    global _model, _load_device_used
    logger.warning("Fun-ASR: 推理 OOM，按 FUNASR_OOM_FALLBACK_CPU 迁移到 CPU…")
    _model = None
    _load_device_used = None
    _empty_cuda_cache()
    _ensure_funasr_nano_registered()
    _load_impl("cpu")


@app.get("/health")
def health():
    try:
        _load()
        return {
            "ok": True,
            "model_dir": str(MODEL_DIR),
            "device": _load_device_used,
            "oom_fallback_to_cpu": _oom_fallback_to_cpu_enabled(),
        }
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...)):
    """
    兼容 streamlit: files={"file": (...)}，返回 {"text": "..."}。
    """
    try:
        m = _load()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    if suffix.lower() not in (".wav", ".webm", ".mp3", ".flac", ".ogg"):
        suffix = ".wav"

    data = await file.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.close()
    wav_path = tmp.name
    try:
        lang = os.environ.get("FUNASR_LANGUAGE", "中文")
        try:
            res = m.generate(
                input=[wav_path],
                cache={},
                batch_size=1,
                language=lang,
                itn=True,
            )
        except Exception as gen_e:
            cuda_dev = (_load_device_used or "").startswith("cuda")
            if _is_cuda_oom(gen_e) and cuda_dev and _oom_fallback_to_cpu_enabled():
                _reload_on_cpu_after_oom()
                m2 = _load()
                res = m2.generate(
                    input=[wav_path],
                    cache={},
                    batch_size=1,
                    language=lang,
                    itn=True,
                )
            elif _is_cuda_oom(gen_e) and cuda_dev:
                _empty_cuda_cache()
                try:
                    res = m.generate(
                        input=[wav_path],
                        cache={},
                        batch_size=1,
                        language=lang,
                        itn=True,
                    )
                except Exception as gen_e2:
                    if _is_cuda_oom(gen_e2):
                        return JSONResponse(
                            {"error": f"{gen_e2}\n{_oom_gpu_hints()}"},
                            status_code=503,
                        )
                    raise
            else:
                raise
        text = res[0]["text"] if res else ""
        return {"text": text}
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass
