"""
ChatTTS 本地 HTTP 服务（与 Streamlit 兼容：POST JSON -> WAV）。

安装:
  conda activate <你的环境>
  bash deploy/setup_chattts.sh

若本地已有完整 asset/（如 ModelScope 下载的 model/ChatTTS/AI-ModelScope/ChatTTS），默认会自动用该目录，推理不联网。
未设置 CHATTTS_HOME 且本地不齐时，才会从 Hugging Face 下载；国内可: export HF_ENDPOINT=https://hf-mirror.com

日志里 found invalid characters 来自 ChatTTS 自带规范化器（会再剔除/替换），
与是否联网无关。送入前会做轻量清洗，减少 Agent 里的数字、单位、Markdown 导致合成失败。

transformers>=4.48 与 ChatTTS 0.2.x 的 Cache API 不兼容，本服务启动时会为 DynamicCache 补一层兼容（见 _patch_dynamiccache_for_chattts）。

环境变量:
  CHATTTS_HOME    权重根目录（内含 asset/）。不设则优先 model/ChatTTS/AI-ModelScope/ChatTTS，否则 model/ChatTTS
  CHATTTS_DEVICE  推理设备: auto（默认）| cuda | cpu。显存被 vLLM 等占满时可设 cpu，纯本地、不增加 GPU 占用
  HF_ENDPOINT     可选，仅「首次从 HF 拉权重」时用；本地 custom 加载成功后推理不访问外网
  CHATTTS_VOICE_PRESETS_JSON  可选，指向 JSON：{"中文女":"<ChatTTS 的 spk_emb 字符串>", ...}，按标签使用固定说话人（听感最可控）
  CHATTTS_VOICE_SEEDS_JSON    可选，指向 JSON：{"中文女":123456789, ...}，按标签覆盖内置种子（仍不保证性别，仅稳定随机）

音色说明：下拉项里的「中文女」等只是标签。默认实现是「标签→固定数字种子→randn 采样 spk」，与汉字无语义关系，
不保证听感上的男/女。若要接近固定女声，请用 sample_random_speaker 试听满意后把 spk 字符串写入上述 presets JSON。
"""
from __future__ import annotations

import hashlib
import json
import io
import os
import random
import re
import unicodedata
from pathlib import Path

import ChatTTS
import numpy as np
import torch
import torchaudio
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from ChatTTS.utils import check_all_assets


def _patch_dynamiccache_for_chattts() -> None:
    """ChatTTS 0.2.x 访问 past_key_values.layers；transformers>=4.48 的 DynamicCache 无此属性，会 500。"""
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return
    if getattr(DynamicCache, "_chattts_layers_compat", False):
        return

    def _layers(self):  # type: ignore[no-untyped-def]
        if not self.key_cache:
            return []
        return [None] * len(self.key_cache)

    DynamicCache.layers = property(_layers)  # type: ignore[assignment]
    DynamicCache._chattts_layers_compat = True


_patch_dynamiccache_for_chattts()

_REPO = Path(__file__).resolve().parents[1]


def _default_chattts_dir() -> Path:
    """未设置 CHATTTS_HOME 时：优先本仓库 ModelScope 常见路径（与 download_model_new.ipynb 一致）。"""
    ms = (_REPO / "model/ChatTTS/AI-ModelScope/ChatTTS").resolve()
    if ms.is_dir() and (ms / "asset").is_dir():
        return ms
    return (_REPO / "model/ChatTTS").resolve()


def _chattts_home() -> Path:
    raw = os.environ.get("CHATTTS_HOME", "").strip()
    if raw:
        return Path(raw).resolve()
    return _default_chattts_dir()


CHATTTS_HOME = _chattts_home()


def _infer_device() -> torch.device:
    v = os.environ.get("CHATTTS_DEVICE", "auto").strip().lower()
    if v == "cpu":
        return torch.device("cpu")
    if v in ("cuda", "gpu"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ChatTTS Normalizer 仅保留汉字、英文、少量标点；阿拉伯数字与 ℃、～ 等会触发 warning 并可能被剔空导致合成失败
_ZH_DIGITS = "零一二三四五六七八九"


def _sanitize_for_chattts(text: str) -> str:
    """送入 ChatTTS 前：兼容 Agent 常见输出（数字、单位、Markdown）。"""
    t = unicodedata.normalize("NFKC", (text or "").strip())
    if not t:
        return "好的。"
    t = re.sub(r"```[\s\S]*?```", " ", t)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*?|__", "", t)
    t = re.sub(r"#{1,6}\s*", "", t)
    t = t.replace("℃", "摄氏度").replace("°C", "摄氏度").replace("℉", "华氏度")
    t = t.replace("～", "，").replace("~", "，")
    t = re.sub(r"\s*%\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # 阿拉伯数字在 reject_pattern 下非法，统一读成中文数字（中英混排也适用本服务场景）
    t = "".join(_ZH_DIGITS[int(c)] if c.isdigit() else c for c in t)
    t = re.sub(r"\s+", " ", t).strip()
    return t if t else "好的。"


app = FastAPI(title="ChatTTS", version="1.0")
_chat = None
_sample_rate = 24000
_spk_cache: dict[str, str] = {}
_last_load_mode: str = "unknown"
_emb_presets: dict[str, str] | None = None
_seed_overrides: dict[str, int] | None = None

# 内置标签的默认种子（可完全被 CHATTTS_VOICE_SEEDS_JSON 或 deploy/chattts_voice_seeds.json 覆盖）。
# 与「中文女=女声」无必然联系；仅提供彼此可区分的稳定声线，避免单靠 SHA256(标签) 时偶发听感与期望不符。
_VOICE_BUILTIN_SEEDS: dict[str, int] = {
    "中文女": 40201127,
    "中文男": 70602288,
    "温柔": 3301227,
    "活泼": 88005511,
    "旁白": 91003344,
    "default": 42424242,
}


def _load_json_voice_file(env_key: str, default_relative: str) -> dict:
    raw = os.environ.get(env_key, "").strip()
    paths: list[Path] = []
    if raw:
        paths.append(Path(raw).expanduser().resolve())
    paths.append((_REPO / default_relative).resolve())
    for p in paths:
        if not p.is_file():
            continue
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return {}


def _voice_emb_presets() -> dict[str, str]:
    global _emb_presets
    if _emb_presets is None:
        data = _load_json_voice_file(
            "CHATTTS_VOICE_PRESETS_JSON", "deploy/chattts_voice_presets.json"
        )
        _emb_presets = {
            str(k): str(v).strip()
            for k, v in data.items()
            if isinstance(v, str) and str(v).strip()
        }
    return _emb_presets


def _voice_seed_overrides() -> dict[str, int]:
    global _seed_overrides
    if _seed_overrides is None:
        data = _load_json_voice_file(
            "CHATTTS_VOICE_SEEDS_JSON", "deploy/chattts_voice_seeds.json"
        )
        out: dict[str, int] = {}
        for k, v in data.items():
            ks = str(k).strip()
            if not ks:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                continue
            if isinstance(v, str):
                v = v.strip()
                if not v or not v.lstrip("-").isdigit():
                    continue
            out[ks] = int(v)
        _seed_overrides = out
    return _seed_overrides


def _pick_spk(chat, voice: str) -> str:
    """同一 voice 字符串稳定映射到一条说话人 embedding（预设 spk > 种子覆盖 > 内置种子 > SHA256）。"""
    k = (voice or "").strip() or "default"
    if k not in _spk_cache:
        emb = _voice_emb_presets().get(k)
        if emb:
            _spk_cache[k] = emb
            return _spk_cache[k]
        ov = _voice_seed_overrides().get(k)
        if ov is not None:
            seed = ov & 0x7FFFFFFF
        elif k in _VOICE_BUILTIN_SEEDS:
            seed = _VOICE_BUILTIN_SEEDS[k] & 0x7FFFFFFF
        else:
            # 不用内置 hash()：其受 PYTHONHASHSEED 影响，进程间不稳定
            seed = int.from_bytes(hashlib.sha256(k.encode()).digest()[:4], "big") & 0x7FFFFFFF
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        _spk_cache[k] = chat.sample_random_speaker()
    return _spk_cache[k]


def _load():
    global _chat, _sample_rate, _last_load_mode
    if _chat is not None:
        return _chat

    CHATTTS_HOME.mkdir(parents=True, exist_ok=True)
    device = _infer_device()
    chat = ChatTTS.Chat()
    # 勿用 source="local" 在未齐文件时补全：ChatTTS 会经 GitHub 拉 rvcmd（易 Read timed out）。
    ok = False
    _last_load_mode = "none"
    if check_all_assets(CHATTTS_HOME, chat.sha256_map, update=False):
        ok = chat.load(
            source="custom",
            compile=False,
            custom_path=str(CHATTTS_HOME),
            device=device,
        )
        if ok:
            _last_load_mode = "custom_local"
    if not ok:
        ok = chat.load(
            source="huggingface",
            compile=False,
            custom_path=str(CHATTTS_HOME),
            device=device,
        )
        if ok:
            _last_load_mode = "huggingface"
    if not ok:
        raise RuntimeError(
            f"ChatTTS 加载失败。请检查 Hugging Face 网络或目录: {CHATTTS_HOME}。"
            " 国内可: export HF_ENDPOINT=https://hf-mirror.com 后重启 TTS。"
        )
    try:
        _sample_rate = int(chat.config.vocos.feature_extractor.init_args.sample_rate)
    except Exception:
        _sample_rate = 24000
    _chat = chat
    return _chat


@app.get("/health")
def health():
    try:
        chat = _load()
        return {
            "ok": True,
            "engine": "chattts",
            "model_dir": str(CHATTTS_HOME),
            "load_mode": _last_load_mode,
            "sample_rate": _sample_rate,
            "device": str(chat.device),
            "chattts_device_env": os.environ.get("CHATTTS_DEVICE", "auto"),
        }
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.post("/v1/audio/speech")
def speech(body: dict):
    """
    JSON: input（必填）, voice（可选，用于稳定区分音色）, model/lang_code 可忽略。
    返回 WAV。
    """
    text = (body or {}).get("input") or ""
    if not text.strip():
        return JSONResponse({"error": "empty input"}, status_code=400)
    text = _sanitize_for_chattts(text)
    try:
        chat = _load()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    voice = ((body or {}).get("voice") or os.environ.get("CHATTTS_VOICE", "")).strip()
    try:
        spk = _pick_spk(chat, voice)
        params = ChatTTS.Chat.InferCodeParams(spk_emb=spk)
        wavs = chat.infer(
            [text],
            split_text=False,
            params_infer_code=params,
        )
        if not wavs:
            return JSONResponse({"error": "infer returned empty"}, status_code=500)
        wav = np.asarray(wavs[0], dtype=np.float32)
        t = torch.from_numpy(wav).float()
        if t.dim() == 1:
            t = t.unsqueeze(0)
        buf = io.BytesIO()
        torchaudio.save(buf, t, _sample_rate, format="wav")
        buf.seek(0)
        return Response(content=buf.read(), media_type="audio/wav")
    except Exception as e:
        err = str(e)
        hint = ""
        if "CUBLAS_STATUS_ALLOC" in err or "out of memory" in err.lower() or "CUDA" in err:
            hint = (
                " 常见原因：GPU 显存已被 vLLM/训练等占满。可仅对 TTS 改用 CPU："
                " export CHATTTS_DEVICE=cpu 后重启本服务（速度较慢但不占显存）。"
            )
        return JSONResponse({"error": err + hint}, status_code=500)
