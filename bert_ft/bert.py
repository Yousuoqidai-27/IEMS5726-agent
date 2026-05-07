import os

# 必须在 import torch / numpy 之前设置：空串或非整数会导致 libgomp 报错
_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
if not _omp or not _omp.isdigit() or int(_omp) < 1:
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 4) // 2))

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, BertForSequenceClassification

# ---------- 路径：无论从哪启动都指向仓库根目录 ----------
_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_DEFAULT = _REPO_ROOT / "model/saved/bert-base-chinese"
MODEL_PATH = os.environ.get("BERT_MODEL_DIR", str(_MODEL_DEFAULT)).strip() or str(_MODEL_DEFAULT)
if not Path(MODEL_PATH).is_dir():
    raise FileNotFoundError(
        f"BERT 模型目录不存在: {MODEL_PATH} ，请设置环境变量 BERT_MODEL_DIR 指向含 "
        "config.json、tokenizer.json、model.safetensors / pytorch_model.bin 的目录。"
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 微调导出常为 tokenizer.json（Fast）；BertTokenizer 只认 vocab.txt，会报 vocab_file None
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()

# 标签映射（与微调时一致）
id2label = {
    0: "ASR_NOISY_OR_AMBIGUOUS",
    1: "MULTI_HOP",
    2: "SIMPLE_QA",
    3: "TOOL_CANDIDATE",
    4: "UNSAFE_OR_REJECT"
}

# ---------- FastAPI ----------
app = FastAPI()

class TextIn(BaseModel):
    text: str

@app.post("/predict")
def predict(item: TextIn):
    # 编码
    inputs = tokenizer(item.text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
    pred_id = int(torch.argmax(logits, dim=-1).item())
    out = {
        "text": item.text,
        "label": id2label[pred_id],
        "confidence": probs[pred_id],
        "probs": {id2label[i]: p for i, p in enumerate(probs)},
    }
    out["probabilities"] = out["probs"]
    return out

# ---------- 启动 ----------
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("BERT_PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)