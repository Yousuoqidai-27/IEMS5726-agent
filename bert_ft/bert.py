import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# ---------- 路径：无论从哪启动都指向仓库根目录 ----------
_REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = os.environ.get(
    "BERT_MODEL_DIR",
    str(_REPO_ROOT / "model/saved/bert-base-chinese"),
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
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