"""Классификатор на дообученном энкодере (экспорт ml/src/export.py).

Инференс повторяет обучение (ml/src/finetune.py): текст режется на куски по строкам, энкодер,
среднее по токенам в куске, [среднее, максимум] по кускам, Linear, sigmoid.
"""

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def chunk_text(text: str, size: int) -> list[str]:
    """Копия ml/src/models.py: куски ≤ size символов по строкам, длинная строка режется жёстко."""
    chunks, cur = [], ""
    for line in text.splitlines():
        line = line.strip()
        while len(line) > size:
            chunks.append(line[:size])
            line = line[size:]
        if not line:
            continue
        if cur and len(cur) + len(line) + 1 > size:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks or [text[:size]]


class EncoderClassifier:
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        cfg = json.loads((d / "config.json").read_text())
        self.labels: list[int] = cfg["labels"]
        self.prefix: str = cfg["prefix"]
        self.max_len: int = cfg["max_len"]
        self.chunk_chars: int = cfg["chunk_chars"]
        self.threshold: float = cfg["threshold"]
        # модель обучена на нормализованном тексте (normalize.py) — вход нужно нормализовать так же
        self.normalize: bool = cfg.get("normalize", False)
        self.tok = AutoTokenizer.from_pretrained(d / "encoder")
        self.encoder = AutoModel.from_pretrained(d / "encoder").eval()
        self.head = torch.nn.Linear(2 * self.encoder.config.hidden_size, len(self.labels))
        self.head.load_state_dict(torch.load(d / "head.pt", map_location="cpu"))
        self.head.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict[int, float]:
        """Вероятность каждой микрокатегории для одного объявления."""
        chunks = [self.prefix + c for c in chunk_text(text, self.chunk_chars)]
        enc = self.tok(chunks, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        h = self.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        chunk = (h * m).sum(1) / m.sum(1)
        doc = torch.cat([chunk.mean(0), chunk.max(0).values])
        proba = torch.sigmoid(self.head(doc)).tolist()
        return dict(zip(self.labels, proba, strict=True))
