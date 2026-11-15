"""Экспорт дообученного классификатора для бэкенда: LoRA вливается в энкодер, без peft и кода ml/.

uv run python src/export.py --model-dir artifacts/ft-tiny2-lora16 --out artifacts/export/tiny2-lora16
Результат: encoder/ (HF-модель + токенизатор), head.pt (Linear 2d→5), config.json (препроцессинг и порог).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from data import TARGET_IDS, load
from finetune import CHUNK, DocClassifier, predict
from models import ENCODERS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    src, out = Path(args.model_dir), Path(args.out)
    cfg = json.loads((src / "config.json").read_text())
    # в старых config.json в encoder лежит ключ ENCODERS, в новых — имя модели HF
    name = ENCODERS[cfg["encoder"]][0] if cfg["encoder"] in ENCODERS else cfg["encoder"]
    prefix, max_len, chunk_chars = cfg.get("prefix", ""), cfg["max_len"], cfg.get("chunk_chars", 1000)
    CHUNK["chars"] = chunk_chars

    model = DocClassifier(name, cfg["lora"])
    model.load_state_dict(torch.load(src / "model.pt", map_location="cpu"))
    model.eval()
    tok = AutoTokenizer.from_pretrained(name)

    test = load("test")
    before = predict(model, test, tok, prefix, max_len, "cpu")

    encoder = model.encoder.merge_and_unload() if cfg["lora"] else model.encoder
    out.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(out / "encoder")
    tok.save_pretrained(out / "encoder")
    torch.save(model.head.state_dict(), out / "head.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "base_model": name,
                "source": str(src),
                "labels": TARGET_IDS,
                "prefix": prefix,
                "max_len": max_len,
                "chunk_chars": chunk_chars,
                "threshold": args.threshold,
                # обучена на нормализованном тексте (finetune.py --data без --raw): бэкенд нормализует вход так же
                "normalize": bool(cfg.get("data")) and not cfg.get("raw"),
            },
            ensure_ascii=False,
            indent=1,
        )
    )

    # проверка: перезагруженный экспорт даёт те же вероятности, что исходная модель
    reloaded = DocClassifier.__new__(DocClassifier)
    torch.nn.Module.__init__(reloaded)
    reloaded.encoder = AutoModel.from_pretrained(out / "encoder")
    reloaded.dropout = torch.nn.Dropout(0.1)
    reloaded.head = torch.nn.Linear(2 * reloaded.encoder.config.hidden_size, len(TARGET_IDS))
    reloaded.head.load_state_dict(torch.load(out / "head.pt"))
    after = predict(reloaded.eval(), test, AutoTokenizer.from_pretrained(out / "encoder"), prefix, max_len, "cpu")
    diff = float(np.abs(before - after).max())
    np.save(out / "proba_test.npy", after)
    print(f"экспорт → {out}; макс. расхождение вероятностей на тесте: {diff:.2e}")
    assert diff < 1e-4, "экспорт расходится с исходной моделью"


if __name__ == "__main__":
    main()
