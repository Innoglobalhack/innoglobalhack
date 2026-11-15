"""Дообучение энкодера целиком (не только головы) на метках объявлений трейна.

Объявление → куски (chunk_text) → энкодер → среднее по токенам в каждом куске →
[среднее, максимум] по кускам → Linear → 5 логитов (102..106), BCE.

uv run python src/finetune.py --smoke            # проверка на 64 объявлениях
uv run python src/finetune.py --epochs 3         # LoRA r=16 (по умолчанию); --lora 0 — полный тюн
Артефакт: artifacts/ft-<encoder>/model.pt (+ config.json). Продолжение с чекпойнта — автоматически.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data import TARGET_IDS, Example, load
from metrics import format_report, report, to_matrix
from models import ARTIFACTS, ENCODERS, chunk_text, to_sets


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


AMP = {"on": False}


def autocast(dev: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP["on"] and dev == "cuda")


class DocClassifier(nn.Module):
    def __init__(self, name: str, lora_r: int = 0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        if lora_r:
            # LoRA: веса энкодера заморожены, учатся низкоранговые добавки к attention и FFN + голова
            from peft import LoraConfig, get_peft_model

            # all-linear: все линейные слои энкодера — у BERT, DeBERTa и ModernBERT они называются по-разному
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, target_modules="all-linear")
            self.encoder = get_peft_model(self.encoder, cfg)
        d = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(2 * d, len(TARGET_IDS))

    def forward(self, input_ids, attention_mask, owner, n_docs):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        chunk = (h * m).sum(1) / m.sum(1)  # [n_chunks, d]
        mean = torch.stack([chunk[owner == i].mean(0) for i in range(n_docs)])
        mx = torch.stack([chunk[owner == i].max(0).values for i in range(n_docs)])
        return self.head(self.dropout(torch.cat([mean, mx], dim=1)))


CHUNK = {"chars": 1000}  # размер куска; для длинноконтекстных моделей — весь текст одним куском


def load_prepared(data_dir: str, split: str, raw: bool = False) -> list[Example]:
    """train/test.parquet из prepare_data.py; text — нормализованные title + "\\n" + description."""
    import pandas as pd

    out = []
    for _, r in pd.read_parquet(Path(data_dir) / f"{split}.parquet").iterrows():
        title, desc = (r.title or "", r.description) if raw else (r.text.split("\n", 1) + [""])[:2]
        out.append(Example(str(r.id), title, desc, {int(x) for x in r["labels"]}, int(r.mc_id)))
    return out


def make_batch(examples: list[Example], tok, prefix: str, max_len: int, dev: str):
    chunks, owner = [], []
    for i, e in enumerate(examples):
        for c in chunk_text(f"{e.title}\n{e.description}", CHUNK["chars"]):
            chunks.append(prefix + c)
            owner.append(i)
    enc = tok(chunks, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"].to(dev), enc["attention_mask"].to(dev), torch.tensor(owner, device=dev)


@torch.no_grad()
def predict(model, examples, tok, prefix, max_len, dev, batch=16) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(examples), batch):
        part = examples[s : s + batch]
        ids, mask, owner = make_batch(part, tok, prefix, max_len, dev)
        with autocast(dev):
            logits = model(ids, mask, owner, len(part))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    model.train()
    return np.concatenate(out)


def evaluate(model, test, tok, prefix, max_len, dev) -> dict:
    t0 = time.perf_counter()
    proba = predict(model, test, tok, prefix, max_len, dev)
    r = report([e.labels for e in test], to_sets(proba, test))
    r["ms_per_doc"] = (time.perf_counter() - t0) * 1000 / len(test)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="tiny2", choices=sorted(ENCODERS))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8, help="объявлений в батче")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora", type=int, default=16, help="ранг LoRA; 0 — полный тюн энкодера")
    ap.add_argument("--chunk-chars", type=int, default=1000, help="размер куска; 20000 — весь текст целиком")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast на CUDA")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing — меньше памяти, медленнее")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dedup", action="store_true", help="трейн: одна копия на одинаковый текст")
    ap.add_argument(
        "--fix-putty", action="store_true", help="трейн: снять 102 там, где шпаклёвка без штукатурки и выравнивания"
    )
    ap.add_argument("--dev-frac", type=float, default=0.0, help="доля уникальных текстов трейна в dev; 0 — без dev")
    ap.add_argument("--eval-every", type=int, default=250, help="замер на dev каждые N шагов")
    ap.add_argument("--patience", type=int, default=3, help="замеров без улучшения dev-loss до остановки")
    ap.add_argument("--data", default=None, help="папка с train/test.parquet из prepare_data.py (ветка data-pipeline)")
    ap.add_argument("--raw", action="store_true", help="с --data: сырые title/description вместо нормализованного text")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    name, prefix = ENCODERS[args.encoder]
    train, test = (
        (load_prepared(args.data, "train", args.raw), load_prepared(args.data, "test", args.raw))
        if args.data
        else (load("train"), load("test"))
    )
    if args.dedup:
        seen, uniq = set(), []
        for e in train:
            key = f"{e.title}\n{e.description}".strip()
            if key not in seen:
                seen.add(key)
                uniq.append(e)
        print(f"дедуп трейна: {len(train)} → {len(uniq)}")
        train = uniq
    if args.fix_putty:
        # по справочнику шпаклёвка под покраску/обои — 106, а не 102
        n = 0
        for e in train:
            t = f"{e.title} {e.description}".lower()
            if 102 in e.labels and "шпакл" in t and not re.search(r"штукатур|выравнив", t):
                e.labels = e.labels - {102}
                n += 1
        print(f"шпаклёвка: снято 102 у {n} объявлений")
    dev_set: list[Example] = []
    if args.dev_frac:
        # по группам одинаковых текстов: все копии текста — либо в трейне, либо в dev
        texts = sorted({f"{e.title}\n{e.description}".strip() for e in train})
        rng = np.random.default_rng(args.seed)
        dev_texts = set(rng.choice(texts, int(len(texts) * args.dev_frac), replace=False))
        dev_set = [e for e in train if f"{e.title}\n{e.description}".strip() in dev_texts]
        train = [e for e in train if f"{e.title}\n{e.description}".strip() not in dev_texts]
        print(f"dev: {len(dev_texts)} текстов, {len(dev_set)} объявлений; трейн {len(train)}")
    CHUNK["chars"] = args.chunk_chars
    AMP["on"] = args.amp
    if args.smoke:
        # 56 случайных + 8 самых длинных объявлений — чтобы проверить и память
        longest = sorted(train, key=lambda e: -len(e.description))[:8]
        train, test, args.epochs = train[:56] + longest, test[:16], 1
        dev_set = dev_set[:16]
    tag = (f"lora{args.lora}" if args.lora else "full") + (f"-c{args.chunk_chars}" if args.chunk_chars != 1000 else "")
    tag += "-newdata" + ("-raw" if args.raw else "") if args.data else ""
    tag += ("-dedup" if args.dedup else "") + ("-putty" if args.fix_putty else "") + ("-dev" if dev_set else "")
    out_dir = ARTIFACTS / f"ft-{args.encoder}-{tag}{'-smoke' if args.smoke else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(name)
    if args.lora and args.lr == 5e-5:
        args.lr = 5e-4  # для LoRA нужен lr на порядок выше
    model = DocClassifier(name, args.lora).to(dev)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.lora:
            model.encoder.enable_input_require_grads()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"обучаемых параметров: {n_train:,} из {n_all:,} ({100 * n_train / n_all:.1f}%)")
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    steps_per_epoch = (len(train) + args.batch - 1) // args.batch
    sched = get_linear_schedule_with_warmup(
        opt, int(0.06 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs
    )
    loss_fn = nn.BCEWithLogitsLoss()
    y_all = torch.tensor(to_matrix([e.labels for e in train]), dtype=torch.float32)

    start_epoch = 0
    best_loss, bad, stop = float("inf"), 0, False
    ckpt, best_path = out_dir / "checkpoint.pt", out_dir / "best.pt"
    if ckpt.exists() and not args.smoke:
        state = torch.load(ckpt, map_location=dev)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch = state["epoch"]
        best_loss, bad, stop = state.get("best_loss", best_loss), state.get("bad", 0), state.get("stop", False)
        print(f"продолжаю с эпохи {start_epoch}")

    def dev_check(where: str) -> None:
        """Замер на dev; лучшие по dev-loss веса — в best.pt; при patience замеров без улучшения — stop."""
        nonlocal best_loss, bad, stop
        proba = predict(model, dev_set, tok, prefix, args.max_len, dev)
        p = np.clip(proba, 1e-7, 1 - 1e-7)
        y = to_matrix([e.labels for e in dev_set])
        dev_loss = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        f1 = report([e.labels for e in dev_set], to_sets(proba, dev_set))["micro_f1"]
        mark = ""
        if dev_loss < best_loss:
            best_loss, bad, mark = dev_loss, 0, " *лучший"
            torch.save(model.state_dict(), best_path.with_suffix(".tmp"))
            best_path.with_suffix(".tmp").replace(best_path)
        else:
            bad += 1
            stop = bad >= args.patience
        print(
            f"[dev] {where}: loss {dev_loss:.4f} micro-F1 {f1:.4f}{mark}{'  → ранняя остановка' if stop else ''}",
            flush=True,
        )

    print(f"device={dev} train={len(train)} test={len(test)} шагов/эпоху={steps_per_epoch} {vars(args)}", flush=True)
    model.train()  # from_pretrained оставляет энкодер в eval: без этого нет dropout и checkpointing
    for epoch in range(start_epoch, args.epochs):
        if stop:
            break
        order = np.random.default_rng(args.seed + epoch).permutation(len(train))
        t0, running = time.perf_counter(), 0.0
        for step in range(steps_per_epoch):
            idx = order[step * args.batch : (step + 1) * args.batch]
            part = [train[i] for i in idx]
            ids, mask, owner = make_batch(part, tok, prefix, args.max_len, dev)
            with autocast(dev):
                logits = model(ids, mask, owner, len(part))
            loss = loss_fn(logits.float(), y_all[idx].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if (step + 1) % 100 == 0 or step + 1 == steps_per_epoch:
                el = time.perf_counter() - t0
                eta = el / (step + 1) * (steps_per_epoch - step - 1)
                print(
                    f"эпоха {epoch + 1} шаг {step + 1}/{steps_per_epoch} loss {running / (step + 1):.4f} "
                    f"{el / 60:.1f} мин, осталось ~{eta / 60:.1f} мин",
                    flush=True,
                )
            if dev_set and ((step + 1) % args.eval_every == 0 or step + 1 == steps_per_epoch):
                dev_check(f"эпоха {epoch + 1} шаг {step + 1}")
                if stop:
                    break
        r = evaluate(model, test, tok, prefix, args.max_len, dev)
        if dev == "cuda":
            r["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            print(f"пик памяти GPU: {r['max_mem_gb']:.1f} ГБ")
        print(f"\n== эпоха {epoch + 1}: тест ({r['ms_per_doc']:.1f} мс/объявление)\n{format_report(r)}\n", flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch + 1,
                "best_loss": best_loss,
                "bad": bad,
                "stop": stop,
            },
            ckpt.with_suffix(".tmp"),
        )
        ckpt.with_suffix(".tmp").replace(ckpt)  # атомарно

    if dev_set:
        model.load_state_dict(torch.load(best_path, map_location=dev))
        r = evaluate(model, test, tok, prefix, args.max_len, dev)
        print(f"\n== лучшая по dev (loss {best_loss:.4f}): тест\n{format_report(r)}\n", flush=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "config.json").write_text(
        json.dumps({"encoder": name, "prefix": prefix, **vars(args)}, ensure_ascii=False, indent=1)
    )
    print(f"сохранено → {out_dir}")


if __name__ == "__main__":
    main()
