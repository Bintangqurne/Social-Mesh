#!/usr/bin/env python3
"""Fine-tune a transformer for judol detection on the local GPU, evaluated exactly like judol_experiments.py.

  python judol_transformer.py --name t-indobertweet [--model indolem/indobertweet-base-uncased] [--level basic|deobf]
                              [--silver] [--synthetic 2] [--loss bce|focal] [--epochs 3] [--batch 16] [--accum 1] [--max-len 128] [--lr 2e-5]
                              [--save]   also write a deployable model folder (same layout judol_server.py reads)

Batches are built from length buckets (texts of similar length together: far less padding on short comments), mixed precision
on CUDA. The epoch with the best val macro AP is kept. Scores go to scores/<name>.npz, the result to results-transformer.jsonl,
and with --save the model to data/export/results/judol-v2/models/<name>/.
"""

import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import judol_eval as ev

RESULTS_FILE = "results-transformer.jsonl"


class Classifier(torch.nn.Module):
    def __init__(self, name, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, **batch):
        return self.head(self.dropout(self.encoder(**batch).last_hidden_state[:, 0]))


def focal_loss(logits, targets, pos_weight, gamma=2.0):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1 - targets) * (1 - p)
    return ((1 - pt) ** gamma * bce).mean()


def bucket_batches(lengths, batch, rng):
    order = rng.permutation(len(lengths))
    chunk = batch * 50
    batches = []
    for start in range(0, len(order), chunk):
        part = order[start:start + chunk]
        part = part[np.argsort(lengths[part])]
        batches += [part[i:i + batch] for i in range(0, len(part), batch)]
    rng.shuffle(batches)
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default="indolem/indobertweet-base-uncased")
    parser.add_argument("--level", default="basic", choices=["basic", "deobf"])
    parser.add_argument("--silver", action="store_true")
    parser.add_argument("--synthetic", type=int, default=0, help="add judol_synthetic.py train sentences, this many copies")
    parser.add_argument("--loss", default="bce", choices=["bce", "focal"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--smoke", type=int, default=0, help="> 0: only this many train rows (speed test)")
    parser.add_argument("--checkpoint-every", type=int, default=600, help="batches between resume checkpoints")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    parts = ev.load(silver_rows=args.silver, synthetic_copies=args.synthetic)
    if args.smoke:
        parts["train"] = random.sample(parts["train"], args.smoke)
    texts = {s: ev.texts(parts[s], args.level) for s in ("train", "val", "test", "contrast")}
    y_train = ev.labels(parts["train"]).astype(np.float32)
    print(f"device {device} | model {args.model} | level {args.level} | silver {args.silver} | loss {args.loss} | "
          f"train {len(y_train):,} | positives {y_train.sum(axis=0).astype(int).tolist()}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded = {s: tokenizer(texts[s], truncation=True, max_length=args.max_len)["input_ids"] for s in texts}
    model = Classifier(args.model, 3).to(device)

    def collate(ids_list):
        width = max(len(x) for x in ids_list)
        pad = tokenizer.pad_token_id
        input_ids = torch.full((len(ids_list), width), pad, dtype=torch.long)
        mask = torch.zeros((len(ids_list), width), dtype=torch.long)
        for n, ids in enumerate(ids_list):
            input_ids[n, :len(ids)] = torch.tensor(ids)
            mask[n, :len(ids)] = 1
        batch = {"input_ids": input_ids.to(device), "attention_mask": mask.to(device)}
        return batch

    def predict(split):
        model.eval()
        ids = encoded[split]
        order = np.argsort([len(x) for x in ids])
        out = np.zeros((len(ids), 3), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(ids), 128):
                index = order[start:start + 128]
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(**collate([ids[i] for i in index]))
                out[index] = torch.sigmoid(logits.float()).cpu().numpy()
        return out

    positives = y_train.sum(axis=0)
    pos_weight = torch.tensor([math.sqrt((len(y_train) - p) / p) if p else 1.0 for p in positives], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": args.lr * 1.5}], weight_decay=0.01)
    lengths = np.array([len(x) for x in encoded["train"]])
    steps_per_epoch = math.ceil(len(lengths) / args.batch / args.accum)
    total = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * 0.06), total)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    y_val = ev.labels(parts["val"])

    # Resumable: the GPU is shared with the desktop, so another program can take its memory and crash a run. A checkpoint is
    # written every --checkpoint-every batches (at an optimizer step) and at each epoch end; a rerun with the same --name
    # continues from it. Batches of an epoch come from a generator seeded by (seed, epoch), so a resumed epoch sees the same order.
    ckpt_dir = ev.RESULTS / "checkpoints" / args.name
    ckpt_file, best_file = ckpt_dir / "resume.pt", ckpt_dir / "best-weights.pt"
    best, history, start_epoch, start_step, running_saved, elapsed_before = -1.0, [], 1, 0, 0.0, 0.0
    if ckpt_file.exists() and not args.smoke:
        state = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best, history = state["best"], state["history"]
        start_epoch, start_step, running_saved, elapsed_before = state["epoch"], state["step"], state["running"], state["elapsed"]
        print(f"lanjut dari checkpoint: epoch {start_epoch}, langkah {start_step:,}", flush=True)
    started = time.time() - elapsed_before

    def save_checkpoint(epoch, step, running):
        if args.smoke:
            return
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        temporary = ckpt_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "history": history, "epoch": epoch, "step": step,
                    "running": running, "elapsed": time.time() - started}, temporary)
        os.replace(temporary, ckpt_file)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        batches = bucket_batches(lengths, args.batch, np.random.default_rng([args.seed, epoch]))
        first = start_step + 1 if epoch == start_epoch else 1
        running = running_saved if epoch == start_epoch else 0.0
        epoch_start, done_before = time.time(), first - 1
        optimizer.zero_grad(set_to_none=True)
        for step in range(first, len(batches) + 1):
            index = batches[step - 1]
            targets = torch.tensor(y_train[index], device=device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**collate([encoded["train"][i] for i in index]))
            logits = logits.float()
            if args.loss == "focal":
                loss = focal_loss(logits, targets, pos_weight)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
            scaler.scale(loss / args.accum).backward()
            if step % args.accum == 0 or step == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if step % args.checkpoint_every == 0:
                    save_checkpoint(epoch, step, running + float(loss))
            running += float(loss)
            if step % 300 == 0:
                rate = (step - done_before) / (time.time() - epoch_start)
                print(f"  epoch {epoch} {step:,}/{len(batches):,} loss {running / step:.4f} | {rate:.1f} batch/s | "
                      f"sisa epoch ~{(len(batches) - step) / rate / 60:.0f} menit", flush=True)
        scores_val = predict("val")
        aps = [ev.safe_ap(y_val[:, i], scores_val[:, i]) for i in range(3)]
        mean_ap = float(np.nanmean(aps))
        history.append({"epoch": epoch, "loss": round(running / len(batches), 4), "val_macro_ap": round(mean_ap, 4),
                        "val_ap": [round(a, 3) for a in aps], "minutes": round((time.time() - epoch_start) / 60, 1)})
        print(f"epoch {epoch}: loss {running / len(batches):.4f} | val macro AP {mean_ap:.3f} {[round(a, 3) for a in aps]} | "
              f"{(time.time() - epoch_start) / 60:.1f} menit", flush=True)
        if mean_ap > best:
            best = mean_ap
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_file)
        save_checkpoint(epoch + 1, 0, 0.0)

    best_state = torch.load(best_file, map_location="cpu")
    model.load_state_dict(best_state)
    scores = {s: predict(s) for s in ("val", "test", "contrast")}
    extra = {"stage": "transformer", "model": args.model, "level": args.level, "silver": args.silver, "synthetic": args.synthetic, "loss": args.loss,
             "epochs": args.epochs, "lr": args.lr, "batch": args.batch * args.accum, "max_len": args.max_len, "history": history,
             "minutes": round((time.time() - started) / 60, 1), "smoke": args.smoke}
    result = ev.evaluate(args.name, scores, parts, extra)
    if not args.smoke:
        ev.save_scores(args.name, scores)
        ev.append_result(result, RESULTS_FILE)

    if args.save:
        out = ev.RESULTS / "models" / args.name
        out.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out / "weights.pt")
        tokenizer.save_pretrained(out)
        model.encoder.config.save_pretrained(out / "base")
        labels = result["labels"]
        config = {"model": args.model, "targets": ev.TARGETS, "max_len": args.max_len, "normalise": args.level,
                  "transformer": {t: {"ambang": v["threshold"], "memenuhi_presisi": v["meets_precision"], "precision": v["p"],
                                      "recall": v["r"], "f1": v["f1"], "sebenarnya": v["n_true"]} for t, v in labels.items()},
                  "result": result}
        (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        print("tersimpan:", out)
    if not args.smoke:
        shutil.rmtree(ckpt_dir, ignore_errors=True)  # finished: the 1.5 GB resume state is no longer needed


if __name__ == "__main__":
    main()
