#!/usr/bin/env python3
"""Local judol detection service for the web app (page /judol).

  python judol_server.py [--model data/export/results/judol-model] [--port 8765]

  GET  /health    {ok, model, device, targets, thresholds, usable}
  POST /predict   {"texts": ["komentar 1", ...]}  ->  {"results": [{"scores": {...}, "flags": {...}}, ...]}

Standard library HTTP server around the model trained by kaggle/train_judol.py. It listens on 127.0.0.1 only: the web app calls it from
its own server side, so nothing is exposed to the network. One request is served at a time (the GPU is shared).
Text is normalised exactly as in training (NFKC, URL -> <url>, @mention -> @user).
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import threading
import unicodedata

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

import train_silver as silver

MAX_TEXTS, MAX_CHARS, MAX_LEN, BATCH = 500, 2_000, 128, 64
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[\w.]+")


def normalise(text):
    text = unicodedata.normalize("NFKC", MENTION.sub("@user", text or ""))
    return " ".join(URL.sub(" <url> ", text).split())


class Classifier(torch.nn.Module):
    def __init__(self, base_config, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_config(base_config)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, **batch):
        return self.head(self.dropout(self.encoder(**batch).last_hidden_state[:, 0]))


class Detector:
    def __init__(self, model_dir):
        self.dir = model_dir
        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.targets = self.config["targets"]
        self.thresholds = {t: self.config["transformer"][t]["ambang"] for t in self.targets}
        self.usable = {t: self.config["transformer"][t]["memenuhi_presisi"] for t in self.targets}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base = model_dir / "base"
        model = Classifier(AutoConfig.from_pretrained(base if base.exists() else self.config["model"]), len(self.targets))
        model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu"))
        self.model = model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.half()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.lock = threading.Lock()

    def predict(self, texts):
        if self.config.get("normalise") == "deobf":  # models from judol_transformer.py --level deobf
            import judol_text

            cleaned = [judol_text.deobfuscate(t)[:MAX_CHARS] for t in texts]
        else:
            cleaned = [normalise(t)[:MAX_CHARS] for t in texts]
        order = np.argsort([len(t) for t in cleaned])
        scores = np.zeros((len(cleaned), len(self.targets)), dtype=np.float32)
        with self.lock, torch.no_grad():
            for start in range(0, len(cleaned), BATCH):
                index = order[start:start + BATCH]
                batch = self.tokenizer([cleaned[i] for i in index], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
                logits = self.model(**{k: v.to(self.device) for k, v in batch.items()})
                scores[index] = torch.sigmoid(logits.float()).cpu().numpy()
        return [{"scores": {t: round(float(scores[n, i]), 4) for i, t in enumerate(self.targets)},
                 "flags": {t: bool(scores[n, i] >= self.thresholds[t]) for i, t in enumerate(self.targets)}} for n in range(len(cleaned))]

    def health(self):
        return {"ok": True, "model": str(self.dir), "device": str(self.device), "targets": self.targets, "thresholds": self.thresholds,
                "usable": self.usable, "metrics": {t: {k: self.config["transformer"][t][k] for k in ("precision", "recall", "f1", "sebenarnya")}
                                                   for t in self.targets}}


def make_handler(detector):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, detector.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                texts = body["texts"]
                if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                    raise ValueError("texts must be a list of strings")
                if not 1 <= len(texts) <= MAX_TEXTS:
                    raise ValueError(f"send 1 to {MAX_TEXTS} texts per request")
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                return self._send(400, {"error": str(error)})
            self._send(200, {"results": detector.predict(texts)})

        def log_message(self, fmt, *args):  # quiet: texts never go to the console
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(silver.PROJECT_ROOT / "data/export/results/judol-model"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    from pathlib import Path

    detector = Detector(Path(args.model))
    print(f"model: {detector.dir} | device: {detector.device} | thresholds: {detector.thresholds}", flush=True)
    server = HTTPServer(("127.0.0.1", args.port), make_handler(detector))
    print(f"judol service ready on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
