"""Lectura de evidencias, códigos separados y resultados reales del proyecto."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT: Path | None = None
CLASSES = ["negative", "neutral", "positive"]
MAPA_ETIQUETAS = {"negative": 0, "neutral": 1, "positive": 2}
IDS_CLASES = [0, 1, 2]


def configure(root: Path):
    global ROOT
    ROOT = root
    bundle.cache_clear()
    frame.cache_clear()
    baseline.cache_clear()


def clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def bundle():
    return joblib.load(ROOT / "Codigos/edurabsa_modelos_dashboard.joblib")


@lru_cache(maxsize=4)
def frame(split="train", prepared=False):
    data = pd.read_csv(ROOT / f"Dataset/csv/edurabsa_sa_{split}.csv")
    if prepared:
        data = data[["text", "output"]].copy()
        data["output"] = data.output.astype(str).str.strip().str.lower()
        data = data[data.output.isin(MAPA_ETIQUETAS)].copy()
        data["text_clean"] = data.text.fillna("").apply(clean)
        data = data[data.text_clean.str.len() > 0].reset_index(drop=True)
        data["output_id"] = data["output"].map(MAPA_ETIQUETAS).astype(int)
    return data


def serializable_rows(df):
    return json.loads(df.to_json(orient="records", double_precision=8))


def source_files():
    return {
        "rl": {
            "name": "local_01_regresion_logistica.py (ML)",
            "lines": (ROOT / "Codigos/local_01_regresion_logistica.py").read_text(encoding="utf-8").splitlines(),
        },
        "mlp": {
            "name": "local_02_mlp_deep_learning.py (DL)",
            "lines": (ROOT / "Codigos/local_02_mlp_deep_learning.py").read_text(encoding="utf-8").splitlines(),
        },
        "dashboard": {
            "name": "Dashboard/app.py",
            "lines": (ROOT / "Dashboard/app.py").read_text(encoding="utf-8").splitlines(),
        },
    }


def overview():
    result = {
        "classes": CLASSES,
        "label_to_id": MAPA_ETIQUETAS,
        "dataset": "EduRABSA_SA",
        "language": "inglés",
        "splits": {},
    }
    for split in ["train", "test"]:
        raw, prepared = frame(split), frame(split, True)
        valid = raw.output.astype(str).str.strip().str.lower().isin(CLASSES)
        empty = raw.text.fillna("").apply(clean).str.len().eq(0)
        result["splits"][split] = {
            "raw_rows": len(raw),
            "rows": len(prepared),
            "columns": list(prepared.columns),
            "counts": {c: int((prepared.output == c).sum()) for c in CLASSES},
            "invalid_label": int((~valid).sum()),
            "empty_text_with_valid_label": int((valid & empty).sum()),
            "removed": serializable_rows(raw.loc[(~valid) | empty]),
        }
    result["features"] = len(bundle()["vectorizer"].vocabulary_)
    terms = bundle()["vectorizer"].get_feature_names_out()
    result["unigrams"] = int(sum(" " not in t for t in terms))
    result["bigrams"] = int(sum(" " in t for t in terms))
    result["saved_metrics"] = bundle()["model_metrics"]
    result["saved_version"] = bundle().get("sklearn_version")
    result["default_model"] = bundle().get("default_model_name")
    return result


@lru_cache(maxsize=1)
def baseline():
    # Probabilidades reales de los estimadores guardados (codificados 0, 1, 2 sin -1).
    from lab import evaluate
    b = bundle()
    result = {"classes": CLASSES, "models": {}, "source": "Paquete oficial guardado (codificación 0, 1, 2); sin reentrenamiento."}
    datasets = {}
    for split in ["train", "test"]:
        df = frame(split, True)
        datasets[split] = (b["vectorizer"].transform(df.text_clean), df.output_id.to_numpy(dtype=int))
    with threadpool_limits(limits=2):
        for name, estimator in b["models"].items():
            result["models"][name] = {split: evaluate(estimator, *datasets[split]) for split in datasets}
    return result


def inspect_text(text):
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError("Introduce un texto de hasta 20 000 caracteres.")
    lower = text.lower()
    urls = re.sub(r"http\S+|www\.\S+", " ", lower)
    alphabet = re.sub(r"[^a-z\s']", " ", urls)
    cleaned = re.sub(r"\s+", " ", alphabet).strip()
    vectorizer = bundle()["vectorizer"]
    vocab = vectorizer.vocabulary_
    tokens = vectorizer.build_tokenizer()(cleaned)
    grams = vectorizer.build_analyzer()(cleaned)
    neg_prefixes = {"not", "no", "never", "don", "doesn", "didn", "wasn", "weren", "isn", "aren", "can", "couldn", "won", "hardly"}
    unigrams = [{"term": t, "in_vocab": t in vocab, "is_negation": t in neg_prefixes} for t in tokens]
    bigrams = [
        {
            "term": f"{tokens[i]} {tokens[i + 1]}",
            "left": tokens[i],
            "right": tokens[i + 1],
            "in_vocab": f"{tokens[i]} {tokens[i + 1]}" in vocab,
            "is_negation": tokens[i] in neg_prefixes or tokens[i + 1] in neg_prefixes,
        }
        for i in range(len(tokens) - 1)
    ]
    features = vectorizer.transform([cleaned]).tocoo()
    names = vectorizer.get_feature_names_out()
    top = sorted(zip(features.col, features.data), key=lambda pair: -pair[1])[:25]
    n_train = len(frame("train", True))
    counts = {t: grams.count(t) for t in set(grams)}
    total_uni = int(sum(" " not in t for t in names))
    total_bi = int(sum(" " in t for t in names))
    return {
        "steps": [
            {"title": "Texto original", "text": text},
            {"title": "Minúsculas", "text": lower},
            {"title": "Sin URL", "text": urls},
            {"title": "Letras inglesas y apóstrofes", "text": alphabet},
            {"title": "Espacios reducidos", "text": cleaned},
        ],
        "tokens": tokens,
        "ngrams": grams,
        "unigrams": unigrams,
        "bigrams": bigrams,
        "vocab_stats": {"total": len(names), "unigrams": total_uni, "bigrams": total_bi},
        "nonzero": int(features.nnz),
        "features": [
            {
                "term": str(names[i]),
                "kind": "Bigrama" if " " in str(names[i]) else "Unigrama",
                "weight": float(w),
                "idf": float(vectorizer.idf_[i]),
                "tf": counts.get(str(names[i]), 0),
                "df": int(round((1 + n_train) / np.exp(vectorizer.idf_[i] - 1) - 1)),
                "sublinear_tf": float(1 + np.log(counts.get(str(names[i]), 1))),
            }
            for i, w in top
        ],
    }
