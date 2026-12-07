"""Laboratorio de entrenamiento real: mismos CSV, codificación 0, 1, 2 y reglas actuales.

Los experimentos se mantienen en memoria. Este módulo no escribe ni sustituye
el paquete .joblib del proyecto ni sus métricas de referencia.
"""
from __future__ import annotations

import copy
import logging
import math
import re
import threading
import time
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from threadpoolctl import threadpool_limits

lab_bp = Blueprint("lab", __name__)
CLASSES = ["negative", "neutral", "positive"]
MAPA_ETIQUETAS = {"negative": 0, "neutral": 1, "positive": 2}
IDS_CLASES = [0, 1, 2]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
_LOCK = threading.RLock()
_JOBS: dict[str, dict] = {}
_EVENTS: dict[str, threading.Event] = {}

DEFAULTS = {
    "model": "Regresión Logística",
    "tfidf": {
        "max_features": 5000,
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    },
    "model_params": {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "solver": "lbfgs",
    },
    "training": {
        "max_epochs": 30,
        "validation_fraction": 0.15,
        "patience": 5,
        "min_delta": 0.0001,
    },
    "seed": 42,
}
MLP_DEFAULTS = {
    "hidden_layer_sizes": [32, 16],
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.4,
    "batch_size": 64,
    "learning_rate_init": 0.0005,
    "early_stopping": False,
    "shuffle": True,
}


def configure(root: str | Path) -> None:
    """La aplicación puede indicar la carpeta real del proyecto al importar."""
    global PROJECT_ROOT
    PROJECT_ROOT = Path(root).resolve()


def default_config(model: str = "Regresión Logística") -> dict:
    config = copy.deepcopy(DEFAULTS)
    if model == "MLP":
        config["model"] = "MLP"
        config["model_params"] = copy.deepcopy(MLP_DEFAULTS)
    return config


class LabInputError(ValueError):
    pass


class Cancelled(Exception):
    pass


def limpiar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-z\s']", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preparar_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["text", "output"]].copy()
    out["output"] = out["output"].astype(str).str.strip().str.lower()
    out = out[out["output"].isin(MAPA_ETIQUETAS)].copy()
    out["text_clean"] = out["text"].fillna("").apply(limpiar_texto)
    out = out[out["text_clean"].str.len() > 0].reset_index(drop=True)
    out["output_id"] = out["output"].map(MAPA_ETIQUETAS).astype(int)
    return out


def load_data(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = (root or PROJECT_ROOT) / "Dataset" / "csv"
    train = preparar_split(pd.read_csv(data_dir / "edurabsa_sa_train.csv"))
    test = preparar_split(pd.read_csv(data_dir / "edurabsa_sa_test.csv"))
    return train, test


def evaluate(estimator, X, y) -> dict:
    """Métricas completas y ROC reducida para dibujar, usando etiquetas 0, 1, 2."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(estimator.predict(X), dtype=int)
    original_proba = estimator.predict_proba(X)
    est_classes = [int(c) for c in estimator.classes_]
    indices = [est_classes.index(c) for c in IDS_CLASES]
    proba = original_proba[:, indices]
    binary = label_binarize(y, classes=IDS_CLASES)
    roc = {}
    for i, name in enumerate(CLASSES):
        fpr, tpr, thresholds = roc_curve(binary[:, i], proba[:, i])
        pick = np.unique(np.linspace(0, len(fpr) - 1, min(180, len(fpr))).astype(int))
        roc[name] = {
            "fpr": fpr[pick].tolist(),
            "tpr": tpr[pick].tolist(),
            "thresholds": [float(x) if np.isfinite(x) else None for x in thresholds[pick]],
            "auc": float(roc_auc_score(binary[:, i], proba[:, i])),
        }
    return {
        "metrics": {
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "auc": float(roc_auc_score(binary, proba, average="macro", multi_class="ovr")),
        },
        "cm": confusion_matrix(y, pred, labels=IDS_CLASES).tolist(),
        "roc": roc,
        "rows": len(y),
        "support": {CLASSES[i]: int(np.count_nonzero(y == i)) for i in IDS_CLASES},
    }


def _number(value, label: str, lower, upper, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LabInputError(f"{label} debe ser un número válido.")
    if value < lower or value > upper or (integer and int(value) != value):
        raise LabInputError(f"{label} debe estar entre {lower} y {upper}" + (" y ser entero." if integer else "."))
    return int(value) if integer else float(value)


def _boolean(value, label):
    if not isinstance(value, bool):
        raise LabInputError(f"{label} debe ser true o false.")
    return value


def _choice(value, options, label):
    if value not in options:
        raise LabInputError(f"Valor no permitido para {label}.")
    return value


def validate_params(payload) -> dict:
    if not isinstance(payload, dict):
        raise LabInputError("La configuración debe ser un objeto JSON.")
    model = _choice(payload.get("model", DEFAULTS["model"]), ["Regresión Logística", "MLP"], "modelo")
    tf_in, m_in, tr_in = (payload.get(k, {}) for k in ("tfidf", "model_params", "training"))
    if not all(isinstance(x, dict) for x in (tf_in, m_in, tr_in)):
        raise LabInputError("Los parámetros deben agruparse en tfidf, model_params y training.")
    tf = {**DEFAULTS["tfidf"], **tf_in}
    mp = {**(MLP_DEFAULTS if model == "MLP" else DEFAULTS["model_params"]), **m_in}
    tr = {**DEFAULTS["training"], **tr_in}
    for section, allowed, title in [
        (tf, DEFAULTS["tfidf"], "TF-IDF"),
        (mp, MLP_DEFAULTS if model == "MLP" else DEFAULTS["model_params"], "modelo"),
        (tr, DEFAULTS["training"], "entrenamiento"),
    ]:
        if set(section) - set(allowed):
            raise LabInputError(f"Hay parámetros desconocidos en {title}: {', '.join(sorted(set(section) - set(allowed)))}.")
    tf["max_features"] = _number(tf["max_features"], "max_features", 100, 10000, True)
    ng = tf["ngram_range"]
    if not isinstance(ng, (list, tuple)) or len(ng) != 2:
        raise LabInputError("ngram_range debe contener dos enteros, por ejemplo [1, 2].")
    tf["ngram_range"] = [_number(x, "ngram_range", 1, 3, True) for x in ng]
    if tf["ngram_range"][0] > tf["ngram_range"][1]:
        raise LabInputError("El primer valor de ngram_range no puede superar al segundo.")
    tf["min_df"] = _number(tf["min_df"], "min_df", 1, 30, True)
    tf["max_df"] = _number(tf["max_df"], "max_df", 0.1, 1)
    tf["sublinear_tf"] = _boolean(tf["sublinear_tf"], "sublinear_tf")
    if model == "Regresión Logística":
        mp["C"] = _number(mp["C"], "C", 0.0001, 100)
        mp["class_weight"] = _choice(mp["class_weight"], [None, "balanced"], "class_weight")
        mp["max_iter"] = _number(mp["max_iter"], "max_iter", 1, 2000, True)
        mp["solver"] = _choice(mp["solver"], ["lbfgs", "saga"], "solver")
    else:
        layers = mp["hidden_layer_sizes"]
        if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 3:
            raise LabInputError("hidden_layer_sizes debe incluir de una a tres capas.")
        mp["hidden_layer_sizes"] = [_number(x, "neuronas por capa", 1, 256, True) for x in layers]
        mp["activation"] = _choice(mp["activation"], ["relu", "tanh", "logistic", "identity"], "activation")
        mp["solver"] = _choice(mp["solver"], ["adam", "sgd"], "solver: partial_fit admite adam o sgd")
        mp["alpha"] = _number(mp["alpha"], "alpha", 0, 10)
        mp["batch_size"] = _number(mp["batch_size"], "batch_size", 8, 1024, True)
        mp["learning_rate_init"] = _number(mp["learning_rate_init"], "learning_rate_init", 0.000001, 0.1)
        if mp["early_stopping"] is not False:
            raise LabInputError("early_stopping se mantiene en False: la parada se controla fuera del MLP con partial_fit.")
        mp["shuffle"] = _boolean(mp["shuffle"], "shuffle")
    tr["max_epochs"] = _number(tr["max_epochs"], "máximo de épocas", 1, 120, True)
    tr["validation_fraction"] = _number(tr["validation_fraction"], "fracción de validación", 0.05, 0.4)
    tr["patience"] = _number(tr["patience"], "paciencia", 1, 30, True)
    tr["min_delta"] = _number(tr["min_delta"], "mejora mínima", 0, 0.1)
    seed = _number(payload.get("seed", 42), "semilla", 0, 2147483647, True)
    return {"model": model, "tfidf": tf, "model_params": mp, "training": tr, "seed": seed}


def _update(job_id, **changes):
    with _LOCK:
        _JOBS[job_id].update(changes)


def _check_cancel(event):
    if event.is_set():
        raise Cancelled()


def train_experiment(params: dict, progress=None, cancel=None, root=None) -> dict:
    """Ejecuta un modelo sobre todos los registros depurados con etiquetas 0, 1, 2."""
    progress = progress or (lambda **kw: None)
    cancel = cancel or threading.Event()
    started = time.monotonic()
    progress(
        message="Leyendo CSV crudos, seleccionando text y output, y codificando 0, 1, 2.",
        epoch=0,
        max_epochs=params["training"]["max_epochs"] if params["model"] == "MLP" else None,
    )
    train, test = load_data(Path(root) if root else None)
    _check_cancel(cancel)
    progress(
        message=f"Ajustando TF-IDF con {len(train):,} reseñas de entrenamiento.",
        epoch=0,
        max_epochs=params["training"]["max_epochs"] if params["model"] == "MLP" else None,
    )
    tf_params = {**params["tfidf"], "ngram_range": tuple(params["tfidf"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**tf_params)
    X_train = vectorizer.fit_transform(train["text_clean"])
    X_test = vectorizer.transform(test["text_clean"])
    y_train = train["output_id"].to_numpy(dtype=int)
    y_test = test["output_id"].to_numpy(dtype=int)
    _check_cancel(cancel)
    history = {k: [] for k in ["epoca", "train_acc", "val_acc", "train_loss", "val_loss"]}
    best_epoch, epochs_run, validation_n, fit_n, best_val_loss = None, None, 0, len(train), None
    recorded_warnings = []
    with threadpool_limits(limits=2), warnings.catch_warnings(record=True) as warnings_seen:
        warnings.simplefilter("always", ConvergenceWarning)
        if params["model"] == "Regresión Logística":
            progress(
                message="Ajustando Regresión Logística con solver lbfgs sobre las 3 998 reseñas.",
                epoch=None,
                max_epochs=None,
            )
            estimator = LogisticRegression(**params["model_params"], random_state=params["seed"])
            estimator.fit(X_train, y_train)
            _check_cancel(cancel)
        else:
            training = params["training"]
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train,
                y_train,
                test_size=training["validation_fraction"],
                stratify=y_train,
                random_state=params["seed"],
            )
            fit_n, validation_n = len(y_fit), len(y_val)
            model_params = {
                **params["model_params"],
                "hidden_layer_sizes": tuple(params["model_params"]["hidden_layer_sizes"]),
            }
            loop = MLPClassifier(**model_params, random_state=params["seed"])
            classes_arr = np.array(IDS_CLASES)
            best_loss, stale, estimator = float("inf"), 0, None
            for epoch in range(1, training["max_epochs"] + 1):
                _check_cancel(cancel)
                idx = np.random.RandomState(params["seed"] + epoch).permutation(X_fit.shape[0])
                if epoch == 1:
                    loop.partial_fit(X_fit[idx], y_fit[idx], classes=classes_arr)
                else:
                    loop.partial_fit(X_fit[idx], y_fit[idx])
                p_fit, p_val = loop.predict_proba(X_fit), loop.predict_proba(X_val)
                loss_val = log_loss(y_val, p_val, labels=IDS_CLASES)
                history["epoca"].append(epoch)
                history["train_acc"].append(float(accuracy_score(y_fit, np.argmax(p_fit, axis=1))))
                history["val_acc"].append(float(accuracy_score(y_val, np.argmax(p_val, axis=1))))
                history["train_loss"].append(float(log_loss(y_fit, p_fit, labels=IDS_CLASES)))
                history["val_loss"].append(float(loss_val))
                if loss_val < best_loss - training["min_delta"]:
                    best_loss, best_epoch = float(loss_val), epoch
                    estimator, stale = copy.deepcopy(loop), 0
                else:
                    stale += 1
                progress(
                    message=f"Época {epoch}: log-loss de validación {loss_val:.4f}; mejor época {best_epoch}; sin mejora {stale}/{training['patience']}.",
                    epoch=epoch,
                    max_epochs=training["max_epochs"],
                    history=copy.deepcopy(history),
                    best_epoch=best_epoch,
                )
                if stale >= training["patience"]:
                    break
            epochs_run = len(history["epoca"])
            best_val_loss = best_loss
        progress(
            message="Evaluando el modelo final sobre entrenamiento (3 998) y prueba oficial (2 498).",
            epoch=epochs_run,
            max_epochs=params["training"]["max_epochs"] if params["model"] == "MLP" else None,
        )
        _check_cancel(cancel)
        training_result = evaluate(estimator, X_train, y_train)
        test_result = evaluate(estimator, X_test, y_test)
        recorded_warnings = list(dict.fromkeys(str(w.message) for w in warnings_seen))
    notes = [
        "Experimento real sobre las 6 496 reseñas depuradas con codificación numérica 0, 1, 2 (sin -1).",
        "El conjunto oficial de prueba (2 498 reseñas) permanece cerrado durante el entrenamiento y solo se evalúa al final.",
    ]
    if params["model"] == "MLP":
        notes += [
            f"Las curvas muestran únicamente las dos particiones del entrenamiento del MLP: ajuste interno ({fit_n}) y validación interna ({validation_n}).",
            f"La tabla final de entrenamiento reporta el modelo elegido en la época {best_epoch} sobre las {len(train)} reseñas del conjunto oficial de entrenamiento.",
        ]
    return {
        "classes": CLASSES,
        "models": {params["model"]: {"train": training_result, "test": test_result}},
        "params": params,
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "validation_n": validation_n,
        "fit_n": fit_n,
        "best_val_loss": best_val_loss,
        "train_n": len(train),
        "test_n": len(test),
        "feature_count": X_train.shape[1],
        "elapsed": round(time.monotonic() - started, 2),
        "warnings": recorded_warnings,
        "notes": notes,
    }


def _worker(job_id: str, params: dict):
    event = _EVENTS[job_id]
    _update(job_id, status="running")

    def progress(**kw):
        history = kw.pop("history", None)
        best_epoch = kw.pop("best_epoch", None)
        changes = {"progress": kw}
        if history is not None:
            changes["history"] = history
            changes["best_epoch"] = best_epoch
        _update(job_id, **changes)

    try:
        result = train_experiment(params, progress, event)
        _check_cancel(event)
        _update(
            job_id,
            status="completed",
            result=result,
            progress={
                "message": "Experimento terminado.",
                "epoch": result["epochs_run"],
                "max_epochs": params["training"]["max_epochs"] if params["model"] == "MLP" else None,
            },
        )
    except Cancelled:
        _update(
            job_id,
            status="cancelled",
            progress={"message": "Experimento cancelado en un punto seguro.", "epoch": None, "max_epochs": None},
        )
    except Exception as exc:
        LOGGER.exception("Falló el experimento %s", job_id)
        _update(
            job_id,
            status="failed",
            error=str(exc),
            progress={"message": "No se pudo terminar el experimento.", "epoch": None, "max_epochs": None},
        )


def _public(job):
    return copy.deepcopy(job)


@lab_bp.get("/api/lab/config")
def lab_config():
    return jsonify(
        defaults=DEFAULTS,
        mlp_defaults=MLP_DEFAULTS,
        limits={"max_features": [100, 10000], "max_epochs": [1, 120], "max_layers": 3, "max_units_per_layer": 256, "max_active_jobs": 1},
        choices={"lr_solver": ["lbfgs", "saga"], "mlp_solver": ["adam", "sgd"], "activation": ["relu", "tanh", "logistic", "identity"]},
    )


@lab_bp.post("/api/lab/run")
def lab_run():
    try:
        params = validate_params(request.get_json(silent=True))
    except LabInputError as exc:
        return jsonify(error=str(exc)), 400
    with _LOCK:
        active = next((j for j in _JOBS.values() if j["status"] in ["queued", "running"]), None)
        if active:
            return jsonify(error="Ya hay un experimento en ejecución. Espera a que termine o cancélalo.", active_job_id=active["id"]), 409
        for old_id in list(_JOBS)[:-9]:
            _JOBS.pop(old_id, None)
            _EVENTS.pop(old_id, None)
        job_id = uuid.uuid4().hex
        job = {
            "id": job_id,
            "status": "queued",
            "params": params,
            "progress": {"message": "Experimento preparado.", "epoch": None, "max_epochs": None},
            "created_at": time.time(),
            "history": None,
            "result": None,
        }
        _JOBS[job_id], _EVENTS[job_id] = job, threading.Event()
        threading.Thread(target=_worker, args=(job_id, params), daemon=True, name="edurabsa-lab").start()
        return jsonify(_public(job)), 202


@lab_bp.get("/api/lab/jobs/<job_id>")
def lab_job(job_id):
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return jsonify(error="No se encontró ese experimento. El historial se reinicia al cerrar el servidor."), 404
        return jsonify(_public(job))


@lab_bp.post("/api/lab/jobs/<job_id>/cancel")
def lab_cancel(job_id):
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return jsonify(error="No se encontró ese experimento."), 404
        if job["status"] in ["queued", "running"]:
            _EVENTS[job_id].set()
        return jsonify(
            id=job_id,
            status=job["status"],
            cancel_requested=_EVENTS[job_id].is_set(),
            message="Se cancelará al terminar la operación de entrenamiento actual.",
        )
