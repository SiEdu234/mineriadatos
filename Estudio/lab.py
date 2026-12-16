"""Laboratorio interactivo real sobre los 3,000 estudiantes de ASSISTments.

Permite modificar hiperparámetros de PCA, K-Means y Apriori en vivo sin tocar los
archivos guardados del proyecto ni el paquete del dashboard.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

lab_bp = Blueprint("lab", __name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_CACHE: dict[str, object] = {}

VARS_MODELO = [
    "action_assignment_started",
    "action_assignment_finished",
    "action_assignment_resumed",
    "action_problem_started",
    "action_problem_finished",
    "action_correct_response",
    "action_wrong_response",
    "action_open_response",
    "action_continue_selected",
    "action_hint_requested",
    "action_explanation_requested",
    "action_answer_requested",
    "available_core_tutoring_hint",
    "available_core_tutoring_explanation",
    "available_core_tutoring_answer",
    "available_core_tutoring_no_tutoring",
    "max_attempts",
    "notfinish_percent",
]


def configure(root: Path) -> None:
    global PROJECT_ROOT
    PROJECT_ROOT = Path(root).resolve()
    _DATA_CACHE.clear()


def _get_df() -> pd.DataFrame:
    if "df" not in _DATA_CACHE:
        df = pd.read_csv(PROJECT_ROOT / "dataset/assistments_estudiantes_no_supervisado.csv")
        _DATA_CACHE["df"] = df
        _DATA_CACHE["X"] = df[VARS_MODELO].to_numpy(dtype=float)
        scaler = StandardScaler()
        _DATA_CACHE["X_scaled"] = scaler.fit_transform(_DATA_CACHE["X"])
        _DATA_CACHE["trans"] = _build_transactions(df)
    return _DATA_CACHE["df"]


def _build_transactions(df: pd.DataFrame) -> pd.DataFrame:
    trans = pd.DataFrame(index=df.index)
    trans["Alta_Actividad"] = df["action_problem_started"] >= df["action_problem_started"].quantile(0.66)
    trans["Baja_Actividad"] = df["action_problem_started"] <= df["action_problem_started"].quantile(0.33)
    trans["Usa_Pistas"] = df["action_hint_requested"] > 0
    trans["Usa_Explicacion"] = df["action_explanation_requested"] > 0
    trans["Solicita_Respuesta"] = df["action_answer_requested"] >= df["action_answer_requested"].quantile(0.66)
    trans["Alto_Error"] = df["action_wrong_response"] >= df["action_wrong_response"].quantile(0.66)
    trans["Alto_Acierto"] = df["tasa_acierto"] >= df["tasa_acierto"].quantile(0.66)
    trans["Bajo_Acierto"] = df["tasa_acierto"] <= df["tasa_acierto"].quantile(0.33)
    trans["Reanuda_Tareas"] = df["action_assignment_resumed"] >= df["action_assignment_resumed"].quantile(0.66)
    trans["Alto_Abandono"] = df["notfinish_percent"] >= 0.25
    trans["Completa_Tareas"] = df["notfinish_percent"] == 0.0
    trans["Usa_Resp_Abierta"] = df["action_open_response"] >= df["action_open_response"].quantile(0.66)
    return trans.astype(bool)


def _run_apriori(trans_df: pd.DataFrame, min_support: float, min_confidence: float, min_lift: float, max_len: int = 3):
    n = len(trans_df)
    cols = list(trans_df.columns)
    arr = trans_df.to_numpy(dtype=bool)
    col_idx = {c: i for i, c in enumerate(cols)}

    freq = {}
    level_sets = []
    for c in cols:
        sup = float(arr[:, col_idx[c]].mean())
        if sup >= min_support:
            fs = frozenset([c])
            freq[fs] = sup
            level_sets.append(fs)

    k = 2
    while level_sets and k <= max_len:
        cands = set()
        for a, b in combinations(level_sets, 2):
            u = a | b
            if len(u) == k and all((u - {x}) in freq for x in u):
                cands.add(u)
        next_level = []
        for cand in cands:
            idxs = [col_idx[c] for c in cand]
            sup = float(arr[:, idxs].all(axis=1).mean())
            if sup >= min_support:
                freq[cand] = sup
                next_level.append(cand)
        level_sets = next_level
        k += 1

    rules = []
    for itemset, sup_xy in freq.items():
        if len(itemset) < 2:
            continue
        for y in itemset:
            x = itemset - {y}
            sup_x = freq[x]
            sup_y = freq[frozenset([y])]
            conf = sup_xy / sup_x
            lift = conf / sup_y
            conv = (1.0 - sup_y) / (1.0 - conf) if conf < 1.0 else 99.0
            if conf >= min_confidence and lift >= min_lift:
                rules.append({
                    "antecedente": sorted(x),
                    "consecuente": y,
                    "soporte": round(sup_xy, 4),
                    "confianza": round(conf, 4),
                    "lift": round(lift, 4),
                    "conviccion": round(conv, 4),
                    "estudiantes": int(round(sup_xy * n)),
                })

    pruned = []
    for r in rules:
        x_set = set(r["antecedente"])
        redundant = False
        for o in rules:
            o_set = set(o["antecedente"])
            if o["consecuente"] == r["consecuente"] and o_set < x_set:
                if o["soporte"] > r["soporte"]:
                    redundant = True
                    break
        if not redundant:
            pruned.append(r)

    pruned.sort(key=lambda r: (r["lift"], r["confianza"]), reverse=True)
    return len(freq), len(rules), pruned


@lab_bp.get("/api/lab/config")
def lab_config():
    _get_df()
    return jsonify(
        ok=True,
        defaults={
            "pca": {"n_components": 4, "scale": True},
            "kmeans": {"k": 3, "n_components": 4},
            "apriori": {"min_support": 0.10, "min_confidence": 0.60, "min_lift": 1.15},
        },
        baseline={
            "pca_var_4": 76.43,
            "kmeans_silhouette": 0.4342,
            "kmeans_db": 0.9776,
            "kmeans_ch": 2062.80,
            "apriori_pruned": 18,
        },
    )


@lab_bp.post("/api/lab/pca")
def lab_pca():
    _get_df()
    body = request.get_json(silent=True) or {}
    n_comp = int(body.get("n_components", 4))
    scale = bool(body.get("scale", True))
    if not (2 <= n_comp <= 10):
        return jsonify(error="El número de componentes debe estar entre 2 y 10."), 400

    t0 = time.perf_counter()
    X = _DATA_CACHE["X_scaled"] if scale else _DATA_CACHE["X"]
    pca = PCA(n_components=n_comp, random_state=42)
    pca.fit(X)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    rows = []
    acum = 0.0
    for i, (ev, vr) in enumerate(zip(pca.explained_variance_, pca.explained_variance_ratio_), 1):
        pct = float(vr * 100)
        acum += pct
        rows.append({
            "componente": f"PC{i}",
            "autovalor": round(float(ev), 4),
            "varianza_pct": round(pct, 2),
            "acumulada_pct": round(acum, 2),
        })

    return jsonify(
        ok=True,
        scale=scale,
        n_components=n_comp,
        varianza_total=round(acum, 2),
        kaiser_count=int(sum(1 for r in rows if r["autovalor"] >= 1.0)),
        tiempo_ms=ms,
        componentes=rows,
        interpretacion=(
            "Con StandardScaler, las 18 variables pesan por igual y 4 componentes retienen 76.43%."
            if scale else
            "Sin StandardScaler, las variables con números grandes dominan PC1 y los autovalores dejan de ser comparables con el criterio de Kaiser."
        ),
    )


@lab_bp.post("/api/lab/kmeans")
def lab_kmeans():
    df = _get_df()
    body = request.get_json(silent=True) or {}
    k = int(body.get("k", 3))
    n_comp = int(body.get("n_components", 4))
    if not (2 <= k <= 8):
        return jsonify(error="El número de clústeres k debe estar entre 2 y 8."), 400
    if not (2 <= n_comp <= 8):
        return jsonify(error="Los componentes PCA deben estar entre 2 y 8."), 400

    t0 = time.perf_counter()
    X_pca = PCA(n_components=n_comp, random_state=42).fit_transform(_DATA_CACHE["X_scaled"])
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    labels = km.fit_predict(X_pca)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    sil = round(float(silhouette_score(X_pca, labels)), 4)
    db = round(float(davies_bouldin_score(X_pca, labels)), 4)
    ch = round(float(calinski_harabasz_score(X_pca, labels)), 2)

    tmp = df[["action_problem_started", "action_answer_requested", "notfinish_percent", "tasa_acierto"]].copy()
    tmp["c"] = labels
    grupos = []
    for cid, grp in tmp.groupby("c"):
        grupos.append({
            "cluster": f"Clúster {int(cid)}",
            "n": int(len(grp)),
            "pct": round(len(grp) / len(df) * 100, 1),
            "problemas": round(float(grp["action_problem_started"].mean()), 1),
            "pide_resp": round(float(grp["action_answer_requested"].mean()), 1),
            "abandono_pct": round(float(grp["notfinish_percent"].mean() * 100), 1),
            "acierto_pct": round(float(grp["tasa_acierto"].mean() * 100), 1),
        })
    grupos.sort(key=lambda g: g["problemas"])

    return jsonify(
        ok=True,
        k=k,
        n_components=n_comp,
        sse=round(float(km.inertia_), 2),
        silhouette=sil,
        davies_bouldin=db,
        calinski_harabasz=ch,
        tiempo_ms=ms,
        grupos=grupos,
    )


@lab_bp.post("/api/lab/apriori")
def lab_apriori():
    _get_df()
    body = request.get_json(silent=True) or {}
    min_sup = float(body.get("min_support", 0.10))
    min_conf = float(body.get("min_confidence", 0.60))
    min_lift = float(body.get("min_lift", 1.15))
    if not (0.05 <= min_sup <= 0.40):
        return jsonify(error="min_support debe estar entre 0.05 y 0.40."), 400
    if not (0.40 <= min_conf <= 0.95):
        return jsonify(error="min_confidence debe estar entre 0.40 y 0.95."), 400
    if not (1.00 <= min_lift <= 2.50):
        return jsonify(error="min_lift debe estar entre 1.00 y 2.50."), 400

    t0 = time.perf_counter()
    n_freq, n_raw, pruned = _run_apriori(_DATA_CACHE["trans"], min_sup, min_conf, min_lift)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    return jsonify(
        ok=True,
        min_support=min_sup,
        min_confidence=min_conf,
        min_lift=min_lift,
        itemsets_frecuentes=n_freq,
        reglas_iniciales=n_raw,
        reglas_podadas=len(pruned),
        eliminadas=n_raw - len(pruned),
        tiempo_ms=ms,
        reglas=pruned[:12],
    )
