"""Lectura real del proyecto ASSISTments (códigos, datasets y sorteo) para el taller de estudio."""
from __future__ import annotations

from pathlib import Path
import random
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE: dict[str, object] = {}

INTEGRANTES = [
    "Moreira Pérez Elkin Jeacoman (Coordinador)",
    "García Intriago Zharick Monserrate",
    "Párraga Meza José Andrés",
    "Solorzano Pinargote Alfredo Omar",
    "Sornoza Loaiza Roger Federick",
    "Vera García Rafael Eduardo",
]

BLOQUES_SORTEO = [
    "Bloque 1: Negocio y preparación de datos",
    "Bloque 2: Algoritmo PCA",
    "Bloque 3: Clustering (Ward y K-Means)",
    "Bloque 4: Reglas de Asociación (Apriori)",
    "Bloque 5: Evaluación comparativa y QA",
    "Bloque 6: Despliegue y conclusiones",
]

SOURCE_MAP = {
    "prep": ("codigos/local_00_preparar_datos.py", "Colab 00 · Preparación de datos"),
    "pca": ("codigos/local_01_pca.py", "Colab 01 · Algoritmo PCA"),
    "clust": ("codigos/local_02_clustering.py", "Colab 02 · Clustering Ward y K-Means"),
    "apriori": ("codigos/local_03_apriori.py", "Colab 03 · Reglas Apriori"),
}


def configure(root: Path) -> None:
    global PROJECT_ROOT
    PROJECT_ROOT = Path(root).resolve()
    _CACHE.clear()


def source_files() -> dict:
    out = {}
    for key, (rel, label) in SOURCE_MAP.items():
        path = PROJECT_ROOT / rel
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        out[key] = {"name": label, "path": rel, "lines": lines}
    return out


def load_students() -> pd.DataFrame:
    if "students" not in _CACHE:
        path = PROJECT_ROOT / "dataset/assistments_estudiantes_no_supervisado.csv"
        _CACHE["students"] = pd.read_csv(path)
    return _CACHE["students"]


def load_raw_sample(nrows: int = 8) -> pd.DataFrame:
    if "raw_sample" not in _CACHE:
        gz = PROJECT_ROOT / "dataset/assistments_rf_dataset.csv.gz"
        raw = gz if gz.exists() else (PROJECT_ROOT / "dataset/assistments_rf_dataset.csv")
        df = pd.read_csv(raw, nrows=nrows, compression="infer")
        cols = [
            "student_id",
            "unit_test_assignment_log_id",
            "score",
            "action_problem_started",
            "action_correct_response",
            "action_wrong_response",
            "action_answer_requested",
            "notfinish_percent",
            "max_attempts",
        ]
        cols = [c for c in cols if c in df.columns]
        _CACHE["raw_sample"] = df[cols].copy()
    return _CACHE["raw_sample"]


def data_preview(vista: str) -> dict:
    if vista == "raw":
        df = load_raw_sample(6)
        return {
            "vista": "raw",
            "rows": 51042,
            "total_cols": 727,
            "shown_cols": list(df.columns),
            "sample": df.round(3).fillna("").to_dict(orient="records"),
            "note": "Archivo original (51,042 filas x 727 columnas). Se muestran 9 columnas clave, incluyendo score antes de retirarla y max_attempts antes de corregir -1.",
        }
    df = load_students()
    cols = [
        "student_id",
        "n_pruebas_unidad",
        "action_problem_started",
        "action_correct_response",
        "action_wrong_response",
        "action_answer_requested",
        "notfinish_percent",
        "max_attempts",
        "tasa_acierto",
        "tasa_ayuda",
    ]
    cols = [c for c in cols if c in df.columns]
    return {
        "vista": "prepared",
        "rows": int(len(df)),
        "total_cols": int(df.shape[1]),
        "shown_cols": cols,
        "sample": df[cols].head(6).round(3).to_dict(orient="records"),
        "note": "Dataset no supervisado consolidado (3,000 estudiantes x 24 columnas, 0 nulos, sin la columna score y con -1 imputado por la mediana 3.0).",
    }


def overview() -> dict:
    df = load_students()
    return {
        "raw_rows": 51042,
        "raw_cols": 727,
        "unit_tests": 4666,
        "students": int(len(df)),
        "model_vars": 18,
        "derived_vars": 3,
        "sentinel_imputed": 473,
        "pca_components": 4,
        "pca_variance": 76.43,
        "kmeans_k": 3,
        "kmeans_silhouette": 0.4342,
        "ward_silhouette": 0.4691,
        "apriori_rules": 18,
        "colabs": [
            {"titulo": "Colab 00: Preparación de datos", "url": "https://colab.research.google.com/drive/1LLuW65EL3Y9g1h6sUd9EktEzeh4aB-ey#scrollTo=hZ9-u4MKpphD"},
            {"titulo": "Colab 01: Algoritmo PCA", "url": "https://colab.research.google.com/drive/15PRQ835dlusScd9KsWGxbAhQYU_SnEPU#scrollTo=1VsNKxdok01Z"},
            {"titulo": "Colab 02: Clustering Ward y K-Means", "url": "https://colab.research.google.com/drive/1JaZOMZC6ENWENXIA9VfMdfJGrIGes8vN#scrollTo=cWxrWDxak7KJ"},
            {"titulo": "Colab 03: Reglas Apriori", "url": "https://colab.research.google.com/drive/12FGGkPsG2hCYOlUDkcDqv5nAOsH7BSgL#scrollTo=GmnQ5_XvlQxe"},
            {"titulo": "Paper original EDM 2024 (DOI)", "url": "https://doi.org/10.5281/zenodo.12729826"},
            {"titulo": "Repositorio oficial EDMCup2023", "url": "https://github.com/DSAatUSU/EDMCup2023"},
        ],
    }


def run_sorteo(seed: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    personas = list(INTEGRANTES)
    rng.shuffle(personas)
    return [
        {"orden": i + 1, "bloque": bloque, "integrante": persona}
        for i, (bloque, persona) in enumerate(zip(BLOQUES_SORTEO, personas))
    ]
