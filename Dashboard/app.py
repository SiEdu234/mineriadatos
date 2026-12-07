"""Dashboard de EduRABSA: inferencia con los dos modelos ya entrenados."""
from __future__ import annotations

import csv
import io
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "edurabsa_modelos_dashboard.joblib"
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_ROWS = 10_000
MAX_TEXT_LENGTH = 20_000


def limpiar_texto(texto: str) -> str:
    """Mismas reglas que limpiar_texto del notebook de entrenamiento."""
    texto = str(texto).lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-z\s']", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


class InputError(ValueError):
    pass


def leer_csv(uploaded) -> pd.DataFrame:
    if uploaded is None or not uploaded.filename:
        raise InputError("Selecciona un archivo CSV.")
    if not uploaded.filename.lower().endswith(".csv"):
        raise InputError("Selecciona un archivo con extensión .csv.")
    raw = uploaded.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise InputError("El archivo supera el límite de 5 MB.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError("Guarda el archivo como CSV UTF-8 y vuelve a subirlo.") from exc
    if not content.strip():
        raise InputError("El archivo está vacío.")
    try:
        try:
            separator = csv.Sniffer().sniff(content[:8192], delimiters=",;\t").delimiter
        except csv.Error:
            separator = ","
        headers = [c.strip() for c in next(csv.reader(io.StringIO(content), delimiter=separator))]
        if len(set(headers)) != len(headers) or any(not c for c in headers):
            raise InputError("Los encabezados deben tener nombres únicos y no estar vacíos.")
        frame = pd.read_csv(io.StringIO(content), sep=separator, dtype=str,
                            keep_default_na=False, nrows=MAX_ROWS + 1)
        frame.columns = headers
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error, StopIteration, ValueError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("No se pudo leer el CSV. Revisa sus encabezados y separadores.") from exc
    if any(c.lower() == "output" for c in frame.columns):
        raise InputError("El CSV contiene output, la etiqueta real. Retira esa columna para analizar datos sin etiqueta.")
    if "text" not in frame.columns:
        raise InputError("El CSV debe incluir una columna llamada text con las reseñas en inglés.")
    if frame.empty:
        raise InputError("El CSV tiene encabezados, pero no contiene reseñas.")
    if len(frame) > MAX_ROWS:
        raise InputError("El máximo es de 10 000 reseñas por archivo.")
    validar_textos(frame["text"].tolist())
    return frame


def validar_textos(textos: list[str]) -> list[str]:
    if any(len(t) > MAX_TEXT_LENGTH for t in textos):
        raise InputError("Cada reseña puede contener hasta 20 000 caracteres.")
    cleaned = [limpiar_texto(t) for t in textos]
    invalid = [str(i + 1) for i, t in enumerate(cleaned) if not t]
    if invalid:
        raise InputError("Hay reseñas vacías o sin texto válido después de la limpieza en los registros: "
                         + ", ".join(invalid[:8]) + ". Corrígelas antes de predecir.")
    return cleaned


def create_app(model_path: Path = MODEL_PATH) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES + 256 * 1024
    app.json.ensure_ascii = False
    bundle, load_error = None, None
    try:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            bundle = joblib.load(model_path)
        if any(w.category.__name__ == "InconsistentVersionWarning" for w in notes):
            raise ValueError("Instala las versiones de requirements.txt para cargar el modelo con el entorno correcto.")
        if not isinstance(bundle, dict) or not bundle.get("models") or "vectorizer" not in bundle:
            raise ValueError("El paquete no incluye los modelos y el vectorizador esperados.")
        if set(bundle.get("classes", [])) != {"negative", "neutral", "positive"}:
            raise ValueError("El paquete no contiene las tres polaridades esperadas.")
    except Exception as exc:
        bundle = None
        load_error = str(exc)
        app.logger.error("No se pudo cargar el paquete: %s", exc)

    def require_bundle():
        if bundle is None:
            raise InputError(load_error or "El paquete de modelos no está disponible.")

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/api/models")
    def models():
        if bundle is None:
            return jsonify(error=load_error), 503
        catalog = []
        for name in bundle["models"]:
            evaluation = bundle.get("model_metrics", {}).get(name, {}).get("evaluation", {})
            catalog.append({"name": name, "metrics": evaluation})
        best = max(catalog, key=lambda row: row["metrics"].get("F1*", -1))
        return jsonify(models=catalog, default_model=bundle.get("default_model_name", best["name"]),
                       best_model=best["name"], vocabulary_size=len(bundle["vectorizer"].vocabulary_))

    @app.get("/datos-demo.csv")
    def demo():
        return send_file(BASE_DIR / "datos_demo_sin_etiqueta.csv", as_attachment=True,
                         download_name="datos_demo_sin_etiqueta.csv", mimetype="text/csv")

    @app.post("/api/preview")
    def preview():
        require_bundle()
        frame = leer_csv(request.files.get("file"))
        columns = list(dict.fromkeys([c for c in ["id", "original_id", "text"] if c in frame]
                                    + list(frame.columns)))[:6]
        return jsonify(rows=len(frame), columns=list(frame.columns), label_present=False,
                       preview_columns=columns,
                       preview=json.loads(frame[columns].head(5).to_json(orient="records")))

    @app.post("/api/predict")
    def predict():
        require_bundle()
        if request.is_json:
            body = request.get_json(silent=True) or {}
            if not isinstance(body, dict):
                raise InputError("La solicitud debe contener una reseña y un modelo.")
            text = body.get("text")
            if not isinstance(text, str):
                raise InputError("Escribe una reseña para analizar.")
            frame = pd.DataFrame({"text": [text]})
            model_name = body.get("model")
        else:
            frame = leer_csv(request.files.get("file"))
            model_name = request.form.get("model")
        if model_name not in bundle["models"]:
            raise InputError("Selecciona uno de los dos modelos disponibles.")
        cleaned = validar_textos(frame["text"].tolist())
        features = bundle["vectorizer"].transform(cleaned)
        # Evita clasificar una reseña sin ninguna palabra conocida por TF-IDF.
        unknown = np.flatnonzero(features.getnnz(axis=1) == 0)
        if len(unknown):
            rows = ", ".join(str(int(i) + 1) for i in unknown[:8])
            raise InputError("No hay términos del vocabulario entrenado en los registros: " + rows
                             + ". Revisa que sean reseñas en inglés.")
        estimator = bundle["models"][model_name]
        raw_labels = estimator.predict(features)
        probabilities = estimator.predict_proba(features)
        id_to_label = bundle.get("id_to_label")
        if id_to_label:
            labels = np.array([id_to_label[int(c)] for c in raw_labels])
            class_indices = {id_to_label[int(c)]: i for i, c in enumerate(estimator.classes_)}
        else:
            labels = raw_labels
            class_indices = {str(c): i for i, c in enumerate(estimator.classes_)}
        output = frame.copy()
        output["modelo"] = model_name
        output["sentimiento_predicho"] = labels
        for c in bundle["classes"]:
            output[f"probabilidad_{c}"] = probabilities[:, class_indices[c]]
        counts = {c: int(np.count_nonzero(labels == c)) for c in bundle["classes"]}
        return jsonify(model=model_name, rows=len(output), counts=counts,
                       columns=list(output.columns),
                       results=json.loads(output.to_json(orient="records", double_precision=8)))

    @app.post("/api/tokenize")
    def tokenize():
        require_bundle()
        body = request.get_json(silent=True) or {}
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise InputError("Escribe una reseña en inglés para desglosar sus tokens.")
        if len(text) > MAX_TEXT_LENGTH:
            raise InputError("Cada reseña puede contener hasta 20 000 caracteres.")
        cleaned = limpiar_texto(text)
        if not cleaned:
            raise InputError("El texto quedó vacío después de la limpieza.")
        vec = bundle["vectorizer"]
        vocab = vec.vocabulary_
        names = vec.get_feature_names_out()
        tokens = vec.build_tokenizer()(cleaned)
        neg_words = {"not", "no", "never", "don", "doesn", "didn", "wasn", "weren", "isn", "aren", "can", "couldn", "won", "hardly"}
        unigrams = [{"term": t, "in_vocab": t in vocab, "is_negation": t in neg_words} for t in tokens]
        bigrams = [
            {
                "term": f"{tokens[i]} {tokens[i + 1]}",
                "in_vocab": f"{tokens[i]} {tokens[i + 1]}" in vocab,
                "is_negation": tokens[i] in neg_words or tokens[i + 1] in neg_words,
            }
            for i in range(len(tokens) - 1)
        ]
        vec_row = vec.transform([cleaned]).tocoo()
        top = sorted(zip(vec_row.col, vec_row.data), key=lambda pair: -pair[1])[:15]
        return jsonify(
            cleaned=cleaned,
            unigrams=unigrams,
            bigrams=bigrams,
            nonzero=int(vec_row.nnz),
            vocab_total=int(len(names)),
            vocab_unigrams=int(sum(" " not in t for t in names)),
            vocab_bigrams=int(sum(" " in t for t in names)),
            features=[
                {
                    "term": str(names[i]),
                    "kind": "Bigrama" if " " in str(names[i]) else "Unigrama",
                    "weight": round(float(w), 6),
                }
                for i, w in top
            ],
        )

    @app.errorhandler(InputError)
    def invalid_input(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="El archivo supera el límite de 5 MB."), 413

    @app.errorhandler(400)
    def malformed_request(_exc):
        return jsonify(error="La solicitud no es válida. Revisa los datos e inténtalo de nuevo."), 400

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5001, debug=False)
