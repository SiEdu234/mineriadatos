"""Guía de estudio local, con rutas y módulos separados del dashboard de predicción."""
from pathlib import Path
import json
import os

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

import project
import lab

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("EDURABSA_PROJECT_ROOT", BASE_DIR.parent)).resolve()


def create_app(root=PROJECT_ROOT):
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    project.configure(Path(root))
    lab.configure(Path(root))
    app.register_blueprint(lab.lab_bp)

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/api/project")
    def context():
        with (BASE_DIR / "content/curriculum.json").open(encoding="utf-8") as f:
            curriculum = json.load(f)
        curriculum["stages"] = [
            json.loads((BASE_DIR / "content" / name).read_text(encoding="utf-8"))
            for name in curriculum["stage_files"]
        ]
        with (BASE_DIR / "content/hyperparameters.json").open(encoding="utf-8") as f:
            hyperparameters = json.load(f)
        return jsonify(
            curriculum=curriculum,
            hyperparameters=hyperparameters,
            sources=project.source_files(),
            overview=project.overview(),
        )

    @app.get("/api/baseline")
    def original_results():
        return jsonify(project.baseline())

    @app.get("/api/data")
    def data_preview():
        split = request.args.get("split", "train")
        if split not in ["train", "test"]:
            return jsonify(error="Partición desconocida."), 400
        prepared = request.args.get("prepared", "0") == "1"
        df = project.frame(split, prepared)
        return jsonify(rows=len(df), columns=list(df.columns), sample=project.serializable_rows(df.head(5)))

    @app.post("/api/text")
    def text_inspector():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(project.inspect_text(body.get("text", "")))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.get("/figures/<path:filename>")
    def figure(filename):
        return send_from_directory(Path(root) / "Codigos/graficas", filename)

    @app.get("/files/<key>")
    def source_file(key):
        files = {
            "report": "Practicas-FC-Grupo-8.docx",
            "article": "2508.17008v1.pdf",
            "excel": "Dataset/EduRABSA_SA_Dataset.xlsx",
            "nb_rl": "Codigos/01_EduRABSA_Regresion_Logistica_ML.ipynb",
            "nb_mlp": "Codigos/02_EduRABSA_MLP_Deep_Learning.ipynb",
            "py_rl": "Codigos/local_01_regresion_logistica.py",
            "py_mlp": "Codigos/local_02_mlp_deep_learning.py",
            "dashboard": "Dashboard/app.py",
            "demo": "Dashboard/datos_demo_sin_etiqueta.csv",
        }
        if key not in files:
            return jsonify(error="Archivo desconocido."), 404
        return send_file(Path(root) / files[key], as_attachment=key != "article")

    @app.errorhandler(500)
    def internal_error(exc):
        app.logger.exception("Error de la guía: %s", exc)
        return jsonify(error="No se pudo completar la operación. Revisa el registro del servidor."), 500

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5002, debug=False, threaded=True)
