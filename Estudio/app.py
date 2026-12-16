"""Taller de estudio local para ASSISTments (Trabajo Autónomo, Grupo 8)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

import lab
import project

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("ASSISTMENTS_PROJECT_ROOT", BASE_DIR.parent)).resolve()


def create_app(root: Path = PROJECT_ROOT) -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False
    project.configure(Path(root))
    lab.configure(Path(root))
    app.register_blueprint(lab.lab_bp)

    @app.get("/")
    @app.get("/guion")
    def home():
        return render_template("index.html")

    @app.get("/api/project")
    def context():
        curriculum = json.loads((BASE_DIR / "content/curriculum.json").read_text(encoding="utf-8"))
        curriculum["stages"] = [
            json.loads((BASE_DIR / "content" / name).read_text(encoding="utf-8"))
            for name in curriculum["stage_files"]
        ]
        hyperparameters = json.loads((BASE_DIR / "content/hyperparameters.json").read_text(encoding="utf-8"))
        resumen = json.loads((BASE_DIR / "content/resumen_exposicion.json").read_text(encoding="utf-8"))
        guion = json.loads((BASE_DIR / "content/guion_exposicion.json").read_text(encoding="utf-8"))
        return jsonify(
            curriculum=curriculum,
            hyperparameters=hyperparameters,
            resumen=resumen,
            guion=guion,
            sources=project.source_files(),
            overview=project.overview(),
        )

    @app.get("/api/data")
    def data_preview():
        vista = request.args.get("vista", "prepared")
        if vista not in ("raw", "prepared"):
            return jsonify(error="Vista desconocida."), 400
        return jsonify(project.data_preview(vista))

    @app.get("/api/sorteo")
    def sorteo():
        seed_raw = request.args.get("seed")
        seed = int(seed_raw) if seed_raw and seed_raw.isdigit() else None
        return jsonify(ok=True, asignacion=project.run_sorteo(seed))

    @app.get("/figures/<path:filename>")
    def figure(filename: str):
        return send_from_directory(Path(root) / "codigos/graficas", filename)

    @app.get("/files/<key>")
    def source_file(key: str):
        files = {
            "report_docx": "Trabajo-Autonomo-FC-Grupo-8.docx",
            "report_pdf": "Trabajo-Autonomo-FC-Grupo-8.pdf",
            "excel": "dataset/assistments_visualizacion.xlsx",
            "csv_est": "dataset/assistments_estudiantes_no_supervisado.csv",
            "nb_00": "codigos/00_ASSISTments_Preparacion_Datos.ipynb",
            "nb_01": "codigos/01_ASSISTments_PCA.ipynb",
            "nb_02": "codigos/02_ASSISTments_Clustering_Jerarquico_KMeans.ipynb",
            "nb_03": "codigos/03_ASSISTments_Reglas_Asociacion_Apriori.ipynb",
        }
        if key not in files:
            return jsonify(error="Archivo desconocido."), 404
        target = Path(root) / files[key]
        if key == "report_pdf" and not target.exists():
            alt = Path(root) / "Trabajo-Autonomo-FC-Grupo-8.docx.pdf"
            if alt.exists():
                target = alt
        if not target.exists():
            return jsonify(error="Archivo no encontrado en disco."), 404
        return send_file(target, as_attachment=key != "report_pdf")

    @app.errorhandler(500)
    def internal_error(exc):
        app.logger.exception("Error del taller: %s", exc)
        return jsonify(error="No se pudo completar la operación. Revisa servidor-error.log."), 500

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5005, debug=False, threaded=True)
