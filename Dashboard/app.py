"""
app.py
Servidor Flask del Dashboard de ASSISTments (Aprendizaje No Supervisado, Grupo 8).
Puerto 5004 para convivir sin conflictos con el dashboard de práctica (5001).
"""

import io
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
ART = joblib.load(BASE_DIR / "assistments_modelos_dashboard.joblib")
DEMO_CSV = BASE_DIR / "datos_demo_estudiantes.csv"

VARS = ART["vars_modelo"]
SCALER = ART["scaler"]
PCA_MODEL = ART["pca"]
KMEANS = ART["kmeans"]
PERFILES = ART["perfiles"]
PERFILES_BASE = ART["perfiles_base"]
REGLAS = ART["reglas"]
UMBRALES = ART["umbrales"]
TRAD = ART["traduccion_items"]
COHORTE = ART["cohorte"]

app = Flask(__name__, template_folder="templates", static_folder="static")


def evaluar_habitos(vals: dict):
    denom = vals["action_correct_response"] + vals["action_wrong_response"]
    tasa_acierto = (vals["action_correct_response"] / denom) if denom > 0 else 0.0
    u = UMBRALES
    checks = [
        ("Alta_Actividad", vals["action_problem_started"] >= u["q66_prob_started"]),
        ("Baja_Actividad", vals["action_problem_started"] <= u["q33_prob_started"]),
        ("Usa_Pistas", vals["action_hint_requested"] > 0),
        ("Usa_Explicacion", vals["action_explanation_requested"] > 0),
        ("Solicita_Respuesta", vals["action_answer_requested"] >= u["q66_answer_req"]),
        ("Alto_Error", vals["action_wrong_response"] >= u["q66_wrong_resp"]),
        ("Alto_Acierto", tasa_acierto >= u["q66_tasa_acierto"]),
        ("Bajo_Acierto", tasa_acierto <= u["q33_tasa_acierto"]),
        ("Reanuda_Tareas", vals["action_assignment_resumed"] >= u["q66_asig_resumed"]),
        ("Alto_Abandono", vals["notfinish_percent"] >= 0.25),
        ("Completa_Tareas", vals["notfinish_percent"] == 0.0),
        ("Usa_Resp_Abierta", vals["action_open_response"] >= u["q66_open_resp"]),
    ]
    activos = [k for k, ok in checks if ok]
    s = set(activos)
    reglas_activas = [r for r in REGLAS if set(r["lhs"]).issubset(s)]
    return activos, reglas_activas, round(tasa_acierto, 3)


def completar_vector_desde_controles(base_id: str, prob_fin: float, wrong_resp: float, ans_req: float, notfinish_pct: float):
    """Parte de un perfil real del cohorte y ajusta coherentemente los 4 indicadores elegidos."""
    base = dict(PERFILES_BASE.get(str(base_id), PERFILES_BASE["1"]))
    ref_prob = max(base["action_problem_finished"], 1.0)
    escala = prob_fin / ref_prob

    # Ajustar proporcionalmente contadores ligados al volumen de actividad
    for col in [
        "action_assignment_started",
        "action_assignment_finished",
        "action_assignment_resumed",
        "action_problem_started",
        "action_continue_selected",
        "action_open_response",
        "available_core_tutoring_hint",
        "available_core_tutoring_answer",
        "available_core_tutoring_no_tutoring",
    ]:
        base[col] = round(max(0.0, base[col] * escala), 3)

    base["action_problem_finished"] = round(prob_fin, 3)
    base["action_problem_started"] = round(max(base["action_problem_started"], prob_fin), 3)
    base["action_wrong_response"] = round(wrong_resp, 3)
    base["action_correct_response"] = round(max(0.0, prob_fin * 0.72), 3)
    base["action_answer_requested"] = round(ans_req, 3)
    base["notfinish_percent"] = round(notfinish_pct / 100.0, 4)
    return base


def predecir_vector(vals: dict):
    X_sc = SCALER.transform(pd.DataFrame([vals], columns=VARS))
    X_pca = PCA_MODEL.transform(X_sc)
    cid = int(KMEANS.predict(X_pca)[0])
    habitos, reglas_activas, tasa_acierto = evaluar_habitos(vals)
    alerta = any(r["lhs_str"] == "{Solicita_Respuesta}" and r["rhs_str"] == "{Alto_Error}" for r in reglas_activas)
    return {
        "cluster": cid,
        "perfil": PERFILES[cid],
        "pc1": round(float(X_pca[0, 0]), 3),
        "pc2": round(float(X_pca[0, 1]), 3),
        "tasa_acierto": tasa_acierto,
        "habitos_texto": [TRAD[h] for h in habitos],
        "reglas_activadas": reglas_activas[:4],
        "alerta_error": alerta,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info")
def api_info():
    # Muestra estratificada de 600 puntos reales para dibujar un mapa PC1-PC2 rápido y limpio
    muestra = COHORTE.sample(600, random_state=42)[["PC1", "PC2", "cluster"]]
    puntos = [[round(float(r.PC1), 2), round(float(r.PC2), 2), int(r.cluster)] for r in muestra.itertuples(index=False)]
    centroides = [{"cluster": i, "pc1": round(float(c[0]), 2), "pc2": round(float(c[1]), 2)} for i, c in enumerate(KMEANS.cluster_centers_)]
    ejemplos = [
        {"id": "0", "nombre": "Estudiante con abandono alto (típico Clúster 0)", "prob_fin": 30, "wrong_resp": 10, "ans_req": 4, "notfinish": 30},
        {"id": "1", "nombre": "Estudiante constante (típico Clúster 1)", "prob_fin": 160, "wrong_resp": 45, "ans_req": 16, "notfinish": 10},
        {"id": "2", "nombre": "Estudiante de práctica intensiva (típico Clúster 2)", "prob_fin": 390, "wrong_resp": 120, "ans_req": 55, "notfinish": 8},
    ]
    return jsonify({
        "ok": True,
        "metricas": ART["metricas"],
        "ejemplos": ejemplos,
        "reglas": REGLAS,
        "puntos": puntos,
        "centroides": centroides,
        "centroides_resumen": ART["centroides_resumen"],
        "promedio_cohorte": ART["promedio_cohorte"],
    })


@app.route("/api/clusters")
def api_clusters():
    cid_param = request.args.get("cluster", "all")
    try:
        nf_min = max(0.0, min(100.0, float(request.args.get("nf_min", 0))))
        nf_max = max(0.0, min(100.0, float(request.args.get("nf_max", 100))))
    except ValueError:
        return jsonify({"ok": False, "error": "Rango de notfinish_percent inválido."}), 400
    if nf_min > nf_max:
        nf_min, nf_max = nf_max, nf_min

    sub = COHORTE[
        (COHORTE["notfinish_percent"] * 100.0 >= nf_min - 1e-9)
        & (COHORTE["notfinish_percent"] * 100.0 <= nf_max + 1e-9)
    ]
    if cid_param in ("0", "1", "2"):
        sub = sub[sub["cluster"] == int(cid_param)]

    conteo = {str(c): int((sub["cluster"] == c).sum()) for c in (0, 1, 2)}
    resumen = {
        "n": int(len(sub)),
        "pct": round(float(len(sub) / len(COHORTE) * 100), 1),
        "prob_fin": round(float(sub["action_problem_finished"].mean()), 1) if len(sub) else 0.0,
        "notfinish_pct": round(float(sub["notfinish_percent"].mean() * 100), 1) if len(sub) else 0.0,
        "tasa_acierto_pct": round(float(sub["tasa_acierto"].mean() * 100), 1) if len(sub) else 0.0,
        "resp_ped": round(float(sub["action_answer_requested"].mean()), 1) if len(sub) else 0.0,
    }
    top = sub.sort_values(by=["notfinish_percent", "action_problem_finished"], ascending=[False, True]).head(25)
    muestra = [
        {
            "student_id": str(r.student_id),
            "cluster": int(r.cluster),
            "perfil": PERFILES[int(r.cluster)]["corto"],
            "prob_fin": round(float(r.action_problem_finished), 1),
            "notfinish_pct": round(float(r.notfinish_percent * 100), 1),
            "tasa_acierto_pct": round(float(r.tasa_acierto * 100), 1),
            "resp_ped": round(float(r.action_answer_requested), 1),
        }
        for r in top.itertuples(index=False)
    ]
    return jsonify({"ok": True, "conteo": conteo, "resumen": resumen, "muestra": muestra})


@app.route("/api/predict-simple", methods=["POST"])
def api_predict_simple():
    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    try:
        base_id = str(data.get("base_id", "1"))
        prob_fin = float(data["prob_fin"])
        wrong_resp = float(data["wrong_resp"])
        ans_req = float(data["ans_req"])
        notfinish = float(data["notfinish"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"ok": False, "error": "Todos los controles deben tener un valor numérico válido."}), 400

    if any(math.isnan(x) or math.isinf(x) for x in (prob_fin, wrong_resp, ans_req, notfinish)):
        return jsonify({"ok": False, "error": "Se detectó un valor no finito."}), 400
    if prob_fin < 0 or wrong_resp < 0 or ans_req < 0 or notfinish < 0 or notfinish > 100:
        return jsonify({"ok": False, "error": "Control QA: no se aceptan valores negativos y el abandono debe ir de 0% a 100%."}), 400

    vals = completar_vector_desde_controles(base_id, prob_fin, wrong_resp, ans_req, notfinish)
    res = predecir_vector(vals)
    res["latencia_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    res["ok"] = True
    return jsonify(res)


@app.route("/api/predict-csv", methods=["POST"])
def api_predict_csv():
    t0 = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Selecciona un archivo CSV antes de analizar."}), 400
    try:
        df_in = pd.read_csv(request.files["file"])
    except Exception as exc:
        return jsonify({"ok": False, "error": f"No se pudo leer el archivo CSV: {exc}"}), 400

    faltantes = [c for c in VARS if c not in df_in.columns]
    if faltantes:
        return jsonify({"ok": False, "error": f"El CSV no tiene todas las columnas requeridas (falta {faltantes[0]}). Descarga el CSV de ejemplo para ver el formato."}), 400
    if len(df_in) == 0:
        return jsonify({"ok": False, "error": "El archivo CSV está vacío."}), 400

    for col in VARS:
        serie = pd.to_numeric(df_in[col], errors="coerce")
        if serie.isna().any() or (serie < 0).any():
            return jsonify({"ok": False, "error": f"Control QA: la columna '{col}' contiene valores vacíos o negativos."}), 400
        if col == "notfinish_percent" and (serie > 1.0).any():
            return jsonify({"ok": False, "error": "Control QA: 'notfinish_percent' debe estar entre 0 y 1."}), 400
        df_in[col] = serie

    X_sc = SCALER.transform(df_in[VARS])
    X_pca = PCA_MODEL.transform(X_sc)
    preds = KMEANS.predict(X_pca)

    conteo = {"0": 0, "1": 0, "2": 0}
    filas = []
    alertas = 0
    for idx, row in df_in.iterrows():
        cid = int(preds[idx])
        conteo[str(cid)] += 1
        vals = {c: float(row[c]) for c in VARS}
        _, reglas_act, _ = evaluar_habitos(vals)
        alerta = any(r["lhs_str"] == "{Solicita_Respuesta}" and r["rhs_str"] == "{Alto_Error}" for r in reglas_act)
        if alerta:
            alertas += 1
        sid = str(row["student_id"]) if "student_id" in df_in.columns else f"Estudiante_{idx + 1}"
        filas.append({
            "student_id": sid,
            "cluster": cid,
            "perfil": PERFILES[cid]["corto"],
            "prob_fin": round(vals["action_problem_finished"], 1),
            "notfinish_pct": round(vals["notfinish_percent"] * 100, 1),
            "alerta": alerta,
        })

    return jsonify({
        "ok": True,
        "total": len(filas),
        "conteo": conteo,
        "alertas": alertas,
        "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
        "filas": filas,
    })


@app.route("/datos-demo.csv")
def descargar_demo():
    return send_file(DEMO_CSV, as_attachment=True, download_name="datos_demo_estudiantes.csv")


@app.route("/exportar-cluster0")
def exportar_cluster0():
    fmt = request.args.get("format", "csv").lower()
    cols = [
        "student_id", "cluster", "action_problem_finished", "action_correct_response",
        "action_wrong_response", "action_answer_requested", "notfinish_percent", "tasa_acierto", "PC1", "PC2"
    ]
    df_c0 = COHORTE[COHORTE["cluster"] == 0][cols].sort_values(by="notfinish_percent", ascending=False)
    if fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df_c0.to_excel(writer, sheet_name="Seguimiento_Cluster_0", index=False)
            ws = writer.sheets["Seguimiento_Cluster_0"]
            fill = PatternFill(start_color="0F6B60", end_color="0F6B60", fill_type="solid")
            font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            for cell in ws[1]:
                cell.fill = fill
                cell.font = font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            ws.freeze_panes = "A2"
            for i in range(1, ws.max_column + 1):
                ws.column_dimensions[get_column_letter(i)].width = 18
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name="ASSISTments_Seguimiento_Cluster0.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    return Response(
        df_c0.to_csv(index=False),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=ASSISTments_Seguimiento_Cluster0.csv"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5004, debug=False)
