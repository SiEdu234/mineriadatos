"""
local_00_preparar_datos.py
Fase 2 CRISP-ML(Q): Ingeniería de Datos para Aprendizaje No Supervisado (ASSISTments - EDM Cup 2023).
Lee el dataset preprocesado del primer ciclo (archivo crudo para este proyecto),
limpia valores centinela (-1), descarta la variable objetivo 'score' (enfoque no supervisado),
agrega a nivel de estudiante (3,000 observaciones <= 10,000 para clustering jerárquico),
exporta CSV limpio y copia Excel con formato visualizable, y genera gráfica de preparación.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"
GRAF_DIR = Path(__file__).resolve().parent / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_DIR / "assistments_rf_dataset.csv"
OUT_CSV = DATA_DIR / "assistments_estudiantes_no_supervisado.csv"
OUT_XLSX = DATA_DIR / "assistments_visualizacion.xlsx"

VARIABLES_CONDUCTUALES = [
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

DICCIONARIO = [
    ("student_id", "Identificador", "Identificador único del estudiante (unidad de análisis, N = 3,000)."),
    ("n_pruebas_unidad", "Auxiliar", "Cantidad de pruebas de unidad distintas registradas por estudiante."),
    ("n_registros_crudos", "Auxiliar", "Cantidad de filas de ítems de examen agregadas por estudiante."),
    ("action_assignment_started", "Numérica (PCA / Clustering)", "Promedio de tareas iniciadas por unidad."),
    ("action_assignment_finished", "Numérica (PCA / Clustering)", "Promedio de tareas completadas por unidad."),
    ("action_assignment_resumed", "Numérica (PCA / Clustering)", "Promedio de tareas reanudadas tras pausa."),
    ("action_problem_started", "Numérica (PCA / Clustering)", "Promedio de problemas iniciados."),
    ("action_problem_finished", "Numérica (PCA / Clustering)", "Promedio de problemas finalizados."),
    ("action_correct_response", "Numérica (PCA / Clustering)", "Promedio de respuestas correctas emitidas."),
    ("action_wrong_response", "Numérica (PCA / Clustering)", "Promedio de respuestas incorrectas emitidas."),
    ("action_open_response", "Numérica (PCA / Clustering)", "Promedio de respuestas abiertas registradas."),
    ("action_continue_selected", "Numérica (PCA / Clustering)", "Promedio de selecciones del botón continuar."),
    ("action_hint_requested", "Numérica (PCA / Clustering)", "Promedio de pistas solicitadas al tutor."),
    ("action_explanation_requested", "Numérica (PCA / Clustering)", "Promedio de explicaciones solicitadas."),
    ("action_answer_requested", "Numérica (PCA / Clustering)", "Promedio de solicitudes directas de respuesta."),
    ("available_core_tutoring_hint", "Numérica (PCA / Clustering)", "Disponibilidad promedio de pistas en los problemas."),
    ("available_core_tutoring_explanation", "Numérica (PCA / Clustering)", "Disponibilidad promedio de explicaciones."),
    ("available_core_tutoring_answer", "Numérica (PCA / Clustering)", "Disponibilidad promedio de respuesta guiada."),
    ("available_core_tutoring_no_tutoring", "Numérica (PCA / Clustering)", "Problemas sin soporte de tutoría disponibles."),
    ("max_attempts", "Numérica (PCA / Clustering)", "Intentos máximos permitidos (valores centinela -1 imputados con mediana)."),
    ("notfinish_percent", "Numérica (PCA / Clustering)", "Proporción promedio de tareas inconclusas (0 a 1)."),
    ("tasa_acierto", "Derivada (Clustering / Apriori)", "Proporción de respuestas correctas sobre el total de respuestas cerradas."),
    ("tasa_ayuda", "Derivada (Clustering / Apriori)", "Solicitudes de ayuda (pista, explicación, respuesta) por problema iniciado."),
    ("tasa_finalizacion_tareas", "Derivada (Clustering / Apriori)", "Razón de tareas finalizadas sobre tareas iniciadas (acotada a [0, 1])."),
]


def formatear_hoja_excel(ws, max_col_width=32):
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        lengths = [len(str(ws.cell(row=r, column=col_idx).value or "")) for r in range(1, min(ws.max_row, 80) + 1)]
        ws.column_dimensions[col_letter].width = min(max(lengths, default=10) + 3, max_col_width)


def main():
    print(f"Leyendo archivo crudo: {RAW_CSV}")
    cols_necesarias = ["student_id", "unit_test_assignment_log_id", "problem_id", "score"] + VARIABLES_CONDUCTUALES
    df_raw = pd.read_csv(RAW_CSV, usecols=cols_necesarias)
    n_filas_crudas = len(df_raw)
    n_cols_crudas = len(pd.read_csv(RAW_CSV, nrows=1).columns)
    n_duplicados = int(df_raw.duplicated().sum())
    n_centinela_max = int((df_raw["max_attempts"] < 0).sum())
    n_nulos_raw = int(df_raw[VARIABLES_CONDUCTUALES].isna().sum().sum())

    print(f"Dimensiones crudas totales: {n_filas_crudas:,} filas x {n_cols_crudas} columnas")
    print(f"Duplicados exactos (en subconjunto seleccionado): {n_duplicados}")
    print(f"Nulos en variables conductuales: {n_nulos_raw}")
    print(f"Valores centinela (-1) en max_attempts: {n_centinela_max}")

    # Limpieza: reemplazar centinela -1 en max_attempts por mediana válida
    df_clean = df_raw.drop(columns=["score"]).copy()
    mediana_max_att = df_clean.loc[df_clean["max_attempts"] >= 0, "max_attempts"].median()
    df_clean.loc[df_clean["max_attempts"] < 0, "max_attempts"] = mediana_max_att

    # Agregación a nivel de unidad de examen primero, luego a nivel de estudiante
    # (cada fila de assistments_rf_dataset repite las métricas de la prueba de unidad para cada problem_id)
    df_unidad = (
        df_clean.groupby(["student_id", "unit_test_assignment_log_id"], as_index=False)[VARIABLES_CONDUCTUALES]
        .mean()
    )
    conteos = (
        df_clean.groupby("student_id", as_index=False)
        .agg(
            n_pruebas_unidad=("unit_test_assignment_log_id", "nunique"),
            n_registros_crudos=("problem_id", "count"),
        )
    )
    df_est = df_unidad.groupby("student_id", as_index=False)[VARIABLES_CONDUCTUALES].mean()
    df_est = conteos.merge(df_est, on="student_id", how="inner")

    # Variables derivadas conductuales (sin usar score)
    denom_resp = df_est["action_correct_response"] + df_est["action_wrong_response"]
    df_est["tasa_acierto"] = np.where(denom_resp > 0, df_est["action_correct_response"] / denom_resp, 0.0)
    ayudas_totales = (
        df_est["action_hint_requested"]
        + df_est["action_explanation_requested"]
        + df_est["action_answer_requested"]
    )
    df_est["tasa_ayuda"] = np.where(
        df_est["action_problem_started"] > 0,
        ayudas_totales / df_est["action_problem_started"],
        0.0,
    )
    df_est["tasa_finalizacion_tareas"] = np.where(
        df_est["action_assignment_started"] > 0,
        np.clip(df_est["action_assignment_finished"] / df_est["action_assignment_started"], 0.0, 1.0),
        0.0,
    )

    # Redondeo limpio para legibilidad
    num_cols = [c for c in df_est.columns if c not in ["student_id", "n_pruebas_unidad", "n_registros_crudos"]]
    df_est[num_cols] = df_est[num_cols].round(4)

    # Guardar CSV limpio para algoritmos no supervisados
    df_est.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"Dataset agregado guardado en: {OUT_CSV} ({len(df_est):,} estudiantes x {df_est.shape[1]} columnas)")

    # Guardar copia Excel visualizable (3 hojas)
    df_muestra_cruda = df_raw.head(1000).copy()
    df_dicc = pd.DataFrame(DICCIONARIO, columns=["Variable", "Tipo / Rol", "Descripción"])
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_est.to_excel(writer, sheet_name="Estudiantes_NoSupervisado", index=False)
        df_muestra_cruda.to_excel(writer, sheet_name="Crudo_Muestra_1000", index=False)
        df_dicc.to_excel(writer, sheet_name="Diccionario_Variables", index=False)
        for sheet_name in writer.sheets:
            formatear_hoja_excel(writer.sheets[sheet_name])
    print(f"Copia Excel visualizable guardada en: {OUT_XLSX}")

    # Guardar resumen de auditoría de preparación
    resumen = pd.DataFrame(
        [
            ("Registros crudos iniciales (assistments_rf_dataset.csv)", n_filas_crudas),
            ("Columnas crudas iniciales", n_cols_crudas),
            ("Valores centinela (-1) imputados en max_attempts", n_centinela_max),
            ("Pruebas de unidad únicas agregadas", len(df_unidad)),
            ("Estudiantes únicos finales (dataset no supervisado)", len(df_est)),
            ("Variables numéricas conductuales seleccionadas", len(VARIABLES_CONDUCTUALES)),
            ("Variables derivadas conductuales creadas", 3),
            ("Valores nulos en dataset final", int(df_est.isna().sum().sum())),
        ],
        columns=["Métrica", "Valor"],
    )
    resumen.to_csv(GRAF_DIR / "tabla_preparacion_datos.csv", index=False)
    print("\nResumen de preparación:")
    print(resumen.to_string(index=False))

    # Gráfica real: distribución de variables clave y reducción de registros
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)

    # Panel A: Volumen de registros por etapa
    etapas = ["Crudo\n(ítems)", "Pruebas de\nunidad", "Estudiantes\núnicos"]
    valores = [n_filas_crudas, len(df_unidad), len(df_est)]
    colores = ["#4A6FA5", "#2E86AB", "#1B4965"]
    bars = axes[0].bar(etapas, valores, color=colores, width=0.55, edgecolor="black", linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1800, 140000)
    axes[0].set_title("Reducción por agregación (escala log)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Número de registros")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, valores):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Distribución de tasa de acierto
    sns.histplot(df_est["tasa_acierto"], bins=30, kde=True, color="#2E86AB", edgecolor="white", ax=axes[1])
    axes[1].axvline(df_est["tasa_acierto"].median(), color="#C0392B", linestyle="--", linewidth=1.4, label=f"Mediana = {df_est['tasa_acierto'].median():.2f}")
    axes[1].set_title("Distribución de tasa de acierto (N = 3,000)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Tasa de acierto conductual")
    axes[1].set_ylabel("Frecuencia de estudiantes")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Distribución de porcentaje inconcluso
    sns.histplot(df_est["notfinish_percent"], bins=25, kde=False, color="#5C80BC", edgecolor="white", ax=axes[2])
    axes[2].axvline(df_est["notfinish_percent"].mean(), color="#C0392B", linestyle="--", linewidth=1.4, label=f"Media = {df_est['notfinish_percent'].mean():.2f}")
    axes[2].set_title("Porcentaje de tareas sin finalizar", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("notfinish_percent")
    axes[2].set_ylabel("Frecuencia de estudiantes")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_img = GRAF_DIR / "diagrama_preparacion_datos.png"
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gráfica guardada en: {out_img}")


if __name__ == "__main__":
    main()
