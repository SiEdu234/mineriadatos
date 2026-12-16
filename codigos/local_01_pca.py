"""
local_01_pca.py
Algoritmo 1 (Aprendizaje No Supervisado): Análisis de Componentes Principales (PCA).
Aplica estandarización Z-score sobre las 18 variables conductuales de los 3,000 estudiantes
de ASSISTments, calcula varianza explicada, cargas factoriales y genera gráficas reales IEEE.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "dataset" / "assistments_estudiantes_no_supervisado.csv"
GRAF_DIR = Path(__file__).resolve().parent / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

VARS_PCA = [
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


def main():
    df = pd.read_csv(DATA_CSV)
    X = df[VARS_PCA].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    eigvals = pca.explained_variance_

    tabla_var = pd.DataFrame(
        {
            "Componente": [f"PC{i+1}" for i in range(len(VARS_PCA))],
            "Autovalor": np.round(eigvals, 4),
            "Varianza_Explicada_Pct": np.round(var_ratio * 100, 2),
            "Varianza_Acumulada_Pct": np.round(cum_var * 100, 2),
        }
    )
    tabla_var.to_csv(GRAF_DIR / "tabla_pca_varianza.csv", index=False)

    # Cargas (loadings) de los primeros 4 componentes
    cargas = pd.DataFrame(
        pca.components_[:4].T,
        index=VARS_PCA,
        columns=["PC1", "PC2", "PC3", "PC4"],
    ).round(4)
    cargas.to_csv(GRAF_DIR / "tabla_pca_cargas.csv")

    # Guardar proyección PCA para uso posterior en clustering
    df_scores = pd.DataFrame(X_pca[:, :5], columns=[f"PC{i+1}" for i in range(5)])
    df_scores.insert(0, "student_id", df["student_id"].values)
    df_scores.to_csv(GRAF_DIR / "pca_scores_estudiantes.csv", index=False)

    n_80 = int(np.argmax(cum_var >= 0.80) + 1)
    n_kaiser = int(np.sum(eigvals >= 1.0))
    print("=== RESULTADOS PCA ===")
    print(tabla_var.head(8).to_string(index=False))
    print(f"Componentes con criterio de Kaiser (autovalor >= 1): {n_kaiser} ({cum_var[n_kaiser-1]*100:.2f}%)")
    print(f"Componentes para >= 80% de varianza acumulada: {n_80} ({cum_var[n_80-1]*100:.2f}%)")
    print("\nTop cargas absolutas en PC1:")
    print(cargas["PC1"].reindex(cargas["PC1"].abs().sort_values(ascending=False).index).head(6))
    print("\nTop cargas absolutas en PC2:")
    print(cargas["PC2"].reindex(cargas["PC2"].abs().sort_values(ascending=False).index).head(6))

    # Gráfica 1: Scree plot + Varianza acumulada
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)

    k_show = 10
    xs = np.arange(1, k_show + 1)
    axes[0].bar(xs, var_ratio[:k_show] * 100, color="#2E86AB", alpha=0.85, edgecolor="black", linewidth=0.5, label="Varianza individual (%)")
    axes[0].plot(xs, cum_var[:k_show] * 100, color="#C0392B", marker="o", linewidth=1.8, markersize=5, label="Varianza acumulada (%)")
    axes[0].axhline(80, color="#2C3E50", linestyle="--", linewidth=1.1, label="Umbral 80%")
    for i in range(5):
        if i == 0:
            axes[0].text(xs[i], var_ratio[i] * 50, f"{var_ratio[i]*100:.1f}%", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        else:
            axes[0].text(xs[i], var_ratio[i] * 100 + 2.0, f"{var_ratio[i]*100:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([f"PC{i}" for i in xs], fontsize=8)
    axes[0].set_ylabel("Porcentaje de varianza (%)")
    axes[0].set_xlabel("Componente principal")
    axes[0].set_title("Varianza explicada por componente (Scree Plot)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8, loc="center right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel derecho: Criterio de Kaiser (autovalores)
    axes[1].plot(xs, eigvals[:k_show], color="#1B4965", marker="s", linewidth=1.8, markersize=5)
    axes[1].axhline(1.0, color="#C0392B", linestyle="--", linewidth=1.2, label="Criterio de Kaiser (λ = 1.0)")
    for i in range(5):
        x_off = 0.22 if i == 1 else 0.0
        y_off = 0.35 if i == 0 else 0.32
        axes[1].text(xs[i] + x_off, eigvals[i] + y_off, f"{eigvals[i]:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"PC{i}" for i in xs], fontsize=8)
    axes[1].set_ylim(0, 10.8)
    axes[1].set_ylabel("Autovalor (Varianza)")
    axes[1].set_xlabel("Componente principal")
    axes[1].set_title("Autovalores y criterio de Kaiser", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(GRAF_DIR / "pca_varianza_explicada.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Gráfica 2: Proyección PC1 vs PC2 + Círculo de correlaciones (top 10 variables)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)

    sc = axes[0].scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=df["notfinish_percent"],
        cmap="viridis",
        s=12,
        alpha=0.65,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label("notfinish_percent", fontsize=8)
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.7)
    axes[0].axvline(0, color="gray", linestyle="--", linewidth=0.7)
    axes[0].set_xlabel(f"PC1 ({var_ratio[0]*100:.2f}% varianza)")
    axes[0].set_ylabel(f"PC2 ({var_ratio[1]*100:.2f}% varianza)")
    axes[0].set_title("Proyección de los 3,000 estudiantes en PC1-PC2", fontsize=10, fontweight="bold")
    axes[0].grid(linestyle="--", alpha=0.35)

    # Panel derecho: Cargas factoriales de PC1 y PC2 (barras agrupadas sin solapamiento)
    etiquetas_cortas = {
        "action_problem_started": "prob_started",
        "action_problem_finished": "prob_finished",
        "action_continue_selected": "continue_sel",
        "action_correct_response": "correct_resp",
        "action_wrong_response": "wrong_resp",
        "action_open_response": "open_resp",
        "action_assignment_started": "asig_started",
        "action_assignment_finished": "asig_finished",
        "action_assignment_resumed": "asig_resumed",
        "action_hint_requested": "hint_req",
        "action_explanation_requested": "expl_req",
        "action_answer_requested": "ans_req",
        "available_core_tutoring_hint": "avail_hint",
        "available_core_tutoring_explanation": "avail_expl",
        "available_core_tutoring_answer": "avail_ans",
        "available_core_tutoring_no_tutoring": "avail_no_tut",
        "max_attempts": "max_attempts",
        "notfinish_percent": "notfinish_pct",
    }
    importancia = np.sqrt(pca.components_[0]**2 + pca.components_[1]**2)
    top_idx = np.argsort(importancia)[::-1][:10][::-1]
    y_pos = np.arange(len(top_idx))
    h = 0.36
    axes[1].barh(y_pos + h / 2, pca.components_[0, top_idx], height=h, color="#1B4965", edgecolor="black", linewidth=0.4, label="PC1 (actividad)")
    axes[1].barh(y_pos - h / 2, pca.components_[1, top_idx], height=h, color="#E07A5F", edgecolor="black", linewidth=0.4, label="PC2 (explicación/pistas)")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([etiquetas_cortas[VARS_PCA[i]] for i in top_idx], fontsize=8.5)
    axes[1].set_xlabel("Carga factorial (peso en componente)")
    axes[1].set_title("Cargas factoriales de las 10 variables principales", fontsize=10, fontweight="bold")
    axes[1].set_xlim(-0.28, 0.72)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(GRAF_DIR / "pca_biplot_cargas.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráficas PCA guardadas correctamente.")


if __name__ == "__main__":
    main()
