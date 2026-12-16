"""
local_02_clustering.py
Algoritmo 2 (Aprendizaje No Supervisado): Clustering Jerárquico (Ward) y Particional (K-Means).
Trabaja sobre los 3,000 estudiantes (cumpliendo la regla N <= 10,000 para clustering jerárquico)
proyectados en las componentes principales retenidas por criterio de Kaiser.
Evalúa k = 2..8 mediante Método del Codo (inercia SSE), Silhouette, Davies-Bouldin y Calinski-Harabasz.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "dataset" / "assistments_estudiantes_no_supervisado.csv"
GRAF_DIR = Path(__file__).resolve().parent / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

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


def main():
    df = pd.read_csv(DATA_CSV)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[VARS_MODELO])

    # Usar componentes principales retenidas (4 PCs para reducir colinealidad)
    pca = PCA(n_components=4, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Varianza explicada por 4 PCs para clustering: {pca.explained_variance_ratio_.sum()*100:.2f}%")

    # 1. Evaluación de K-Means para k = 2..8 (Método del codo + métricas internas)
    resultados_k = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        labels = km.fit_predict(X_pca)
        resultados_k.append(
            {
                "k": k,
                "Inercia_SSE": round(float(km.inertia_), 2),
                "Silhouette": round(float(silhouette_score(X_pca, labels)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_pca, labels)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_pca, labels)), 2),
            }
        )
    df_k = pd.DataFrame(resultados_k)
    df_k.to_csv(GRAF_DIR / "tabla_kmeans_evaluacion_k.csv", index=False)
    print("\n=== EVALUACIÓN K-MEANS (k = 2..8) ===")
    print(df_k.to_string(index=False))

    # Selección de k = 3: quiebre principal del codo, mayor Calinski-Harabasz (2,062.80) y consistencia con Ward
    K_OPT = 3
    km_opt = KMeans(n_clusters=K_OPT, init="k-means++", n_init=20, random_state=42)
    labels_km = km_opt.fit_predict(X_pca)

    # 2. Clustering Jerárquico Aglomerativo (Ward, distancia Euclídea) sobre los 3,000 estudiantes
    Z = linkage(X_pca, method="ward", metric="euclidean")
    labels_hc = fcluster(Z, t=K_OPT, criterion="maxclust") - 1

    comp_alg = pd.DataFrame(
        [
            {
                "Algoritmo": f"K-Means (k = {K_OPT})",
                "Silhouette": round(float(silhouette_score(X_pca, labels_km)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_pca, labels_km)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_pca, labels_km)), 2),
                "Tamanios_Clusters": str(pd.Series(labels_km).value_counts().sort_index().to_dict()),
            },
            {
                "Algoritmo": f"Jerárquico Ward (k = {K_OPT})",
                "Silhouette": round(float(silhouette_score(X_pca, labels_hc)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_pca, labels_hc)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_pca, labels_hc)), 2),
                "Tamanios_Clusters": str(pd.Series(labels_hc).value_counts().sort_index().to_dict()),
            },
        ]
    )
    comp_alg.to_csv(GRAF_DIR / "tabla_comparacion_clustering.csv", index=False)
    print("\n=== COMPARACIÓN K-MEANS vs JERÁRQUICO WARD (k = 3) ===")
    print(comp_alg.to_string(index=False))

    # Perfiles de centroides K-Means en variables interpretables
    df_out = df.copy()
    df_out["cluster_kmeans"] = labels_km
    df_out["cluster_ward"] = labels_hc
    df_out.to_csv(GRAF_DIR / "estudiantes_con_clusters.csv", index=False)

    vars_perfil = [
        "action_assignment_started",
        "action_problem_finished",
        "action_correct_response",
        "action_wrong_response",
        "action_hint_requested",
        "action_answer_requested",
        "notfinish_percent",
        "tasa_acierto",
        "tasa_ayuda",
    ]
    perfiles = df_out.groupby("cluster_kmeans")[vars_perfil].mean().round(3)
    perfiles.insert(0, "N_Estudiantes", df_out.groupby("cluster_kmeans").size())
    perfiles.insert(1, "Porcentaje_Pct", (perfiles["N_Estudiantes"] / len(df_out) * 100).round(2))
    perfiles.to_csv(GRAF_DIR / "tabla_perfiles_kmeans.csv")
    print("\n=== PERFILES DE CLÚSTERES K-MEANS ===")
    print(perfiles.to_string())

    # Gráfica 1: Método del codo + Silhouette
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300)

    axes[0].plot(df_k["k"], df_k["Inercia_SSE"], marker="o", color="#1B4965", linewidth=1.8)
    axes[0].axvline(K_OPT, color="#C0392B", linestyle="--", linewidth=1.2, label=f"Codo seleccionado (k = {K_OPT})")
    axes[0].set_title("Método del codo (Inercia / SSE)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Número de clústeres (k)")
    axes[0].set_ylabel("Inercia intraclúster (SSE)")
    axes[0].set_xticks(df_k["k"])
    axes[0].legend(fontsize=8)
    axes[0].grid(linestyle="--", alpha=0.4)

    axes[1].plot(df_k["k"], df_k["Silhouette"], marker="s", color="#2E86AB", linewidth=1.8, label="Índice Silhouette")
    axes[1].axvline(K_OPT, color="#C0392B", linestyle="--", linewidth=1.2, label=f"k = {K_OPT}")
    for _, row in df_k.iterrows():
        if int(row["k"]) == K_OPT:
            axes[1].text(row["k"] + 0.12, row["Silhouette"] + 0.015, f"{row['Silhouette']:.3f}", ha="left", fontsize=8)
        else:
            axes[1].text(row["k"], row["Silhouette"] + 0.015, f"{row['Silhouette']:.3f}", ha="center", fontsize=8)
    axes[1].set_title("Coeficiente de Silhouette por número de clústeres", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Número de clústeres (k)")
    axes[1].set_ylabel("Silhouette promedio")
    axes[1].set_xticks(df_k["k"])
    axes[1].set_ylim(0, max(df_k["Silhouette"]) + 0.08)
    axes[1].legend(fontsize=8)
    axes[1].grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(GRAF_DIR / "clustering_codo_silhouette.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Gráfica 2: Dendrograma jerárquico truncado (30 ramas superiores para legibilidad de N = 3,000)
    fig, ax = plt.subplots(figsize=(11.0, 4.6), dpi=300)
    umbral_corte = (Z[-K_OPT, 2] + Z[-(K_OPT - 1), 2]) / 2.0
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=8.0,
        show_contracted=True,
        color_threshold=umbral_corte,
        ax=ax,
    )
    ax.axhline(umbral_corte, color="#C0392B", linestyle="--", linewidth=1.4, label=f"Corte en k = {K_OPT} (d = {umbral_corte:.1f})")
    ax.set_title("Dendrograma de clustering jerárquico aglomerativo (Ward, N = 3,000)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Subclústeres condensados (tamaño entre paréntesis)")
    ax.set_ylabel("Distancia euclídea (Ward)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(GRAF_DIR / "clustering_dendrograma.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Gráfica 3: Visualización de clústeres K-Means en PC1-PC2 + perfil comparativo normalizado
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=300)
    paleta = ["#1B4965", "#E07A5F", "#2A9D8F", "#8E44AD"]
    for c in range(K_OPT):
        mask = labels_km == c
        axes[0].scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=14,
            alpha=0.65,
            color=paleta[c],
            label=f"Clúster {c} (n = {mask.sum():,})",
        )
    centroides = km_opt.cluster_centers_
    axes[0].scatter(centroides[:, 0], centroides[:, 1], s=140, marker="X", color="black", edgecolors="white", linewidth=1.0, label="Centroides")
    axes[0].set_title(f"Segmentación K-Means (k = {K_OPT}) en plano PC1-PC2", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)
    axes[0].grid(linestyle="--", alpha=0.35)

    # Perfil normalizado (0 a 1) de 6 indicadores clave por clúster
    ind_plot = [
        "action_problem_finished",
        "action_correct_response",
        "action_wrong_response",
        "action_hint_requested",
        "action_answer_requested",
        "notfinish_percent",
    ]
    etq_ind = ["Prob.\nFin.", "Resp.\nCorr.", "Resp.\nInc.", "Pistas\nPed.", "Resp.\nPed.", "Sin\nFin. %"]
    mat_perf = perfiles[ind_plot].copy()
    mat_norm = mat_perf / mat_perf.max(axis=0).replace(0, 1)
    x_pos = np.arange(len(ind_plot))
    width = 0.25
    for c in range(K_OPT):
        axes[1].bar(
            x_pos + (c - 1) * width,
            mat_norm.loc[c].values,
            width=width,
            color=paleta[c],
            edgecolor="black",
            linewidth=0.5,
            label=f"Clúster {c}",
        )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(etq_ind, fontsize=8)
    axes[1].set_ylabel("Intensidad relativa respecto al máximo")
    axes[1].set_title("Perfil conductual relativo por clúster (K-Means)", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 1.22)
    axes[1].legend(fontsize=8, loc="upper center", ncol=3, frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(GRAF_DIR / "clustering_perfiles_kmeans.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráficas de clustering guardadas correctamente.")


if __name__ == "__main__":
    main()
