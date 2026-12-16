"""
local_03_apriori.py
Algoritmo 3 (Aprendizaje No Supervisado): Reglas de Asociación (Algoritmo Apriori).
Transforma el comportamiento de los 3,000 estudiantes en transacciones discretas de acciones pedagógicas,
ejecuta Apriori exacto (sin dependencias externas), calcula Soporte, Confianza, Lift, Leverage y Convicción,
poda reglas redundantes (criterio X' subset X con mismo consecuente Y y soporte mayor o igual) y genera gráficas reales.
"""

from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "dataset" / "assistments_estudiantes_no_supervisado.csv"
GRAF_DIR = Path(__file__).resolve().parent / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)


def construir_transacciones(df: pd.DataFrame) -> pd.DataFrame:
    """Discretiza indicadores conductuales en ítems binarios interpretables por estudiante."""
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


def apriori_exacto(trans_df: pd.DataFrame, min_support: float = 0.10, max_len: int = 3):
    n = len(trans_df)
    items = list(trans_df.columns)
    mat = trans_df.to_numpy(dtype=np.bool_)
    col_idx = {it: i for i, it in enumerate(items)}

    freq_itemsets = {}
    # Nivel 1
    actuales = []
    for it in items:
        sup = float(mat[:, col_idx[it]].mean())
        if sup >= min_support:
            fs = frozenset([it])
            freq_itemsets[fs] = (sup, int(mat[:, col_idx[it]].sum()))
            actuales.append(fs)

    # Niveles 2..max_len
    for k in range(2, max_len + 1):
        candidatos = set()
        for i in range(len(actuales)):
            for j in range(i + 1, len(actuales)):
                union = actuales[i] | actuales[j]
                if len(union) == k:
                    # Poda Apriori: todos los subconjuntos (k-1) deben ser frecuentes
                    if all(frozenset(sub) in freq_itemsets for sub in combinations(union, k - 1)):
                        candidatos.add(union)
        nuevos = []
        for cand in sorted(candidatos, key=lambda s: sorted(s)):
            idxs = [col_idx[it] for it in cand]
            mask = np.all(mat[:, idxs], axis=1)
            cnt = int(mask.sum())
            sup = cnt / n
            if sup >= min_support:
                freq_itemsets[cand] = (sup, cnt)
                nuevos.append(cand)
        if not nuevos:
            break
        actuales = nuevos

    return freq_itemsets


def generar_reglas(freq_itemsets: dict, min_confidence: float = 0.60, min_lift: float = 1.15):
    reglas = []
    for itemset, (sup_xy, cnt_xy) in freq_itemsets.items():
        if len(itemset) < 2:
            continue
        # Reglas con consecuente de 1 ítem (estándar interpretable)
        for rhs_item in itemset:
            rhs = frozenset([rhs_item])
            lhs = itemset - rhs
            sup_x = freq_itemsets[lhs][0]
            sup_y = freq_itemsets[rhs][0]
            conf = sup_xy / sup_x
            lift = conf / sup_y
            leverage = sup_xy - (sup_x * sup_y)
            conviction = np.inf if conf >= 1.0 else (1.0 - sup_y) / (1.0 - conf)
            if conf >= min_confidence and lift >= min_lift:
                reglas.append(
                    {
                        "lhs_set": lhs,
                        "rhs_set": rhs,
                        "Antecedente_LHS": "{" + ", ".join(sorted(lhs)) + "}",
                        "Consecuente_RHS": "{" + rhs_item + "}",
                        "Soporte": round(sup_xy, 4),
                        "Confianza": round(conf, 4),
                        "Lift": round(lift, 4),
                        "Leverage": round(leverage, 4),
                        "Conviccion": round(float(conviction), 4) if np.isfinite(conviction) else 999.0,
                        "Conteo": cnt_xy,
                    }
                )
    return pd.DataFrame(reglas)


def podar_reglas_redundantes(df_reglas: pd.DataFrame) -> pd.DataFrame:
    """
    Una regla X => Y es redundante si existe X' subconjunto propio de X
    tal que X' => Y está en el conjunto de reglas con soporte estrictamente mayor.
    """
    if df_reglas.empty:
        return df_reglas
    mantener = []
    registros = df_reglas.to_dict("records")
    for i, r in enumerate(registros):
        es_redundante = False
        for j, r2 in enumerate(registros):
            if i == j:
                continue
            if r["rhs_set"] == r2["rhs_set"] and r2["lhs_set"] < r["lhs_set"]:
                if r2["Soporte"] > r["Soporte"]:
                    es_redundante = True
                    break
        if not es_redundante:
            mantener.append(i)
    return df_reglas.iloc[mantener].reset_index(drop=True)


def main():
    df = pd.read_csv(DATA_CSV)
    trans_df = construir_transacciones(df)

    # Frecuencias individuales
    freq_items = (trans_df.mean() * 100).round(2).sort_values(ascending=False)
    print("=== FRECUENCIA DE ÍTEMS CONDUCTUALES (% de 3,000 estudiantes) ===")
    print(freq_items.to_string())

    freq_itemsets = apriori_exacto(trans_df, min_support=0.10, max_len=3)
    df_reglas = generar_reglas(freq_itemsets, min_confidence=0.60, min_lift=1.15)
    df_podadas = podar_reglas_redundantes(df_reglas)
    df_podadas = df_podadas.sort_values(by=["Lift", "Confianza", "Soporte"], ascending=False).reset_index(drop=True)

    cols_export = ["Antecedente_LHS", "Consecuente_RHS", "Soporte", "Confianza", "Lift", "Leverage", "Conviccion", "Conteo"]
    df_podadas[cols_export].to_csv(GRAF_DIR / "tabla_apriori_reglas_podadas.csv", index=False)

    print(f"\nItemsets frecuentes encontrados (soporte >= 0.10): {len(freq_itemsets)}")
    print(f"Reglas generadas (conf >= 0.60, lift >= 1.15): {len(df_reglas)}")
    print(f"Reglas tras poda de redundancias: {len(df_podadas)}")
    print("\n=== TOP 12 REGLAS DE ASOCIACIÓN (PODADAS) ===")
    print(df_podadas[cols_export].head(12).to_string(index=False))

    # Gráfica 1: Soporte vs Confianza coloreado por Lift + Top 8 reglas por Lift
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=300)

    sc = axes[0].scatter(
        df_podadas["Soporte"],
        df_podadas["Confianza"],
        c=df_podadas["Lift"],
        s=df_podadas["Conteo"] * 0.25 + 35,
        cmap="YlOrRd",
        edgecolors="black",
        linewidth=0.6,
        alpha=0.9,
    )
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label("Lift", fontsize=8.5)
    axes[0].set_title("Reglas de asociación podadas: Soporte vs. Confianza", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Soporte")
    axes[0].set_ylabel("Confianza")
    axes[0].grid(linestyle="--", alpha=0.4)

    top8 = df_podadas.head(8).iloc[::-1]
    etq = [f"{r['Antecedente_LHS']}\n=> {r['Consecuente_RHS']}" for _, r in top8.iterrows()]
    bars = axes[1].barh(etq, top8["Lift"], color="#1B4965", edgecolor="black", linewidth=0.5)
    axes[1].axvline(1.0, color="#C0392B", linestyle="--", linewidth=1.1, label="Independencia (Lift = 1)")
    for bar, val in zip(bars, top8["Lift"]):
        axes[1].text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    axes[1].set_xlabel("Lift")
    axes[1].set_title("Top 8 reglas no redundantes por Lift", fontsize=10, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=7.5)
    axes[1].set_xlim(0, max(top8["Lift"]) + 0.50)
    axes[1].set_ylim(-1.25, len(top8) - 0.35)
    axes[1].legend(fontsize=8, loc="lower right", frameon=True)
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(GRAF_DIR / "apriori_reglas_soporte_confianza.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Gráfica 2: Grafo dirigido de las 10 reglas principales sin solapamiento entre pares simétricos
    top10 = df_podadas.head(10).reset_index(drop=True)
    nodos_items = sorted(set().union(*top10["lhs_set"], *top10["rhs_set"]))
    fig, ax = plt.subplots(figsize=(11.0, 5.8), dpi=300)

    n_it = len(nodos_items)
    ang_it = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n_it, endpoint=False)
    pos_it = {it: (2.7 * np.cos(a), 2.2 * np.sin(a)) for it, a in zip(nodos_items, ang_it)}

    cmap = plt.cm.Reds
    c_min, c_max = top10["Confianza"].min(), top10["Confianza"].max()

    # Contar ocurrencias por par no dirigido para separar reglas simétricas perpendicularmente
    par_vistos = {}
    for idx, row in top10.iterrows():
        u = next(iter(row["lhs_set"]))
        v = next(iter(row["rhs_set"]))
        clave = tuple(sorted([u, v]))
        orden = par_vistos.get(clave, 0)
        par_vistos[clave] = orden + 1

        x0, y0 = pos_it[u]
        x1, y1 = pos_it[v]
        # Usar orientación canónica del par (clave[0] -> clave[1]) para separar en lados opuestos
        cx0, cy0 = pos_it[clave[0]]
        cx1, cy1 = pos_it[clave[1]]
        mx, my = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
        cdx, cdy = cx1 - cx0, cy1 - cy0
        dist = np.hypot(cdx, cdy) + 1e-6
        px, py = -cdy / dist, cdx / dist
        signo = 1.0 if orden == 0 else -1.0
        rx = mx + px * (0.38 * signo)
        ry = my + py * (0.38 * signo)

        ax.annotate("", xy=(rx, ry), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=1.0, shrinkA=18, shrinkB=12))
        ax.annotate("", xy=(x1, y1), xytext=(rx, ry), arrowprops=dict(arrowstyle="->", color="#1B4965", lw=1.3, shrinkA=12, shrinkB=18))

        norm_c = 0.35 + 0.65 * ((row["Confianza"] - c_min) / (c_max - c_min + 1e-6))
        tam = 220 + row["Soporte"] * 1200
        ax.scatter(rx, ry, s=tam, color=cmap(norm_c), edgecolors="black", linewidth=0.8, zorder=4)
        ax.text(rx, ry, f"R{idx+1}", fontsize=7.5, ha="center", va="center", color="white" if norm_c > 0.65 else "black", fontweight="bold", zorder=5)

    for it, (x, y) in pos_it.items():
        ax.scatter(x, y, s=540, color="#2A9D8F", edgecolors="#1B4965", linewidth=1.2, zorder=5)
        y_lbl = y + 0.36 if y >= 0 else y - 0.36
        ax.text(x, y_lbl, it.replace("_", " "), fontsize=8.5, ha="center", va="center", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.95), zorder=6)

    ax.set_xlim(-3.7, 3.7)
    ax.set_ylim(-3.0, 3.0)
    ax.axis("off")
    ax.set_title("Grafo dirigido de las 10 reglas principales (tamaño = soporte, color = confianza)", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(GRAF_DIR / "apriori_grafo_reglas.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráficas Apriori guardadas correctamente.")


if __name__ == "__main__":
    main()
