"""
entrenar_artefacto.py
Serializa el pipeline real de ASSISTments (StandardScaler -> PCA(4) -> KMeans(3) + Apriori)
y genera 3 perfiles base reales y el CSV de ejemplo para carga por lotes.
"""

from itertools import combinations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR.parent / "dataset" / "assistments_estudiantes_no_supervisado.csv"
OUT_JOBLIB = BASE_DIR / "assistments_modelos_dashboard.joblib"
OUT_DEMO_CSV = BASE_DIR / "datos_demo_estudiantes.csv"

SEED = 42
K_OPT = 3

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

PERFILES = {
    0: {
        "titulo": "Clúster 0: Baja participación y mayor abandono",
        "corto": "Baja participación",
        "color": "#b46319",
        "accion": "Prioridad alta: conviene dar seguimiento temprano, recordar tareas pendientes y revisar posibles bloqueos de avance.",
    },
    1: {
        "titulo": "Clúster 1: Práctica equilibrada y buen acierto",
        "corto": "Práctica equilibrada",
        "color": "#0f6b60",
        "accion": "Prioridad baja: mantiene ritmo constante y la tasa de acierto más alta del cohorte (70.8%).",
    },
    2: {
        "titulo": "Clúster 2: Práctica intensiva con uso alto de ayudas",
        "corto": "Práctica intensiva",
        "color": "#275d7d",
        "accion": "Prioridad media: completa casi todas las tareas, pero conviene vigilar la dependencia de respuestas directas del tutor.",
    },
}

TRADUCCION_ITEMS = {
    "Alta_Actividad": "mantiene una actividad alta de resolución",
    "Baja_Actividad": "registra poca actividad práctica",
    "Usa_Pistas": "recurre a pistas del tutor",
    "Usa_Explicacion": "consulta explicaciones paso a paso",
    "Solicita_Respuesta": "solicita con frecuencia la respuesta directa al tutor",
    "Alto_Error": "acumula un volumen alto de respuestas incorrectas",
    "Alto_Acierto": "sostiene una tasa de acierto alta",
    "Bajo_Acierto": "presenta una tasa de acierto baja",
    "Reanuda_Tareas": "pausa y reanuda tareas con frecuencia",
    "Alto_Abandono": "deja 25% o más de tareas sin finalizar",
    "Completa_Tareas": "termina todas las tareas iniciadas",
    "Usa_Resp_Abierta": "trabaja con frecuencia en preguntas de respuesta abierta",
}


def calcular_apriori(df: pd.DataFrame):
    umbrales = {
        "q66_prob_started": float(df["action_problem_started"].quantile(0.66)),
        "q33_prob_started": float(df["action_problem_started"].quantile(0.33)),
        "q66_answer_req": float(df["action_answer_requested"].quantile(0.66)),
        "q66_wrong_resp": float(df["action_wrong_response"].quantile(0.66)),
        "q66_tasa_acierto": float(df["tasa_acierto"].quantile(0.66)),
        "q33_tasa_acierto": float(df["tasa_acierto"].quantile(0.33)),
        "q66_asig_resumed": float(df["action_assignment_resumed"].quantile(0.66)),
        "q66_open_resp": float(df["action_open_response"].quantile(0.66)),
    }
    trans = pd.DataFrame(
        {
            "Alta_Actividad": df["action_problem_started"] >= umbrales["q66_prob_started"],
            "Baja_Actividad": df["action_problem_started"] <= umbrales["q33_prob_started"],
            "Usa_Pistas": df["action_hint_requested"] > 0,
            "Usa_Explicacion": df["action_explanation_requested"] > 0,
            "Solicita_Respuesta": df["action_answer_requested"] >= umbrales["q66_answer_req"],
            "Alto_Error": df["action_wrong_response"] >= umbrales["q66_wrong_resp"],
            "Alto_Acierto": df["tasa_acierto"] >= umbrales["q66_tasa_acierto"],
            "Bajo_Acierto": df["tasa_acierto"] <= umbrales["q33_tasa_acierto"],
            "Reanuda_Tareas": df["action_assignment_resumed"] >= umbrales["q66_asig_resumed"],
            "Alto_Abandono": df["notfinish_percent"] >= 0.25,
            "Completa_Tareas": df["notfinish_percent"] == 0.0,
            "Usa_Resp_Abierta": df["action_open_response"] >= umbrales["q66_open_resp"],
        },
        index=df.index,
    ).astype(bool)

    n = len(trans)
    items = list(trans.columns)
    mat = trans.to_numpy(dtype=np.bool_)
    col_idx = {it: i for i, it in enumerate(items)}
    freq, actuales = {}, []
    for it in items:
        cnt = int(mat[:, col_idx[it]].sum())
        if cnt / n >= 0.10:
            fs = frozenset([it])
            freq[fs] = (cnt / n, cnt)
            actuales.append(fs)
    for k in range(2, 4):
        cands = {actuales[i] | actuales[j] for i in range(len(actuales)) for j in range(i + 1, len(actuales)) if len(actuales[i] | actuales[j]) == k}
        nuevos = []
        for cand in cands:
            if all(frozenset(sub) in freq for sub in combinations(cand, k - 1)):
                cnt = int(np.all(mat[:, [col_idx[it] for it in cand]], axis=1).sum())
                if cnt / n >= 0.10:
                    freq[cand] = (cnt / n, cnt)
                    nuevos.append(cand)
        if not nuevos:
            break
        actuales = nuevos

    reglas = []
    for itemset, (sup_xy, cnt_xy) in freq.items():
        if len(itemset) < 2:
            continue
        for rhs_it in itemset:
            rhs = frozenset([rhs_it])
            lhs = itemset - rhs
            sup_x, sup_y = freq[lhs][0], freq[rhs][0]
            conf = sup_xy / sup_x
            lift = conf / sup_y
            if conf >= 0.60 and lift >= 1.15:
                lev = sup_xy - sup_x * sup_y
                conv = 999.0 if conf >= 1.0 else (1.0 - sup_y) / (1.0 - conf)
                lhs_list = sorted(lhs)
                frase_lhs = " y ".join(TRADUCCION_ITEMS[x] for x in lhs_list)
                frase_rhs = TRADUCCION_ITEMS[rhs_it]
                categoria = "alerta" if ("Alto_Error" in itemset or "Solicita_Respuesta" in itemset) else "actividad"
                reglas.append(
                    {
                        "lhs": lhs_list,
                        "rhs": [rhs_it],
                        "lhs_str": "{" + ", ".join(lhs_list) + "}",
                        "rhs_str": "{" + rhs_it + "}",
                        "explicacion": f"Cuando un estudiante {frase_lhs}, en {conf * 100:.1f}% de los casos también {frase_rhs}.",
                        "categoria": categoria,
                        "soporte": round(float(sup_xy), 4),
                        "confianza": round(float(conf), 4),
                        "lift": round(float(lift), 4),
                        "leverage": round(float(lev), 4),
                        "conviccion": round(float(conv), 4),
                        "conteo": int(cnt_xy),
                    }
                )

    podadas = [
        r for i, r in enumerate(reglas)
        if not any(
            set(r2["rhs"]) == set(r["rhs"]) and set(r2["lhs"]) < set(r["lhs"]) and r2["soporte"] > r["soporte"]
            for j, r2 in enumerate(reglas)
            if i != j
        )
    ]
    podadas.sort(key=lambda x: (x["lift"], x["confianza"], x["soporte"]), reverse=True)
    return podadas, umbrales, len(reglas)


def main():
    df = pd.read_csv(DATA_CSV)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[VARS_MODELO])
    pca = PCA(n_components=4, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=K_OPT, init="k-means++", n_init=20, random_state=SEED)
    labels = kmeans.fit_predict(X_pca)

    cohorte = df.copy()
    cohorte["PC1"] = np.round(X_pca[:, 0], 4)
    cohorte["PC2"] = np.round(X_pca[:, 1], 4)
    cohorte["cluster"] = labels.astype(int)

    # Clustering jerárquico Ward real para métricas de referencia (sin valores fijos)
    Z_ward = linkage(X_pca, method="ward", metric="euclidean")
    labels_ward = fcluster(Z_ward, t=K_OPT, criterion="maxclust") - 1
    altura_corte_ward = float((Z_ward[-K_OPT, 2] + Z_ward[-(K_OPT - 1), 2]) / 2.0)

    reglas, umbrales, n_reglas_candidatas = calcular_apriori(df)

    # 3 perfiles base (medianas reales de cada clúster) para el simulador simplificado de 4 controles
    perfiles_base = {}
    centroides_resumen = []
    for cid in range(K_OPT):
        sub = cohorte[cohorte["cluster"] == cid]
        perfiles_base[str(cid)] = {v: round(float(sub[v].median()), 3) for v in VARS_MODELO}
        centroides_resumen.append(
            {
                "cluster": cid,
                "nombre": PERFILES[cid]["corto"],
                "color": PERFILES[cid]["color"],
                "n": int(len(sub)),
                "pct": round(float(len(sub) / len(cohorte) * 100), 2),
                "prob_fin": round(float(sub["action_problem_finished"].mean()), 2),
                "resp_corr": round(float(sub["action_correct_response"].mean()), 2),
                "resp_inc": round(float(sub["action_wrong_response"].mean()), 2),
                "resp_ped": round(float(sub["action_answer_requested"].mean()), 2),
                "notfinish_pct": round(float(sub["notfinish_percent"].mean() * 100), 1),
                "tasa_acierto_pct": round(float(sub["tasa_acierto"].mean() * 100), 1),
            }
        )

    promedio_cohorte = {
        "n": int(len(cohorte)),
        "prob_fin": round(float(cohorte["action_problem_finished"].mean()), 2),
        "resp_corr": round(float(cohorte["action_correct_response"].mean()), 2),
        "resp_inc": round(float(cohorte["action_wrong_response"].mean()), 2),
        "resp_ped": round(float(cohorte["action_answer_requested"].mean()), 2),
        "notfinish_pct": round(float(cohorte["notfinish_percent"].mean() * 100), 1),
        "tasa_acierto_pct": round(float(cohorte["tasa_acierto"].mean() * 100), 1),
    }

    artefacto = {
        "vars_modelo": VARS_MODELO,
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "perfiles": PERFILES,
        "perfiles_base": perfiles_base,
        "centroides_resumen": centroides_resumen,
        "promedio_cohorte": promedio_cohorte,
        "reglas": reglas,
        "umbrales": umbrales,
        "traduccion_items": TRADUCCION_ITEMS,
        "cohorte": cohorte,
        "metricas": {
            "n_estudiantes": int(len(cohorte)),
            "varianza_4_pcs": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
            "silhouette_kmeans": round(float(silhouette_score(X_pca, labels)), 4),
            "silhouette_ward": round(float(silhouette_score(X_pca, labels_ward)), 4),
            "altura_corte_ward": round(altura_corte_ward, 1),
            "davies_bouldin": round(float(davies_bouldin_score(X_pca, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_pca, labels)), 2),
            "n_reglas": len(reglas),
            "n_reglas_candidatas": int(n_reglas_candidatas),
            "n_reglas_descartadas": int(n_reglas_candidatas - len(reglas)),
            "lift_max": round(float(reglas[0]["lift"]), 2) if reglas else 0.0,
        },
    }
    joblib.dump(artefacto, OUT_JOBLIB, compress=3)

    muestras = [cohorte[cohorte["cluster"] == c].sample(4, random_state=SEED) for c in range(K_OPT)]
    df_demo = pd.concat(muestras, ignore_index=True)[["student_id"] + VARS_MODELO]
    df_demo.to_csv(OUT_DEMO_CSV, index=False, encoding="utf-8")
    print(f"Artefacto listo: {OUT_JOBLIB.name} ({OUT_JOBLIB.stat().st_size / 1024:.1f} KB) | Demo CSV: {len(df_demo)} filas")


if __name__ == "__main__":
    main()
