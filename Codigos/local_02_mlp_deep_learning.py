# =============================================================================
# EJECUCIÓN LOCAL 2: PERCEPTRÓN MULTICAPA - MLP (DEEP LEARNING)
# + Consolidación comparativa RL vs. MLP y exportación para Dashboard (.joblib)
# Dataset: EduRABSA_SA (entrada: text | salida: output -> 0, 1, 2 sin usar -1)
# =============================================================================
import copy
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize

SEED = 42
CLASES = ["negative", "neutral", "positive"]
MAPA_ETIQUETAS = {"negative": 0, "neutral": 1, "positive": 2}
ID_A_ETIQUETA = {0: "negative", 1: "neutral", 2: "positive"}
IDS_CLASES = [0, 1, 2]

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "Dataset" / "csv"
GRAFICAS_DIR = SCRIPT_DIR / "graficas"
GRAFICAS_DIR.mkdir(parents=True, exist_ok=True)
DASHBOARD_DIR = SCRIPT_DIR.parent / "Dashboard"

# 1. Recopilación de datos (crudos)
train_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_train.csv")
test_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_test.csv")


# 2. Limpieza y selección explícita de variables (entrada: text, salida: output)
def limpiar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-z\s']", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preparar_datos(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["text", "output"]].copy()
    out["output"] = out["output"].astype(str).str.strip().str.lower()
    out = out[out["output"].isin(MAPA_ETIQUETAS)].copy()
    out["text_clean"] = out["text"].fillna("").apply(limpiar_texto)
    out = out[out["text_clean"].str.len() > 0].reset_index(drop=True)
    # Codificación numérica explícita sin -1: negative=0, neutral=1, positive=2
    out["output_id"] = out["output"].map(MAPA_ETIQUETAS).astype(int)
    return out


train_df = preparar_datos(train_raw)
test_df = preparar_datos(test_raw)

# Guardar respaldo limpio en Dataset/csv
train_df.to_csv(DATA_DIR / "edurabsa_sa_train_limpio.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(DATA_DIR / "edurabsa_sa_test_limpio.csv", index=False, encoding="utf-8-sig")

# 3. Ingeniería de características: TF-IDF (unigramas y bigramas)
TFIDF_PARAMS = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}

vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
X_train = vectorizer.fit_transform(train_df["text_clean"])
X_test = vectorizer.transform(test_df["text_clean"])
y_train = train_df["output_id"].to_numpy(dtype=int)
y_test = test_df["output_id"].to_numpy(dtype=int)

# 4. División interna estratificada (85 % ajuste / 15 % validación) solo sobre train oficial
MLP_PARAMS = {
    "hidden_layer_sizes": (32, 16),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.4,
    "batch_size": 64,
    "learning_rate_init": 0.0005,
    "early_stopping": False,
    "random_state": SEED,
}

MLP_MAX_EPOCAS = 30
MLP_VAL_SIZE = 0.15
MLP_PACIENCIA = 5
MLP_MIN_DELTA = 1e-4

X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=MLP_VAL_SIZE, stratify=y_train, random_state=SEED
)

mlp_loop = MLPClassifier(**MLP_PARAMS)
clases_arr = np.array(IDS_CLASES)
historial = {"epoca": [], "train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

mejor_val_loss = float("inf")
mejor_epoca = 1
mejor_mlp = None
sin_mejora = 0

for epoca in range(1, MLP_MAX_EPOCAS + 1):
    idx = np.random.RandomState(SEED + epoca).permutation(X_tr_sub.shape[0])
    if epoca == 1:
        mlp_loop.partial_fit(X_tr_sub[idx], y_tr_sub[idx], classes=clases_arr)
    else:
        mlp_loop.partial_fit(X_tr_sub[idx], y_tr_sub[idx])

    p_tr = mlp_loop.predict_proba(X_tr_sub)
    p_val = mlp_loop.predict_proba(X_val_sub)

    val_loss = log_loss(y_val_sub, p_val, labels=IDS_CLASES)

    historial["epoca"].append(epoca)
    historial["train_acc"].append(accuracy_score(y_tr_sub, np.argmax(p_tr, axis=1)))
    historial["val_acc"].append(accuracy_score(y_val_sub, np.argmax(p_val, axis=1)))
    historial["train_loss"].append(log_loss(y_tr_sub, p_tr, labels=IDS_CLASES))
    historial["val_loss"].append(val_loss)

    if val_loss < (mejor_val_loss - MLP_MIN_DELTA):
        mejor_val_loss = val_loss
        mejor_epoca = epoca
        mejor_mlp = copy.deepcopy(mlp_loop)
        sin_mejora = 0
    else:
        sin_mejora += 1
        if sin_mejora >= MLP_PACIENCIA:
            break

modelo_mlp = mejor_mlp
epocas_ejecutadas = len(historial["epoca"])
print(f"MLP -> Épocas ejecutadas: {epocas_ejecutadas} | Mejor época: {mejor_epoca} | Mejor val_loss: {mejor_val_loss:.4f}")
print(f"  Época 1 -> train_acc={historial['train_acc'][0]:.4f}, val_acc={historial['val_acc'][0]:.4f}, train_loss={historial['train_loss'][0]:.4f}, val_loss={historial['val_loss'][0]:.4f}")
bi = mejor_epoca - 1
print(f"  Época {mejor_epoca} -> train_acc={historial['train_acc'][bi]:.4f}, val_acc={historial['val_acc'][bi]:.4f}, train_loss={historial['train_loss'][bi]:.4f}, val_loss={historial['val_loss'][bi]:.4f}")

# Gráfica: Curvas de aprendizaje del MLP (solo Entrenamiento y Validación interna)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].plot(historial["epoca"], historial["train_acc"], label="Entrenamiento (3 398)", color="#2b6cb0", lw=1.8)
axes[0].plot(historial["epoca"], historial["val_acc"], label="Validación interna (600)", color="#ed8936", lw=1.8)
axes[0].axvline(mejor_epoca, color="#c53030", linestyle=":", lw=1.4, label=f"Época elegida: {mejor_epoca}")
axes[0].set_title("MLP · Accuracy por época")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0.45, 1.0)
axes[0].legend(fontsize=8.5, loc="lower right")
axes[0].grid(alpha=0.3)

axes[1].plot(historial["epoca"], historial["train_loss"], label="Entrenamiento (3 398)", color="#2b6cb0", lw=1.8)
axes[1].plot(historial["epoca"], historial["val_loss"], label="Validación interna (600)", color="#ed8936", lw=1.8)
axes[1].axvline(mejor_epoca, color="#c53030", linestyle=":", lw=1.4, label=f"Época elegida: {mejor_epoca}")
axes[1].set_title("MLP · Pérdida (Log-loss) por época")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Log-loss")
axes[1].legend(fontsize=8.5, loc="upper right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "mlp_curvas_aprendizaje.png", dpi=150)
plt.close()


# 5. Evaluación de MLP y consolidación con Regresión Logística
def evaluar(modelo, X, y_true):
    y_pred = modelo.predict(X)
    y_proba = modelo.predict_proba(X)
    y_bin = label_binarize(y_true, classes=IDS_CLASES)
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precisión*": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall*": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1*": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "AUC macro": float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "cm": confusion_matrix(y_true, y_pred, labels=IDS_CLASES),
    }


res_mlp_train = evaluar(modelo_mlp, X_train, y_train)
res_mlp_test = evaluar(modelo_mlp, X_test, y_test)
rep_mlp_test = classification_report(y_test, res_mlp_test["y_pred"], labels=IDS_CLASES, target_names=CLASES, output_dict=True)

art_rl = joblib.load(SCRIPT_DIR / "artefacto_rl.joblib")
modelo_rl = art_rl["model"]

cols_metricas = ["Accuracy", "Precisión*", "Recall*", "F1*", "AUC macro"]
resultados_train = {
    "Regresión Logística": art_rl["res_train"],
    "MLP": res_mlp_train,
}
resultados_test = {
    "Regresión Logística": art_rl["res_test"],
    "MLP": res_mlp_test,
}
tipos = {"Regresión Logística": "Machine Learning", "MLP": "Deep Learning"}

tabla_train = pd.DataFrame([
    {"Tipo": tipos[n], "Algoritmo": n, **{m: round(resultados_train[n][m], 4) for m in cols_metricas}}
    for n in tipos
])
tabla_test = pd.DataFrame([
    {"Tipo": tipos[n], "Algoritmo": n, **{m: round(resultados_test[n][m], 4) for m in cols_metricas}}
    for n in tipos
])

filas_clase = []
for nombre, rep in [("Regresión Logística", art_rl["report_test"]), ("MLP", rep_mlp_test)]:
    for clase in CLASES:
        filas_clase.append({
            "Algoritmo": nombre,
            "Clase": clase.capitalize(),
            "Código": MAPA_ETIQUETAS[clase],
            "Precisión": round(rep[clase]["precision"], 4),
            "Recall": round(rep[clase]["recall"], 4),
            "F1-score": round(rep[clase]["f1-score"], 4),
            "Soporte": int(rep[clase]["support"]),
        })
tabla_por_clase = pd.DataFrame(filas_clase)

tabla_train.to_csv(GRAFICAS_DIR / "tabla_metricas_entrenamiento.csv", index=False, encoding="utf-8-sig")
tabla_test.to_csv(GRAFICAS_DIR / "tabla_metricas_evaluacion.csv", index=False, encoding="utf-8-sig")
tabla_por_clase.to_csv(GRAFICAS_DIR / "tabla_metricas_por_clase.csv", index=False, encoding="utf-8-sig")

print("\n=== TABLA DE MÉTRICAS · ENTRENAMIENTO (3 998) ===")
print(tabla_train.to_string(index=False))
print("\n=== TABLA DE MÉTRICAS · EVALUACIÓN / TEST (2 498) ===")
print(tabla_test.to_string(index=False))
print("\n=== TABLA DE MÉTRICAS POR CLASE (TEST) ===")
print(tabla_por_clase.to_string(index=False))
print("\nMatriz de confusión MLP (Test):\n", res_mlp_test["cm"])

# Gráfica comparativa 1: Matrices de confusión 3x3 (Test)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
for ax, (nombre, res) in zip(axes, resultados_test.items()):
    cm = res["cm"]
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{nombre} (Test)")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels([c.capitalize() for c in CLASES])
    ax.set_yticklabels([c.capitalize() for c in CLASES])
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    umbral = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > umbral else "black", fontsize=10)
plt.suptitle("Matrices de confusión en evaluación (test) · 3 clases", y=1.02)
plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "matrices_confusion_test.png", dpi=150, bbox_inches="tight")
plt.close()

# Gráfica comparativa 2: Curvas ROC One-vs-Rest (Test)
y_test_bin = label_binarize(y_test, classes=IDS_CLASES)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
colores_clase = ["#e53e3e", "#dd6b20", "#38a169"]

for ax, (nombre, res) in zip(axes, resultados_test.items()):
    y_proba = res["y_proba"]
    aucs_c = []
    for idx_c, clase in enumerate(CLASES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx_c], y_proba[:, idx_c])
        auc_c = roc_auc_score(y_test_bin[:, idx_c], y_proba[:, idx_c])
        aucs_c.append((clase, auc_c))
        ax.plot(fpr, tpr, color=colores_clase[idx_c], lw=1.8, label=f"{clase.capitalize()} (AUC={auc_c:.4f})")
    print(f"AUC por clase ({nombre}):", ", ".join(f"{c}={a:.4f}" for c, a in aucs_c))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Azar (0.50)")
    ax.set_title(f"ROC OvR · {nombre} (AUC macro={res['AUC macro']:.4f})")
    ax.set_xlabel("Tasa de falsos positivos (FPR)")
    ax.set_ylabel("Tasa de verdaderos positivos (TPR)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "curvas_roc_ovr_test.png", dpi=150)
plt.close()

# Gráfica comparativa 3: Barras comparativas (Train vs. Test)
metricas_bar = ["Accuracy", "Precisión*", "Recall*", "F1*"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
colores_m = ["#2b6cb0", "#ed8936", "#38a169", "#805ad5"]

for ax, (titulo, df_t) in zip(axes, [("Entrenamiento", tabla_train), ("Evaluación (test)", tabla_test)]):
    x = np.arange(len(df_t))
    w = 0.18
    for idx_m, m in enumerate(metricas_bar):
        bars = ax.bar(x + (idx_m - 1.5) * w, df_t[m].values, w, label=m, color=colores_m[idx_m])
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h + 0.015),
                        ha="center", va="bottom", fontsize=8.5)
    ax.set_title(titulo, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(df_t["Algoritmo"])
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)

axes[0].set_ylabel("Valor de la métrica")
handles, labels = axes[0].get_legend_handles_labels()
fig.suptitle("Comparación de métricas principales: Regresión Logística vs. MLP", y=0.99, fontsize=12)
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.92), fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.86])
plt.savefig(GRAFICAS_DIR / "comparacion_metricas.png", dpi=150)
plt.close()

# 6. Exportación consolidada para el Dashboard (.joblib)
mejor_modelo_nombre = max(resultados_test, key=lambda k: resultados_test[k]["F1*"])

paquete_dashboard = {
    "dataset": "EduRABSA_SA",
    "classes": CLASES,
    "label_to_id": MAPA_ETIQUETAS,
    "id_to_label": ID_A_ETIQUETA,
    "vectorizer": vectorizer,
    "models": {
        "Regresión Logística": modelo_rl,
        "MLP": modelo_mlp,
    },
    "default_model_name": mejor_modelo_nombre,
    "selection_metric": "F1*",
    "selection_value": resultados_test[mejor_modelo_nombre]["F1*"],
    "hyperparameters": {
        "tfidf": TFIDF_PARAMS,
        "Regresión Logística": art_rl["params"],
        "MLP": {**MLP_PARAMS, "best_epoch": mejor_epoca, "epochs_run": epocas_ejecutadas},
    },
    "model_metrics": {
        nombre: {
            "train": {m: resultados_train[nombre][m] for m in cols_metricas},
            "evaluation": {m: resultados_test[nombre][m] for m in cols_metricas},
        }
        for nombre in tipos
    },
    "sklearn_version": sklearn.__version__,
}

joblib.dump(paquete_dashboard, SCRIPT_DIR / "edurabsa_modelos_dashboard.joblib")
joblib.dump(paquete_dashboard, DASHBOARD_DIR / "edurabsa_modelos_dashboard.joblib")
size_mb = (SCRIPT_DIR / "edurabsa_modelos_dashboard.joblib").stat().st_size / (1024 * 1024)
print(f"\nPaquete dashboard guardado ({size_mb:.2f} MB) | Mejor modelo (F1*): {mejor_modelo_nombre} ({resultados_test[mejor_modelo_nombre]['F1*']:.4f})")
