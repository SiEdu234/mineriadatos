# =============================================================================
# PROYECTO FIN DE CICLO - MINERÍA DE TEXTO (GRUPO 8)
# Caso de estudio: EduRABSA_SA (Reseñas educativas: negative, neutral, positive)
# Algoritmos: Regresión Logística (ML) y Perceptrón Multicapa - MLP (DL)
# =============================================================================

# %% [markdown]
# # Minería de Texto en EduRABSA_SA: Regresión Logística vs. MLP
# **Fases:** Recopilación, Limpieza, Etiquetado, Ingeniería de Características (TF-IDF),
# Entrenamiento (ML y DL), Evaluación y Exportación.

# %%
# =============================================================================
# 1. LIBRERÍAS, SEMILLA Y CARGA DE ARCHIVOS (LOCAL O GOOGLE COLAB)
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
from sklearn.linear_model import LogisticRegression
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

# Detecta los CSV en local; si estás en Google Colab, abre el botón para subirlos manualmente
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = next(
    (p for p in [SCRIPT_DIR / "Dataset" / "csv", SCRIPT_DIR.parent / "Dataset" / "csv", SCRIPT_DIR]
     if (p / "edurabsa_sa_train.csv").exists()),
    None,
)

if DATA_DIR is None:
    from google.colab import files
    print("Sube 'edurabsa_sa_train.csv' y 'edurabsa_sa_test.csv':")
    files.upload()
    DATA_DIR = Path.cwd()

GRAFICAS_DIR = SCRIPT_DIR / "graficas"
GRAFICAS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2. Recopilación de datos

# %%
# =============================================================================
# 2. RECOPILACIÓN DE DATOS
# =============================================================================
train_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_train.csv")
test_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_test.csv")

print(f"Train crudo: {len(train_raw):,} | Test crudo: {len(test_raw):,} | Total: {len(train_raw) + len(test_raw):,}")

# %% [markdown]
# ## 3. Limpieza y Etiquetado de datos

# %%
# =============================================================================
# 3. LIMPIEZA Y ETIQUETADO DE DATOS
# =============================================================================
def limpiar_texto(texto: str) -> str:
    """Normaliza la reseña conservando letras, apóstrofes y negaciones."""
    texto = str(texto).lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-z\s']", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preparar_split(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra etiquetas válidas (negative, neutral, positive) y limpia el texto."""
    out = df.copy()
    out["output"] = out["output"].astype(str).str.strip().str.lower()
    out = out[out["output"].isin(CLASES)].copy()
    out["text_clean"] = out["text"].fillna("").apply(limpiar_texto)
    return out[out["text_clean"].str.len() > 0].reset_index(drop=True)


train_df = preparar_split(train_raw)
test_df = preparar_split(test_raw)

# Guardar versión limpia como evidencia para el informe
train_df.to_csv(DATA_DIR / "edurabsa_sa_train_limpio.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(DATA_DIR / "edurabsa_sa_test_limpio.csv", index=False, encoding="utf-8-sig")

print(f"Train limpio: {len(train_df):,} | Test limpio: {len(test_df):,}")

# Gráfica de distribución de clases
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(CLASES))
w = 0.35
b1 = ax.bar(x - w / 2, [(train_df["output"] == c).sum() for c in CLASES], w, label="Entrenamiento", color="#2b6cb0")
b2 = ax.bar(x + w / 2, [(test_df["output"] == c).sum() for c in CLASES], w, label="Evaluación (test)", color="#ed8936")
ax.set_xticks(x)
ax.set_xticklabels([c.capitalize() for c in CLASES])
ax.set_ylabel("Número de reseñas")
ax.set_title("Distribución de clases en EduRABSA_SA")
ax.legend()
ax.grid(axis="y", alpha=0.3)
for bars in (b1, b2):
    for bar in bars:
        h = int(bar.get_height())
        ax.annotate(f"{h:,}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "distribucion_clases.png", dpi=150)
plt.close()

# %% [markdown]
# ## 4. Ingeniería de Características (`TF-IDF`)

# %%
# =============================================================================
# 4. INGENIERÍA DE CARACTERÍSTICAS (TF-IDF)
# =============================================================================
TFIDF_PARAMS = {
    "max_features": 5000,       # Términos más relevantes del vocabulario
    "ngram_range": (1, 2),      # Unigramas y bigramas (captura negaciones como "not good")
    "min_df": 2,                # Frecuencia mínima de documentos
    "max_df": 0.95,             # Descarta términos presentes en >95 % de reseñas
    "sublinear_tf": True,       # Escala logarítmica para frecuencias repetidas
}

vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

X_train = vectorizer.fit_transform(train_df["text_clean"])  # Ajusta solo con train
X_test = vectorizer.transform(test_df["text_clean"])        # Aplica el mismo vocabulario a test

y_train = train_df["output"].to_numpy(dtype=str)
y_test = test_df["output"].to_numpy(dtype=str)

print(f"Matriz TF-IDF -> Train: {X_train.shape} | Test: {X_test.shape}")

# %% [markdown]
# ## 5. Entrenamiento — Machine Learning (`LogisticRegression`)

# %%
# =============================================================================
# 5. MODELO 1 (MACHINE LEARNING): REGRESIÓN LOGÍSTICA
# =============================================================================
RL_PARAMS = {
    "C": 1.0,                   # Regularización L2 inversa (menor C = más regularización)
    "class_weight": "balanced", # Compensa desbalance entre positive, negative y neutral
    "max_iter": 1000,           # Iteraciones máximas de convergencia
    "solver": "lbfgs",          # Optimizador multiclase
    "random_state": SEED,
}

modelo_rl = LogisticRegression(**RL_PARAMS)
modelo_rl.fit(X_train, y_train)

# %% [markdown]
# ## 6. Entrenamiento — Deep Learning (`MLPClassifier` con parada temprana)

# %%
# =============================================================================
# 6. MODELO 2 (DEEP LEARNING): PERCEPTRÓN MULTICAPA (MLP)
# =============================================================================
MLP_PARAMS = {
    "hidden_layer_sizes": (64, 32),  # Dos capas ocultas: 64 y 32 neuronas
    "activation": "relu",            # Activación ReLU
    "solver": "adam",                # Optimizador Adam
    "alpha": 0.01,                   # Regularización L2
    "batch_size": 64,                # Tamaño de lote por actualización
    "learning_rate_init": 0.001,     # Tasa de aprendizaje inicial
    "early_stopping": False,         # Parada temprana controlada manualmente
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
clases_arr = np.array(CLASES)
historial = {"epoca": [], "train_acc": [], "val_acc": [], "test_acc": [], "train_loss": [], "val_loss": [], "test_loss": []}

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
    p_te = mlp_loop.predict_proba(X_test)

    val_loss = log_loss(y_val_sub, p_val, labels=CLASES)

    historial["epoca"].append(epoca)
    historial["train_acc"].append(accuracy_score(y_tr_sub, clases_arr[np.argmax(p_tr, axis=1)]))
    historial["val_acc"].append(accuracy_score(y_val_sub, clases_arr[np.argmax(p_val, axis=1)]))
    historial["test_acc"].append(accuracy_score(y_test, clases_arr[np.argmax(p_te, axis=1)]))
    historial["train_loss"].append(log_loss(y_tr_sub, p_tr, labels=CLASES))
    historial["val_loss"].append(val_loss)
    historial["test_loss"].append(log_loss(y_test, p_te, labels=CLASES))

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
print(f"MLP -> Épocas ejecutadas: {epocas_ejecutadas} | Mejor época (validación): {mejor_epoca}")

# Gráfica de curvas de aprendizaje del MLP
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].plot(historial["epoca"], historial["train_acc"], label="Entrenamiento", color="#2b6cb0")
axes[0].plot(historial["epoca"], historial["val_acc"], label="Validación interna", color="#ed8936")
axes[0].plot(historial["epoca"], historial["test_acc"], label="Evaluación (test)", color="#38a169", linestyle="--")
axes[0].axvline(mejor_epoca, color="#c53030", linestyle=":", label=f"Época elegida: {mejor_epoca}")
axes[0].set_title("MLP · Accuracy por época")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Accuracy")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(historial["epoca"], historial["train_loss"], label="Entrenamiento", color="#2b6cb0")
axes[1].plot(historial["epoca"], historial["val_loss"], label="Validación interna", color="#ed8936")
axes[1].plot(historial["epoca"], historial["test_loss"], label="Evaluación (test)", color="#38a169", linestyle="--")
axes[1].axvline(mejor_epoca, color="#c53030", linestyle=":", label=f"Época elegida: {mejor_epoca}")
axes[1].set_title("MLP · Pérdida (Log-loss) por época")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Log-loss")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "mlp_curvas_aprendizaje.png", dpi=150)
plt.close()

# %% [markdown]
# ## 7. Evaluación Comparativa (Tablas de Métricas, Matrices de Confusión y Curvas ROC)

# %%
# =============================================================================
# 7. EVALUACIÓN COMPARATIVA DE MODELOS
# =============================================================================
modelos = {
    "Regresión Logística": ("Machine Learning", modelo_rl),
    "MLP": ("Deep Learning", modelo_mlp),
}


def evaluar_modelo(modelo, X, y_true):
    """Calcula métricas macro y AUC macro OvR para 3 clases."""
    y_pred = modelo.predict(X)
    y_proba = modelo.predict_proba(X)
    y_bin = label_binarize(y_true, classes=CLASES)

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precisión*": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall*": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1*": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "AUC macro": float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "cm": confusion_matrix(y_true, y_pred, labels=CLASES),
    }


cols_metricas = ["Accuracy", "Precisión*", "Recall*", "F1*", "AUC macro"]
resultados_train, resultados_test = {}, {}
filas_train, filas_test = [], []

for nombre, (tipo, mod) in modelos.items():
    r_tr = evaluar_modelo(mod, X_train, y_train)
    r_te = evaluar_modelo(mod, X_test, y_test)
    resultados_train[nombre] = r_tr
    resultados_test[nombre] = r_te
    filas_train.append({"Tipo": tipo, "Algoritmo": nombre, **{m: round(r_tr[m], 4) for m in cols_metricas}})
    filas_test.append({"Tipo": tipo, "Algoritmo": nombre, **{m: round(r_te[m], 4) for m in cols_metricas}})

# Tablas comparativas de métricas (en Colab se ven como tablas con display)
tabla_train = pd.DataFrame(filas_train)
tabla_test = pd.DataFrame(filas_test)

# Tabla de métricas por clase en Test
filas_clase = []
for nombre in modelos:
    rep = classification_report(y_test, resultados_test[nombre]["y_pred"], target_names=CLASES, output_dict=True)
    for clase in CLASES:
        filas_clase.append({
            "Algoritmo": nombre,
            "Clase": clase.capitalize(),
            "Precisión": round(rep[clase]["precision"], 4),
            "Recall": round(rep[clase]["recall"], 4),
            "F1-score": round(rep[clase]["f1-score"], 4),
            "Soporte": int(rep[clase]["support"]),
        })
tabla_por_clase = pd.DataFrame(filas_clase)

tabla_train.to_csv(GRAFICAS_DIR / "tabla_metricas_entrenamiento.csv", index=False, encoding="utf-8-sig")
tabla_test.to_csv(GRAFICAS_DIR / "tabla_metricas_evaluacion.csv", index=False, encoding="utf-8-sig")
tabla_por_clase.to_csv(GRAFICAS_DIR / "tabla_metricas_por_clase.csv", index=False, encoding="utf-8-sig")

print("\n=== TABLA DE MÉTRICAS · ENTRENAMIENTO ===")
print(tabla_train.to_string(index=False))
print("\n=== TABLA DE MÉTRICAS · EVALUACIÓN (TEST) ===")
print(tabla_test.to_string(index=False))
print("\n=== TABLA DE MÉTRICAS POR CLASE (TEST) ===")
print(tabla_por_clase.to_string(index=False))

# Gráfica 1: Matrices de confusión 3x3 (Test)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
for ax, (nombre, res) in zip(axes, resultados_test.items()):
    cm = res["cm"]
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{nombre} (Test)")
    ax.set_xticks(range(len(CLASES)))
    ax.set_yticks(range(len(CLASES)))
    ax.set_xticklabels([c.capitalize() for c in CLASES])
    ax.set_yticklabels([c.capitalize() for c in CLASES])
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    umbral = cm.max() / 2.0
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > umbral else "black", fontsize=10)
plt.suptitle("Matrices de confusión en evaluación (test) · 3 clases", y=1.02)
plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "matrices_confusion_test.png", dpi=150, bbox_inches="tight")
plt.close()

# Gráfica 2: Curvas ROC One-vs-Rest (Test)
y_test_bin = label_binarize(y_test, classes=CLASES)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
colores_clase = ["#e53e3e", "#dd6b20", "#38a169"]

for ax, (nombre, res) in zip(axes, resultados_test.items()):
    y_proba = res["y_proba"]
    for idx_c, clase in enumerate(CLASES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx_c], y_proba[:, idx_c])
        auc_c = roc_auc_score(y_test_bin[:, idx_c], y_proba[:, idx_c])
        ax.plot(fpr, tpr, color=colores_clase[idx_c], lw=1.8, label=f"{clase.capitalize()} (AUC={auc_c:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Azar (0.50)")
    ax.set_title(f"ROC OvR · {nombre} (AUC macro={res['AUC macro']:.4f})")
    ax.set_xlabel("Tasa de falsos positivos (FPR)")
    ax.set_ylabel("Tasa de verdaderos positivos (TPR)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "curvas_roc_ovr_test.png", dpi=150)
plt.close()

# Gráfica 3: Barras comparativas (Train vs. Test)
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

# %% [markdown]
# ## 8. Exportación para implementación (Dashboard)

# %%
# =============================================================================
# 8. EXPORTACIÓN PARA DESPLIEGUE (.joblib)
# =============================================================================
mejor_modelo_nombre = max(resultados_test, key=lambda k: resultados_test[k]["F1*"])

paquete_dashboard = {
    "dataset": "EduRABSA_SA",
    "classes": CLASES,
    "vectorizer": vectorizer,
    "models": {nombre: mod for nombre, (_, mod) in modelos.items()},
    "default_model_name": mejor_modelo_nombre,
    "selection_metric": "F1*",
    "selection_value": resultados_test[mejor_modelo_nombre]["F1*"],
    "hyperparameters": {
        "tfidf": TFIDF_PARAMS,
        "Regresión Logística": RL_PARAMS,
        "MLP": {**MLP_PARAMS, "best_epoch": mejor_epoca, "epochs_run": epocas_ejecutadas},
    },
    "model_metrics": {
        nombre: {
            "train": {m: resultados_train[nombre][m] for m in cols_metricas},
            "evaluation": {m: resultados_test[nombre][m] for m in cols_metricas},
        }
        for nombre in modelos
    },
    "sklearn_version": sklearn.__version__,
}

joblib.dump(paquete_dashboard, SCRIPT_DIR / "edurabsa_modelos_dashboard.joblib")
print(f"\nMejor modelo en test (F1*): {mejor_modelo_nombre} ({resultados_test[mejor_modelo_nombre]['F1*']:.4f})")
