# =============================================================================
# EJECUCIÓN LOCAL 1: REGRESIÓN LOGÍSTICA (MACHINE LEARNING)
# Dataset: EduRABSA_SA (entrada: text | salida: output -> 0, 1, 2 sin usar -1)
# =============================================================================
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
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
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

# 1. Recopilación de datos (crudos)
train_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_train.csv")
test_raw = pd.read_csv(DATA_DIR / "edurabsa_sa_test.csv")
print(f"Crudos -> Train: {len(train_raw):,} | Test: {len(test_raw):,} | Total: {len(train_raw) + len(test_raw):,}")


# 2. Limpieza y selección explícita de variables (entrada: text, salida: output)
def limpiar_texto(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-z\s']", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def preparar_datos(df: pd.DataFrame) -> pd.DataFrame:
    # Se descartan id, task_type y original_id; solo se usan text y output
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
print(f"Limpios -> Train: {len(train_df):,} | Test: {len(test_df):,} | Total: {len(train_df) + len(test_df):,}")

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
print(f"Matriz TF-IDF -> Train: {X_train.shape} | Test: {X_test.shape}")

# 4. Entrenamiento: Regresión Logística (Machine Learning)
RL_PARAMS = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": SEED,
}

modelo_rl = LogisticRegression(**RL_PARAMS)
modelo_rl.fit(X_train, y_train)


# 5. Evaluación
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


res_train = evaluar(modelo_rl, X_train, y_train)
res_test = evaluar(modelo_rl, X_test, y_test)
rep_test = classification_report(y_test, res_test["y_pred"], labels=IDS_CLASES, target_names=CLASES, output_dict=True)

print("\n=== REGRESIÓN LOGÍSTICA · ENTRENAMIENTO (3 998) ===")
for k in ["Accuracy", "Precisión*", "Recall*", "F1*", "AUC macro"]:
    print(f"  {k}: {res_train[k]:.4f}")

print("\n=== REGRESIÓN LOGÍSTICA · EVALUACIÓN / TEST (2 498) ===")
for k in ["Accuracy", "Precisión*", "Recall*", "F1*", "AUC macro"]:
    print(f"  {k}: {res_test[k]:.4f}")

print("\nMatriz de confusión (Test):\n", res_test["cm"])

# Gráfica individual: Matriz de confusión + ROC OvR de Regresión Logística
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
cm = res_test["cm"]
axes[0].imshow(cm, cmap="Blues")
axes[0].set_title("Matriz de confusión · Regresión Logística (Test)")
axes[0].set_xticks(range(3))
axes[0].set_yticks(range(3))
axes[0].set_xticklabels([c.capitalize() for c in CLASES])
axes[0].set_yticklabels([c.capitalize() for c in CLASES])
axes[0].set_xlabel("Clase predicha")
axes[0].set_ylabel("Clase real")
umbral = cm.max() / 2.0
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > umbral else "black", fontsize=10)

y_test_bin = label_binarize(y_test, classes=IDS_CLASES)
colores = ["#e53e3e", "#dd6b20", "#38a169"]
for idx_c, clase in enumerate(CLASES):
    fpr, tpr, _ = roc_curve(y_test_bin[:, idx_c], res_test["y_proba"][:, idx_c])
    auc_c = roc_auc_score(y_test_bin[:, idx_c], res_test["y_proba"][:, idx_c])
    axes[1].plot(fpr, tpr, color=colores[idx_c], lw=1.8, label=f"{clase.capitalize()} (AUC={auc_c:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Azar (0.50)")
axes[1].set_title(f"ROC OvR · Regresión Logística (AUC macro={res_test['AUC macro']:.4f})")
axes[1].set_xlabel("Tasa de falsos positivos (FPR)")
axes[1].set_ylabel("Tasa de verdaderos positivos (TPR)")
axes[1].legend(loc="lower right", fontsize=8.5)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(GRAFICAS_DIR / "rl_evaluacion_test.png", dpi=150, bbox_inches="tight")
plt.close()

# Guardar artefacto intermedio de RL para consolidación con MLP
joblib.dump(
    {
        "vectorizer": vectorizer,
        "tfidf_params": TFIDF_PARAMS,
        "model": modelo_rl,
        "params": RL_PARAMS,
        "res_train": res_train,
        "res_test": res_test,
        "report_test": rep_test,
        "sklearn_version": sklearn.__version__,
    },
    SCRIPT_DIR / "artefacto_rl.joblib",
)
print("\nArtefacto RL guardado correctamente.")
