# ==============================================================================
# 05_COMPARACION_Y_VALIDACION.py
# Compara los 4 modelos ya tuneados (curvas ROC), corre la validacion
# temporal cruzada (entrenar en un periodo, probar en el otro) y
# entrena + guarda el modelo final (XGBoost, el de mejor desempeño).
#
# Requiere: dataset_preprocesado.csv, mejores_hiperparametros.json
#           (salidas de los scripts 02 y 04)
# Genera: modelo_final.json (usado por los scripts 06, 07 y 08)
# ==============================================================================

!pip install -q xgboost scikit-learn matplotlib

import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

RANDOM_STATE = 42
FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

dataset = pd.read_csv("dataset_preprocesado.csv")
X = dataset[FEATURES]
y = dataset["y"]

with open("mejores_hiperparametros.json") as f:
    hiperparametros = json.load(f)

# --------------------------------------------------------------------
# F5: Curvas ROC comparativas (split de referencia 80/20 solo para
# graficar -- la metrica oficial de comparacion es la CV espacial del
# script 04, que ya quedo en T4_hiperparametros_optimos.csv)
# --------------------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

xgb_params = hiperparametros["XGBoost"]["params"]
rf_params = hiperparametros["Random Forest"]["params"]
lr_params = {k.replace("lr__", ""): v for k, v in hiperparametros["Regresion Logistica"]["params"].items()}

modelos_para_roc = {
    "XGBoost": xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, **xgb_params),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", **rf_params),
    "Regresion Logistica": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, **lr_params)),
    ]),
}

# Colores/estilos fijos para que XGBoost siempre se vea igual entre figuras
colores = {"XGBoost": "#1b1b1b", "Random Forest": "#1f77b4", "Regresion Logistica": "#7f7f7f"}
estilos_linea = {"XGBoost": "-", "Random Forest": "--", "Regresion Logistica": ":"}

fig, ax = plt.subplots(figsize=(7.5, 6))
curvas = {}
for nombre, modelo in modelos_para_roc.items():
    modelo.fit(X_tr, y_tr)
    probs = modelo.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, probs)
    auc_val = roc_auc_score(y_te, probs)
    curvas[nombre] = (fpr, tpr, auc_val)
    ax.plot(fpr, tpr, color=colores[nombre], linestyle=estilos_linea[nombre], linewidth=1.8,
            label=f"{nombre} (AUC = {auc_val:.3f})")
ax.plot([0, 1], [0, 1], color="lightgray", linewidth=1, label="Azar")
ax.set_xlabel("1 − Especificidad (FPR)")
ax.set_ylabel("Sensibilidad (TPR)")
ax.set_title("Curvas ROC comparativas")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5))  # leyenda fuera del grafico

# Inset de zoom -- las curvas quedan muy juntas arriba a la izquierda con
# AUCs tan altos, el inset muestra donde realmente se diferencian los modelos
axins = ax.inset_axes([0.48, 0.06, 0.46, 0.4])
for nombre, (fpr, tpr, auc_val) in curvas.items():
    axins.plot(fpr, tpr, color=colores[nombre], linestyle=estilos_linea[nombre], linewidth=1.8)
axins.set_xlim(0, 0.15)
axins.set_ylim(0.85, 1.005)
axins.set_xticks([0, 0.05, 0.1, 0.15])
axins.set_yticks([0.85, 0.9, 0.95, 1.0])
axins.tick_params(labelsize=8)
for spine in axins.spines.values():
    spine.set_linewidth(0.7)
ax.indicate_inset_zoom(axins, edgecolor="gray", linewidth=0.8)

plt.tight_layout()
plt.savefig("F5_curvas_roc.png")
plt.show()

# --------------------------------------------------------------------
# T6: Validacion temporal cruzada (con XGBoost, el modelo ganador)
# --------------------------------------------------------------------
resultados_temporales = []
for train_p, test_p in [("1985_2000", "2000_2024"), ("2000_2024", "1985_2000")]:
    tr_mask = dataset["periodo"] == train_p
    te_mask = dataset["periodo"] == test_p
    m = xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, **xgb_params)
    m.fit(X[tr_mask], y[tr_mask])
    probs = m.predict_proba(X[te_mask])[:, 1]
    preds = (probs >= 0.5).astype(int)
    resultados_temporales.append({
        "entrena": train_p, "prueba": test_p,
        "roc_auc": roc_auc_score(y[te_mask], probs),
        "pr_auc": average_precision_score(y[te_mask], probs),
        "accuracy": accuracy_score(y[te_mask], preds),
    })
tabla_temporal = pd.DataFrame(resultados_temporales)
print("=== Validacion temporal ===")
print(tabla_temporal.round(3))
tabla_temporal.to_csv("T6_validacion_temporal.csv", index=False)

# --------------------------------------------------------------------
# Entrenar y guardar el MODELO FINAL (XGBoost, con TODOS los datos)
# --------------------------------------------------------------------
modelo_final = xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, **xgb_params)
modelo_final.fit(X, y)
modelo_final.save_model("modelo_final.json")

print("\nGuardado: F5_curvas_roc.png, T6_validacion_temporal.csv, modelo_final.json")
