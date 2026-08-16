# ==============================================================================
# 04_MODELAMIENTO_TUNING.py
# Busqueda de hiperparametros (RandomizedSearchCV) para XGBoost, Random
# Forest, Regresion Logistica y SVM, usando validacion cruzada espacial
# (GroupKFold sobre los bloques del script 02) para no reintroducir el
# problema de autocorrelacion espacial.
#
# Requiere: dataset_preprocesado.csv (salida del script 02)
# Genera: mejores_hiperparametros.json (usado por los scripts siguientes)
# ==============================================================================

!pip install -q xgboost scikit-learn

import json
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

RANDOM_STATE = 42
FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

dataset = pd.read_csv("dataset_preprocesado.csv")
X = dataset[FEATURES]
y = dataset["y"]
grupos = dataset["bloque"]
gkf = list(GroupKFold(n_splits=8).split(X, y, groups=grupos))

resultados = {}

# --------------------------------------------------------------------
# XGBoost
# --------------------------------------------------------------------
param_xgb = {
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "n_estimators": [100, 200, 300],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}
search_xgb = RandomizedSearchCV(
    xgb.XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
    param_xgb, n_iter=20, cv=gkf, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
search_xgb.fit(X, y)
resultados["XGBoost"] = {"auc": search_xgb.best_score_, "params": search_xgb.best_params_}
print("XGBoost:", search_xgb.best_score_, search_xgb.best_params_)

# --------------------------------------------------------------------
# Random Forest
# --------------------------------------------------------------------
param_rf = {
    "n_estimators": [200, 400],
    "max_depth": [None, 8, 15],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", "log2"],
}
search_rf = RandomizedSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
    param_rf, n_iter=15, cv=gkf, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
search_rf.fit(X, y)
resultados["Random Forest"] = {"auc": search_rf.best_score_, "params": search_rf.best_params_}
print("Random Forest:", search_rf.best_score_, search_rf.best_params_)

# --------------------------------------------------------------------
# Regresion Logistica
# --------------------------------------------------------------------
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
])
search_lr = RandomizedSearchCV(
    lr_pipe, {"lr__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    n_iter=6, cv=gkf, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
search_lr.fit(X, y)
resultados["Regresion Logistica"] = {"auc": search_lr.best_score_, "params": search_lr.best_params_}
print("Regresion Logistica:", search_lr.best_score_, search_lr.best_params_)

# --------------------------------------------------------------------
# SVM (kernel RBF) -- en submuestra por costo computacional
# --------------------------------------------------------------------
sub0 = dataset[dataset.y == 0].sample(min(750, (dataset.y == 0).sum()), random_state=RANDOM_STATE)
sub1 = dataset[dataset.y == 1].sample(min(750, (dataset.y == 1).sum()), random_state=RANDOM_STATE)
sub = pd.concat([sub0, sub1]).reset_index(drop=True)
gkf_sub = list(GroupKFold(n_splits=8).split(sub[FEATURES], sub["y"], groups=sub["bloque"]))

svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
])
search_svm = RandomizedSearchCV(
    svm_pipe, {"svm__C": [0.1, 1, 10], "svm__gamma": ["scale", "auto"]},
    n_iter=6, cv=gkf_sub, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1)
search_svm.fit(sub[FEATURES], sub["y"])
resultados["SVM-RBF (submuestra N=1500)"] = {"auc": search_svm.best_score_, "params": search_svm.best_params_}
print("SVM-RBF:", search_svm.best_score_, search_svm.best_params_)

# --------------------------------------------------------------------
# Guardar todo
# --------------------------------------------------------------------
with open("mejores_hiperparametros.json", "w") as f:
    json.dump(resultados, f, indent=2)

tabla = pd.DataFrame([
    {"modelo": k, "roc_auc_cv_espacial": v["auc"], "mejores_hiperparametros": str(v["params"])}
    for k, v in resultados.items()
]).sort_values("roc_auc_cv_espacial", ascending=False)
print("\n=== Resumen ===")
print(tabla)
tabla.to_csv("T4_hiperparametros_optimos.csv", index=False)

print("\nGuardado: mejores_hiperparametros.json, T4_hiperparametros_optimos.csv")
