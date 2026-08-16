# ==============================================================================
# 06_INTERPRETABILIDAD_SHAP.py
# SHAP global (importancia de variables sobre todo el dataset) y SHAP
# local (explicacion caso por caso) para los 3 puntos de mayor
# probabilidad predicha dentro del dataset de entrenamiento.
#
# NOTA: los hotspots del RASTER completo (mapa 2024) se calculan en el
# script 07/08, porque requieren el TIF de prediccion. Este script
# trabaja solo sobre el dataset de puntos muestreados.
#
# Requiere: dataset_preprocesado.csv, modelo_final.json
#           (salidas de los scripts 02 y 05)
# ==============================================================================

!pip install -q shap xgboost

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap

FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

dataset = pd.read_csv("dataset_preprocesado.csv")
X = dataset[FEATURES]
y = dataset["y"]

modelo_final = xgb.XGBClassifier()
modelo_final.load_model("modelo_final.json")

explainer = shap.TreeExplainer(modelo_final)
shap_values = explainer.shap_values(X)

# --------------------------------------------------------------------
# F6: SHAP summary (global)
# --------------------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.savefig("F6_shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()

importancia = pd.DataFrame({
    "variable": FEATURES,
    "shap_importancia_media": np.abs(shap_values).mean(axis=0)
}).sort_values("shap_importancia_media", ascending=False)
print("=== Importancia SHAP global ===")
print(importancia)
importancia.to_csv("T7_importancia_shap.csv", index=False)

# --------------------------------------------------------------------
# F7: SHAP local -- 3 puntos de mayor probabilidad EN EL DATASET
#     DE ENTRENAMIENTO (para los hotspots del mapa completo, usar el
#     script 07 despues de generar el raster de prediccion)
# --------------------------------------------------------------------
probs_dataset = modelo_final.predict_proba(X)[:, 1]
top3_idx = np.argsort(-probs_dataset)[:3]

for rank, idx in enumerate(top3_idx, start=1):
    plt.figure(figsize=(8, 5))
    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value, shap_values[idx], feature_names=FEATURES,
        show=False, max_display=7)
    plt.title(f"Caso {rank} del dataset (lon={dataset.lon[idx]:.3f}, lat={dataset.lat[idx]:.3f}) "
              f"P={probs_dataset[idx]:.3f}", pad=40)
    plt.tight_layout()
    plt.savefig(f"F7_shap_local_dataset_caso_{rank}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("\nGuardado: F6_shap_summary.png, T7_importancia_shap.csv, F7_shap_local_dataset_caso_*.png")
