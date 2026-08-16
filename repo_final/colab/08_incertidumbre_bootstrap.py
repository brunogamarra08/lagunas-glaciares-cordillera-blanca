# ==============================================================================
# 08_INCERTIDUMBRE_BOOTSTRAP.py
# Entrena 30 modelos XGBoost sobre remuestreos bootstrap del dataset de
# entrenamiento, aplica los 30 al raster completo, y calcula el ancho
# del intervalo p10-p90 por pixel como medida de incertidumbre. Genera
# UNICAMENTE el GeoTIFF -- sin mapa renderizado -- para trabajarlo en
# QGIS.
#
# Puede tardar varios minutos (30 modelos x millones de pixeles). Si
# Colab se desconecta a mitad de camino, baja N_BOOTSTRAP o corre en
# un entorno con mas tiempo de ejecucion continuo.
#
# Requiere: dataset_preprocesado.csv, raster_2024.tif,
#           mejores_hiperparametros.json
#           (salidas de los scripts 02, 01 y 04)
#
# Genera: mapa_incertidumbre.tif  <-- este es el que abres en QGIS
# ==============================================================================

!pip install -q rasterio xgboost

import json
import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb

RANDOM_STATE = 42
N_BOOTSTRAP = 30
FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

dataset = pd.read_csv("dataset_preprocesado.csv")
X = dataset[FEATURES].values
y = dataset["y"].values
n = len(y)

with open("mejores_hiperparametros.json") as f:
    hiperparametros = json.load(f)
xgb_params = hiperparametros["XGBoost"]["params"]

with rasterio.open("raster_2024.tif") as src:
    data = src.read()
    profile = src.profile
H, W = data.shape[1], data.shape[2]
mask_valid = ~np.isnan(data).any(axis=0)
X_raster = data[:, mask_valid].T
print(f"Pixeles a predecir: {X_raster.shape[0]}")

# --------------------------------------------------------------------
# Ensamble bootstrap
# --------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
preds_bootstrap = np.zeros((N_BOOTSTRAP, X_raster.shape[0]), dtype=np.float32)

for b in range(N_BOOTSTRAP):
    idx = rng.integers(0, n, n)
    m = xgb.XGBClassifier(eval_metric="logloss", random_state=b, **xgb_params)
    m.fit(X[idx], y[idx])
    preds_bootstrap[b] = m.predict_proba(X_raster)[:, 1]
    if (b + 1) % 10 == 0:
        print(f"  {b+1}/{N_BOOTSTRAP} modelos del ensamble listos")

p10 = np.percentile(preds_bootstrap, 10, axis=0)
p90 = np.percentile(preds_bootstrap, 90, axis=0)
incertidumbre = p90 - p10

print(f"\nIncertidumbre (ancho p10-p90): min={incertidumbre.min():.3f} "
      f"max={incertidumbre.max():.3f} media={incertidumbre.mean():.3f}")

# --------------------------------------------------------------------
# Guardar SOLO el GeoTIFF
# --------------------------------------------------------------------
inc_full = np.full((H, W), np.nan, dtype=np.float32)
inc_full[mask_valid] = incertidumbre

profile.update(count=1, dtype="float32", nodata=np.nan)
with rasterio.open("mapa_incertidumbre.tif", "w", **profile) as dst:
    dst.write(inc_full, 1)
    dst.set_band_description(1, "incertidumbre_p90_menos_p10")

print("\nGuardado: mapa_incertidumbre.tif  (abrir en QGIS)")
