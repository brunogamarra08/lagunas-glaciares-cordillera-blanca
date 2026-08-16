# ==============================================================================
# 07_PREDICCION_RASTER.py
# Aplica el modelo final al raster de variables 2024 (todo el mapa, no
# solo puntos muestreados). Genera UNICAMENTE el GeoTIFF de probabilidad
# -- sin mapa renderizado -- para que lo trabajes directamente en QGIS
# con tu propio estilo/simbologia.
#
# Tambien calcula la tabla de area por categoria de riesgo (T8, es una
# tabla numerica, no un mapa) y extrae los 3 hotspots de mayor
# probabilidad con su SHAP local (F7, T9).
#
# Requiere: raster_2024.tif (export de GEE, 7 bandas en el mismo orden
#           que FEATURES), modelo_final.json (salida del script 05)
#
# Genera: mapa_probabilidad_2024.tif  <-- este es el que abres en QGIS
# ==============================================================================

!pip install -q rasterio xgboost shap

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

RUTA_RASTER = "raster_2024.tif"
FEATURES = ["curvatura_perfil", "curvatura_planta", "distancia_agua",
            "elevacion", "pendiente", "tpi", "radiacion_potencial"]

modelo_final = xgb.XGBClassifier()
modelo_final.load_model("modelo_final.json")

# --------------------------------------------------------------------
# Cargar raster y verificar orden de bandas
# --------------------------------------------------------------------
with rasterio.open(RUTA_RASTER) as src:
    data = src.read()
    profile = src.profile
    transform = src.transform
    descripciones = src.descriptions

print("Bandas del raster (deben coincidir en orden con FEATURES):")
print(" Raster:", descripciones)
print(" Esperado:", FEATURES)
assert list(descripciones) == FEATURES, "El orden de bandas del TIF no coincide con FEATURES -- revisa el script de GEE"

H, W = data.shape[1], data.shape[2]
mask_valid = ~np.isnan(data).any(axis=0)
print(f"\nPixeles candidatos (no son agua en 2024): {mask_valid.sum()} de {mask_valid.size}")

X_raster = data[:, mask_valid].T

# --------------------------------------------------------------------
# Prediccion pixel a pixel
# --------------------------------------------------------------------
probs = modelo_final.predict_proba(X_raster)[:, 1]

prob_full = np.full((H, W), np.nan, dtype=np.float32)
prob_full[mask_valid] = probs

profile.update(count=1, dtype="float32", nodata=np.nan)
with rasterio.open("mapa_probabilidad_2024.tif", "w", **profile) as dst:
    dst.write(prob_full, 1)
    dst.set_band_description(1, "probabilidad_laguna_futura")

print("\nGuardado: mapa_probabilidad_2024.tif  (abrir en QGIS)")

# --------------------------------------------------------------------
# T8: Area por categoria de riesgo (tabla numerica, no mapa)
# --------------------------------------------------------------------
categorias = np.digitize(probs, bins=[0.2, 0.4, 0.6, 0.8])
nombres_cat = ["Muy baja (0-0.2)", "Baja (0.2-0.4)", "Moderada (0.4-0.6)",
               "Alta (0.6-0.8)", "Muy alta (0.8-1.0)"]
filas_area = []
for i, nom in enumerate(nombres_cat):
    n = (categorias == i).sum()
    filas_area.append({
        "categoria": nom, "pixeles": int(n),
        "area_km2": round(n * 30 * 30 / 1e6, 1),
        "porcentaje": round(100 * n / len(categorias), 1),
    })
tabla_area = pd.DataFrame(filas_area)
print("\n=== Area por categoria de riesgo ===")
print(tabla_area)
tabla_area.to_csv("T8_area_por_categoria.csv", index=False)

# --------------------------------------------------------------------
# Hotspots del mapa completo (top-3 probabilidad, separados entre si)
# --------------------------------------------------------------------
idx_sorted = np.dstack(np.unravel_index(np.argsort(-prob_full, axis=None), prob_full.shape))[0]
hotspots = []
min_dist_px = 200  # separacion minima ~6km a 30m/pixel
for row, col in idx_sorted:
    if not mask_valid[row, col]:
        continue
    if all((row - hr) ** 2 + (col - hc) ** 2 >= min_dist_px ** 2 for hr, hc in hotspots):
        hotspots.append((row, col))
    if len(hotspots) == 3:
        break

filas_hot = []
for row, col in hotspots:
    lon, lat = transform * (col + 0.5, row + 0.5)
    valores = {name: float(data[i, row, col]) for i, name in enumerate(FEATURES)}
    valores["lon"], valores["lat"] = lon, lat
    filas_hot.append(valores)
df_hotspots = pd.DataFrame(filas_hot)

X_hot = df_hotspots[FEATURES]
probs_hot = modelo_final.predict_proba(X_hot)[:, 1]
df_hotspots["probabilidad"] = probs_hot
print("\n=== T9: Hotspots principales ===")
print(df_hotspots)
df_hotspots.to_csv("T9_hotspots.csv", index=False)

# SHAP local para los hotspots del mapa completo
explainer = shap.TreeExplainer(modelo_final)
shap_vals_hot = explainer.shap_values(X_hot)
for i in range(len(hotspots)):
    plt.figure(figsize=(8, 5))
    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value, shap_vals_hot[i], feature_names=FEATURES,
        show=False, max_display=7)
    plt.title(f"Hotspot {i+1} del mapa (lon={df_hotspots.lon[i]:.3f}, lat={df_hotspots.lat[i]:.3f}) "
              f"P={probs_hot[i]:.3f}", pad=40)
    plt.tight_layout()
    plt.savefig(f"F7_shap_local_hotspot_mapa_{i+1}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("\nGuardado: T8_area_por_categoria.csv, T9_hotspots.csv, F7_shap_local_hotspot_mapa_*.png")
