# ==============================================================================
# 02_PREPROCESAMIENTO.py
# Verifica la fuga de datos conocida en 'distancia_glaciar' (tautologica
# con la etiqueta y), la excluye, y arma la lista final de variables.
# Tambien genera los grupos espaciales (KMeans) usados por TODOS los
# scripts posteriores para la validacion cruzada espacial.
#
# Requiere: dataset_crudo.csv (salida del script 01)
# ==============================================================================

!pip install -q scikit-learn

import pandas as pd
from sklearn.cluster import KMeans

RANDOM_STATE = 42
N_BLOQUES_ESPACIALES = 8

dataset_crudo = pd.read_csv("dataset_crudo.csv")

# --------------------------------------------------------------------
# Verificacion de la fuga de datos en distancia_glaciar
# --------------------------------------------------------------------
# Por definicion, la clase y=0 (deglaciado_seco) exige que el punto haya
# sido glaciar en el año base -- entonces su distancia al glaciar mas
# cercano es SIEMPRE 0, por construccion de la etiqueta, no por señal
# geomorfologica real. Ver conversacion para el detalle completo.
if "distancia_glaciar" in dataset_crudo.columns:
    frac_cero = dataset_crudo.groupby("y")["distancia_glaciar"].apply(lambda s: (s == 0).mean())
    print("Fraccion de distancia_glaciar == 0 por clase:")
    print(frac_cero)
    print("(y=0 deberia ser ~1.0 -- confirma la fuga tautologica)\n")

# --------------------------------------------------------------------
# Variables finales del modelo (distancia_glaciar EXCLUIDA)
# --------------------------------------------------------------------
FEATURES = [
    "curvatura_perfil",
    "curvatura_planta",
    "distancia_agua",
    "elevacion",
    "pendiente",
    "tpi",
    "radiacion_potencial",
]
COLUMNAS_A_CONSERVAR = FEATURES + ["y", "lon", "lat", "periodo"]

dataset = dataset_crudo[COLUMNAS_A_CONSERVAR].copy()

# --------------------------------------------------------------------
# Grupos espaciales para CV (K-Means sobre coordenadas)
# --------------------------------------------------------------------
# Se calculan UNA sola vez aqui y se reutilizan en tuning, comparacion
# y validacion, para que todos los scripts usen exactamente la misma
# particion espacial.
coords = dataset[["lon", "lat"]].values
dataset["bloque"] = KMeans(n_clusters=N_BLOQUES_ESPACIALES, random_state=RANDOM_STATE,
                            n_init=10).fit_predict(coords)

print("Dataset final:", dataset.shape)
print("Variables predictoras:", FEATURES)
print("\nTamaño de cada bloque espacial:")
print(dataset["bloque"].value_counts().sort_index())

dataset.to_csv("dataset_preprocesado.csv", index=False)
print("\nGuardado: dataset_preprocesado.csv")
