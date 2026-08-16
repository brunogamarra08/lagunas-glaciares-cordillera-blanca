# ==============================================================================
# 01_CARGA_DE_DATOS.py
# Carga los dos CSV (periodos 1985-2000 y 2000-2024), parsea coordenadas
# y los combina en un solo dataset. Guarda "dataset_crudo.csv" para el
# siguiente script.
#
# Sube antes de correr esto:
#   - Dataset_Lagunas_XGBoost_1985_2000.csv
#   - Dataset_Lagunas_XGBoost_2000_2024_v2.csv
# ==============================================================================

!pip install -q pandas

import json
import pandas as pd

RUTA_1985_2000 = "Dataset_Lagunas_XGBoost_1985_2000.csv"
RUTA_2000_2024 = "Dataset_Lagunas_XGBoost_2000_2024_v2.csv"


def cargar_csv_gee(path, periodo):
    """Carga un CSV exportado de GEE, extrae lon/lat de la columna .geo
    (formato GeoJSON embebido) y marca el periodo de origen."""
    df = pd.read_csv(path)

    def parse_coords(s):
        d = json.loads(s.replace('""', '"'))
        return d["coordinates"]

    df[["lon", "lat"]] = df[".geo"].apply(lambda s: pd.Series(parse_coords(s)))
    df["periodo"] = periodo
    return df


d1 = cargar_csv_gee(RUTA_1985_2000, "1985_2000")
d2 = cargar_csv_gee(RUTA_2000_2024, "2000_2024")

print("1985-2000:", d1.shape)
print(d1["y"].value_counts())
print()
print("2000-2024:", d2.shape)
print(d2["y"].value_counts())
print()

# Verificacion basica de integridad antes de combinar
assert d1.isna().sum().sum() == 0, "Hay nulos en el CSV de 1985-2000"
assert d2.isna().sum().sum() == 0, "Hay nulos en el CSV de 2000-2024"
assert set(d1.columns) == set(d2.columns), "Las columnas no coinciden entre periodos"

dataset_crudo = pd.concat([d1, d2], ignore_index=True)
print("Dataset combinado (crudo, con distancia_glaciar todavia incluida):", dataset_crudo.shape)
print(dataset_crudo["periodo"].value_counts())

dataset_crudo.to_csv("dataset_crudo.csv", index=False)
print("\nGuardado: dataset_crudo.csv")
