# Predicción de susceptibilidad de formación de nuevas lagunas glaciares en la Cordillera Blanca

Modelo de machine learning para predecir dónde es geomorfológicamente
probable que se formen nuevas lagunas glaciares en la Cordillera Blanca
(Áncash, Perú), usando la serie temporal 1985–2024 de MapBiomas Perú
(Colección 3) y variables topográficas derivadas del DEM SRTM.

Postulación a la Tercera Edición del Premio MapBiomas Perú.

## Autores

Andrea Stephanie Isla Aguilar¹; Bruno Alex Gamarra Tambine¹; Carlos Julian
Mestanza Novoa¹

¹ Universidad Nacional Agraria La Molina (UNALM), Grupo de Investigación
en Geoprocesamiento e Inteligencia Artificial de Suelos (GIAS), Lima, Perú.

## Resumen del enfoque

1. Se delimitó el área de estudio combinando un *buffer* de 6 km sobre la
   extensión glaciar de 1985 (MapBiomas Perú, clase 34) y un umbral
   altitudinal de 4000 m s.n.m.
2. Se construyó la variable respuesta a partir de transiciones píxel a
   píxel entre las clases agua (33) y glaciar (34) de MapBiomas Perú, en
   dos ventanas temporales independientes (1985–2000 y 2000–2024).
3. Se auditó y corrigió una fuga de información en una de las variables
   candidatas (distancia al glaciar), documentada en detalle en el
   artículo.
4. Se compararon cuatro algoritmos (XGBoost, Random Forest, Regresión
   Logística, SVM) con validación cruzada espacial (8 bloques) y
   transferencia temporal bidireccional.
5. El modelo final (XGBoost) se aplicó sobre el estado del terreno en
   2024 para generar un mapa de susceptibilidad relativa, junto con un
   mapa de incertidumbre mediante ensamble *bootstrap* (30 modelos).

## Estructura del repositorio

```
├── gee/                  Scripts de Google Earth Engine (JavaScript)
│   ├── 01_extraccion_1985_2000.js
│   ├── 02_extraccion_2000_2024.js
│   └── 03_prediccion_raster_2024.js
│
├── colab/                 Scripts de Python para Google Colab
│   ├── 00_estilo_graficos_q1.py
│   ├── 01_carga_de_datos.py
│   ├── 02_preprocesamiento.py
│   ├── 03_seleccion_de_variables.py
│   ├── 04_modelamiento_tuning.py
│   ├── 05_comparacion_y_validacion.py
│   ├── 06_interpretabilidad_shap.py
│   ├── 07_prediccion_raster.py
│   └── 08_incertidumbre_bootstrap.py
│
├── resultados/            Tablas de resultados y modelo entrenado
│   ├── T2_correlacion_pearson.csv
│   ├── T2_correlacion_spearman.csv
│   ├── T3_vif.csv
│   ├── T4_T5_tuning_comparacion.csv
│   ├── T6_validacion_temporal.csv
│   ├── T7_importancia_shap.csv
│   ├── T8_area_por_categoria.csv
│   ├── T9_hotspots.csv
│   ├── roc_auc_por_bloque.csv
│   ├── comparacion_modelos_final.csv
│   ├── dataset_combinado_final.csv   (4000 observaciones, ambos períodos)
│   └── modelo_final.json             (modelo XGBoost entrenado)
│
└── rasters/                Productos cartográficos finales (GeoTIFF)
    └── DEM_elevacion_zona_estudio.tif
```

## Rásters de mayor tamaño

Los productos cartográficos finales (mapa de probabilidad y mapa de
incertidumbre, GeoTIFF de 1 banda cada uno) se generan localmente al
correr `colab/07_prediccion_raster.py` y `colab/08_incertidumbre_bootstrap.py`
a partir del modelo entrenado (`resultados/modelo_final.json`) y el
ráster de variables predictoras exportado por `gee/03_prediccion_raster_2024.js`.
No se incluyen en este repositorio por su tamaño; están disponibles previa
solicitud a los autores.

## Cómo reproducir el análisis

1. **Extracción de datos (Google Earth Engine):** cargar cada script de
   `gee/` en el [Code Editor de GEE](https://code.earthengine.google.com/),
   reemplazar la ruta del asset del área de estudio (`roi`) por el
   shapefile propio, y ejecutar. Cada script exporta un CSV o GeoTIFF a
   Google Drive.
2. **Modelamiento (Google Colab):** subir los CSV/TIF exportados de GEE a
   una sesión de Colab, y ejecutar los scripts de `colab/` en orden
   (00 → 08). El script `00_estilo_graficos_q1.py` configura el estilo
   editorial de las figuras y debe correrse primero.

Los hiperparámetros finales, semillas aleatorias y versiones de software
utilizadas están documentados en el Anexo del artículo.

## Fuentes de datos

- **MapBiomas Perú.** (2026). *Colección 3 de la Serie Anual de Mapas de
  Cobertura y Uso del Suelo de Perú (1985–2024)* [Conjunto de datos].
  https://peru.mapbiomas.org/colecciones-de-mapbiomas-peru/
- **NASA Jet Propulsion Laboratory.** (2013). *NASA Shuttle Radar
  Topography Mission Global 1 arc second* [Conjunto de datos].
  https://doi.org/10.5067/MEASURES/SRTM/SRTMGL1.003

## Licencia

Código disponible para fines académicos y de reproducibilidad científica.
Los datos de MapBiomas Perú y SRTM están sujetos a sus propios términos de
uso (ver enlaces arriba).
