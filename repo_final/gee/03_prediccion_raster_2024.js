// ==============================================================================
// FASE 5 - EXTRACCIÓN PARA MAPA DE PREDICCIÓN FUTURA
// Año base: 2024 (estado actual del terreno)
// A diferencia de las Fases 2-4, aqui NO hay etiqueta 'y' -- no sabemos
// el futuro. Esto exporta un RASTER completo (no puntos muestreados) con
// las mismas 7 variables que usa el modelo final, para que en Python se
// le aplique el modelo ya entrenado pixel por pixel.
//
// IMPORTANTE - orden de variables (debe coincidir con FEATURES del modelo):
// ["curvatura_perfil","curvatura_planta","distancia_agua","elevacion",
//  "pendiente","tpi","radiacion_potencial"]
// ==============================================================================

var roi = ee.FeatureCollection("users/TU_USUARIO/Area_Estudio_Definitiva");
var roi_calculo = roi.geometry().buffer(5000);


// ==============================================================================
// 1. VARIABLES TOPOGRÁFICAS (identico a los scripts anteriores)
// ==============================================================================
var dem = ee.Image("USGS/SRTMGL1_003").clip(roi_calculo);
var elevation = dem.rename('elevacion');
var slope = ee.Terrain.slope(dem).rename('pendiente');
var aspect = ee.Terrain.aspect(dem);
var tpi = dem.subtract(dem.focal_mean({radius: 10, units: 'pixels'})).rename('tpi');

var dzdx = dem.convolve(ee.Kernel.sobel()).rename('dzdx');
var dzdy = dem.convolve(ee.Kernel.sobel().rotate(1)).rename('dzdy');
var dzdx2 = dzdx.convolve(ee.Kernel.sobel()).rename('dzdx2');
var dzdy2 = dzdy.convolve(ee.Kernel.sobel().rotate(1)).rename('dzdy2');
var profile_curvature = dzdx2.add(dzdy2).rename('curvatura_perfil');
var plan_curvature = dzdx2.subtract(dzdy2).rename('curvatura_planta');

var slope_rad = slope.multiply(Math.PI / 180);
var aspect_rad = aspect.multiply(Math.PI / 180);
var radiacion_potencial = slope_rad.sin().multiply(aspect_rad.cos())
                              .rename('radiacion_potencial');


// ==============================================================================
// 2. CAPAS MAPBIOMAS - AÑO BASE 2024 (el mas reciente disponible)
// ==============================================================================
var mapbiomas = ee.Image("projects/mapbiomas-public/assets/peru/collection3/mapbiomas_peru_collection3_integration_v1");
var agua_2024 = mapbiomas.select('classification_2024').eq(33);
var glaciar_2024 = mapbiomas.select('classification_2024').eq(34);


// ==============================================================================
// 3. DISTANCIA A AGUA (año base 2024) - misma correccion de siempre
// ==============================================================================
var dist_agua_2024 = agua_2024.unmask(0)
                        .fastDistanceTransform(1024)
                        .sqrt()
                        .multiply(30)
                        .rename('distancia_agua');


// ==============================================================================
// 4. MÁSCARA DE PÍXELES CANDIDATOS
// ==============================================================================
// Solo tiene sentido predecir "aqui podria nacer una laguna" en pixeles que
// HOY no son ya agua (si ya es laguna, no es una prediccion util) dentro
// de tu area de estudio. No restringimos a "solo glaciar" porque el
// modelo tambien aprendio del patron en zonas ya deglaciadas -- dejamos
// que el modelo mismo asigne probabilidades bajas donde no corresponda.
var mascara_candidatos = roi_calculo.mask ? null : null; // placeholder, se usa updateMask abajo
var candidatos = agua_2024.not();


// ==============================================================================
// 5. APILADO DE VARIABLES (mismo orden que FEATURES en Python)
// ==============================================================================
var cubo_prediccion = ee.Image.cat([
  profile_curvature,
  plan_curvature,
  dist_agua_2024,
  elevation,
  slope,
  tpi,
  radiacion_potencial
]).updateMask(candidatos).clip(roi);


// ==============================================================================
// 6. VISUALIZACIÓN Y EXPORTACIÓN COMO RASTER MULTIBANDA (GeoTIFF)
// ==============================================================================
Map.centerObject(roi, 11);
Map.addLayer(cubo_prediccion.select('elevacion'), {min: 4000, max: 6000, palette:['blue','white']}, 'Elevacion (chequeo)');

Export.image.toDrive({
  image: cubo_prediccion.toFloat(),
  description: 'Raster_Prediccion_2024',
  folder: 'MapBiomas_GLOF',
  region: roi,
  scale: 30,
  maxPixels: 1e10,
  crs: 'EPSG:4326',
  fileFormat: 'GeoTIFF'
});

print('Bandas exportadas, en este orden:', cubo_prediccion.bandNames());
print('IMPORTANTE: este orden debe coincidir con FEATURES en el script de Python.');
