// ==============================================================================
// MODELO PREDICTIVO DE LAGUNAS GLACIARES - PRIMER PERIODO (actualizado)
// Año Base: 2000 | Año Destino: 2024
// Mismo pipeline que 1985-2000: distancias corregidas, curvatura,
// radiacion solar potencial, chequeo de poblacion antes de exportar.
// ==============================================================================

// 1. ÁREA DE ESTUDIO (la misma de siempre)
var roi = ee.FeatureCollection("users/TU_USUARIO/Area_Estudio_Definitiva");
var roi_calculo = roi.geometry().buffer(5000);


// ==============================================================================
// 2. VARIABLES TOPOGRÁFICAS (ESTÁTICAS - no cambian entre periodos)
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

// Radiacion solar potencial (mismo indice que en 1985-2000, para que las
// dos tablas sean directamente comparables/combinables).
var slope_rad = slope.multiply(Math.PI / 180);
var aspect_rad = aspect.multiply(Math.PI / 180);
var radiacion_potencial = slope_rad.sin().multiply(aspect_rad.cos())
                              .rename('radiacion_potencial');


// ==============================================================================
// 3. CAPAS MAPBIOMAS - PERIODO 2000-2024
// ==============================================================================
var mapbiomas = ee.Image("projects/mapbiomas-public/assets/peru/collection3/mapbiomas_peru_collection3_integration_v1");

// Año Destino (2024)
var agua_2024 = mapbiomas.select('classification_2024').eq(33);
var glaciar_2024 = mapbiomas.select('classification_2024').eq(34);

// Año Base (2000)
var agua_2000 = mapbiomas.select('classification_2000').eq(33);
var glaciar_2000 = mapbiomas.select('classification_2000').eq(34);


// ==============================================================================
// 4. DISTANCIAS DINÁMICAS (año base 2000) - corregidas (sin .not(), con .sqrt())
// ==============================================================================
var dist_agua_2000 = agua_2000.unmask(0)
                        .fastDistanceTransform(1024)
                        .sqrt()
                        .multiply(30)
                        .rename('distancia_agua');

// distancia_glaciar se calcula solo para documentacion/auditoria -- NO se
// usa como predictor (fuga de datos: es tautologicamente 0 para toda la
// clase deglaciado_seco, por su propia definicion).
var dist_glaciar_2000 = glaciar_2000.unmask(0)
                        .fastDistanceTransform(1024)
                        .sqrt()
                        .multiply(30)
                        .rename('distancia_glaciar');


// ==============================================================================
// 5. DEFINICIÓN DE ETIQUETAS (y)
// ==============================================================================
var nuevas_lagunas = agua_2024.and(agua_2000.not());
var deglaciado_seco = glaciar_2000.and(glaciar_2024.not()).and(agua_2024.not());

var mapa_clases = ee.Image(-1);
mapa_clases = mapa_clases.where(deglaciado_seco, 0);
mapa_clases = mapa_clases.where(nuevas_lagunas, 1).rename('y');
mapa_clases = mapa_clases.updateMask(mapa_clases.neq(-1));


// ==============================================================================
// 5b. VERIFICAR POBLACION DISPONIBLE ANTES DE FIJAR numPoints
// ==============================================================================
var conteo_y1 = mapa_clases.eq(1).selfMask().reduceRegion({
  reducer: ee.Reducer.count(), geometry: roi, scale: 30, maxPixels: 1e9, tileScale: 4
});
var conteo_y0 = mapa_clases.eq(0).selfMask().reduceRegion({
  reducer: ee.Reducer.count(), geometry: roi, scale: 30, maxPixels: 1e9, tileScale: 4
});
print('Pixeles disponibles y=1 (nuevas lagunas 2000-2024):', conteo_y1);
print('Pixeles disponibles y=0 (deglaciado seco 2000-2024):', conteo_y0);
// Corre el script una primera vez SOLO para ver estos numeros en la
// consola, antes de tocar numPoints abajo. Si y=1 tiene >=1500 pixeles
// disponibles, usa numPoints=1500 para igualar el tamano del periodo
// 1985-2000. Si tiene menos, usa el numero disponible (no fuerces mas
// puntos de los que existen).


// ==============================================================================
// 6. APILADO DE VARIABLES Y EXTRACCIÓN
// ==============================================================================
var cubo_predictores = ee.Image.cat([
  mapa_clases,
  elevation,
  slope,
  tpi,
  profile_curvature,
  plan_curvature,
  radiacion_potencial,
  dist_agua_2000,
  dist_glaciar_2000
]).clip(roi);

var dataset_final = cubo_predictores.stratifiedSample({
  numPoints: 1500,   // <-- ajusta esto segun el conteo del paso 5b
  classBand: 'y',
  region: roi,
  scale: 30,
  tileScale: 4,
  geometries: true
});

// Marca el periodo, igual que en el script de 1985-2000, para poder
// combinar ambas tablas directamente en Python.
dataset_final = dataset_final.map(function(f) {
  return f.set('periodo', '2000_2024');
});


// ==============================================================================
// 7. VISUALIZACIÓN Y EXPORTACIÓN
// ==============================================================================
Map.centerObject(roi, 11);
Map.addLayer(mapa_clases.eq(1).selfMask(), {palette: ['red']}, 'Nuevas Lagunas 2000-2024');
Map.addLayer(mapa_clases.eq(0).selfMask(), {palette: ['yellow']}, 'Zonas Secas 2000-2024');
Map.addLayer(dataset_final, {color: 'black'}, 'Puntos Extraidos');

Export.table.toDrive({
  collection: dataset_final,
  description: 'Dataset_Lagunas_XGBoost_2000_2024_v2',
  folder: 'MapBiomas_GLOF',
  fileFormat: 'CSV'
});

print("Revisa el conteo de pixeles (paso 5b) antes de correr el export con numPoints=1500.");
