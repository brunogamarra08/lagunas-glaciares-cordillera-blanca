// ==============================================================================
// MODELO PREDICTIVO DE LAGUNAS GLACIARES - SEGUNDO PERIODO
// Año Base: 1985 | Año Destino: 2000
// Mismo pipeline corregido que 2000-2024, + radiacion solar potencial.
// Al final, este CSV se combina con el de 2000-2024 para duplicar el
// dataset y habilitar validacion temporal (entrenar en un periodo,
// probar en el otro).
// ==============================================================================

// 1. ÁREA DE ESTUDIO (la misma que ya definiste)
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

// NUEVO: radiacion solar potencial (proxy simplificado, no watts/m2 reales).
// Peru esta en el hemisferio sur, asi que las laderas orientadas al NORTE
// reciben mas insolacion (al reves que en el hemisferio norte). El indice
// combina la pendiente (mas pendiente = mas efecto de orientacion) con el
// "northness" (coseno del aspecto, maximo cuando el aspecto es 0=Norte).
var slope_rad = slope.multiply(Math.PI / 180);
var aspect_rad = aspect.multiply(Math.PI / 180);
var radiacion_potencial = slope_rad.sin().multiply(aspect_rad.cos())
                              .rename('radiacion_potencial');
// Nota metodologica para el paper: esto es un indice relativo de
// exposicion solar (northness ponderado por pendiente), no una medida
// fisica de irradiancia en W/m2. Sirve para comparar puntos entre si,
// no como valor absoluto.


// ==============================================================================
// 3. CAPAS MAPBIOMAS - PERIODO 1985-2000
// ==============================================================================
var mapbiomas = ee.Image("projects/mapbiomas-public/assets/peru/collection3/mapbiomas_peru_collection3_integration_v1");

// Año Destino (2000)
var agua_2000 = mapbiomas.select('classification_2000').eq(33);
var glaciar_2000 = mapbiomas.select('classification_2000').eq(34);

// Año Base (1985)
var agua_1985 = mapbiomas.select('classification_1985').eq(33);
var glaciar_1985 = mapbiomas.select('classification_1985').eq(34);


// ==============================================================================
// 4. DISTANCIAS DINÁMICAS (año base 1985) - misma correccion que antes
// ==============================================================================
var dist_agua_1985 = agua_1985.unmask(0)
                        .fastDistanceTransform(1024)
                        .sqrt()
                        .multiply(30)
                        .rename('distancia_agua');

// distancia_glaciar SE CALCULA pero NO se debe usar como predictor en el
// modelo (ver conversacion): por definicion, todo punto de la clase
// deglaciado_seco esta DENTRO de glaciar_1985, entonces esta distancia
// es tautologicamente 0 para esa clase. Se deja en el CSV solo para
// documentacion/auditoria, no para entrenar.
var dist_glaciar_1985 = glaciar_1985.unmask(0)
                        .fastDistanceTransform(1024)
                        .sqrt()
                        .multiply(30)
                        .rename('distancia_glaciar');


// ==============================================================================
// 5. DEFINICIÓN DE ETIQUETAS (y)
// ==============================================================================
var nuevas_lagunas = agua_2000.and(agua_1985.not());
var deglaciado_seco = glaciar_1985.and(glaciar_2000.not()).and(agua_2000.not());

var mapa_clases = ee.Image(-1);
mapa_clases = mapa_clases.where(deglaciado_seco, 0);
mapa_clases = mapa_clases.where(nuevas_lagunas, 1).rename('y');
mapa_clases = mapa_clases.updateMask(mapa_clases.neq(-1));


// ==============================================================================
// 5b. VERIFICAR POBLACION DISPONIBLE (correr esto ANTES de fijar numPoints)
// ==============================================================================
var conteo_y1 = mapa_clases.eq(1).selfMask().reduceRegion({
  reducer: ee.Reducer.count(), geometry: roi, scale: 30, maxPixels: 1e9, tileScale: 4
});
var conteo_y0 = mapa_clases.eq(0).selfMask().reduceRegion({
  reducer: ee.Reducer.count(), geometry: roi, scale: 30, maxPixels: 1e9, tileScale: 4
});
print('Pixeles disponibles y=1 (nuevas lagunas 1985-2000):', conteo_y1);
print('Pixeles disponibles y=0 (deglaciado seco 1985-2000):', conteo_y0);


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
  dist_agua_1985,
  dist_glaciar_1985
]).clip(roi);

// Ajusta numPoints segun lo que arroje el conteo de 5b. Si hay menos
// puntos de y=1 disponibles que en 2000-2024, usa el minimo entre
// ambas clases para mantener el balance 50/50.
var dataset_final = cubo_predictores.stratifiedSample({
  numPoints: 500,
  classBand: 'y',
  region: roi,
  scale: 30,
  tileScale: 4,
  geometries: true
});

// Marca el periodo para poder combinar despues con el CSV de 2000-2024
dataset_final = dataset_final.map(function(f) {
  return f.set('periodo', '1985_2000');
});


// ==============================================================================
// 7. VISUALIZACIÓN Y EXPORTACIÓN
// ==============================================================================
Map.centerObject(roi, 11);
Map.addLayer(mapa_clases.eq(1).selfMask(), {palette: ['red']}, 'Nuevas Lagunas 1985-2000');
Map.addLayer(mapa_clases.eq(0).selfMask(), {palette: ['yellow']}, 'Zonas Secas 1985-2000');
Map.addLayer(dataset_final, {color: 'black'}, 'Puntos Extraidos');

Export.table.toDrive({
  collection: dataset_final,
  description: 'Dataset_Lagunas_XGBoost_1985_2000',
  folder: 'MapBiomas_GLOF',
  fileFormat: 'CSV'
});

print("Revisa primero el conteo de pixeles (paso 5b) antes de correr el export.");
