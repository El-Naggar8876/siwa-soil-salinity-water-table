// Siwa paper 2: values of global soil maps, AlphaEarth embeddings, Sentinel-2 and terrain at the 30 profiles.
// Run in the Earth Engine Code Editor; the result is printed as one JSON string in the Console.
var pts = ee.FeatureCollection([
  [1,25.684766,29.247351],[2,25.7078,29.227899],[3,25.735954,29.202306],[4,25.764619,29.188997],[5,25.798915,29.159308],
  [6,25.675874,29.241483],[7,25.641768,29.267005],[8,25.551678,29.243768],[9,25.524036,29.239673],[10,25.532738,29.218686],
  [11,25.512775,29.199746],[12,25.493324,29.181319],[13,25.544,29.197187],[14,25.530691,29.177224],[15,25.561403,29.162379],
  [16,25.501002,29.244279],[17,25.717782,29.122964],[18,25.652185,29.146337],[19,25.770505,29.120917],[20,25.46735,29.247632],
  [21,25.4338,29.237638],[22,25.425591,29.257626],[23,25.39097,29.262266],[24,25.40953,29.21658],[25,25.383831,29.217294],
  [26,25.351709,29.214082],[27,25.351352,29.236568],[28,25.336718,29.257626],[29,25.308878,29.271189],[30,25.295672,29.222648]
].map(function (p) { return ee.Feature(ee.Geometry.Point([p[1], p[2]]), {pid: p[0]}); }));

// 1. SoilGrids 2.0 (ISRIC, 250 m), means, mapped units
var sg = ee.Image.cat(['clay', 'sand', 'silt', 'phh2o', 'cec', 'soc'].map(function (v) {
  return ee.Image('projects/soilgrids-isric/' + v + '_mean').rename(
    ee.Image('projects/soilgrids-isric/' + v + '_mean').bandNames().map(function (b) { return ee.String('sg_').cat(b); }));
}));
// 2. iSDAsoil (30 m, Africa), 0-20 and 20-50 cm
var isda = ee.Image.cat(['clay_content', 'sand_content', 'silt_content', 'ph', 'carbon_organic', 'cation_exchange_capacity',
                         'potassium_extractable', 'phosphorus_extractable', 'nitrogen_total'].map(function (v) {
  var im = ee.Image('ISDASOIL/Africa/v1/' + v).select(['mean_0_20', 'mean_20_50']);
  return im.rename(['isda_' + v + '_0_20', 'isda_' + v + '_20_50']);
}));
// 3. AlphaEarth satellite embeddings, 2024 and 2025 (64 bands each)
var emb = function (y) {
  var im = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    .filterDate(y + '-01-01', (y + 1) + '-01-01').filterBounds(pts).mosaic();
  return im.rename(im.bandNames().map(function (b) { return ee.String('ae' + y + '_').cat(b); }));
};
// 4. Sentinel-2 surface reflectance, dry-season median 2025 (Jun-Sep), with indices
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(pts).filterDate('2025-06-01', '2025-10-01')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10)).median().divide(10000);
var s2i = s2.select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'])
  .addBands(s2.normalizedDifference(['B8', 'B4']).rename('NDVI'))
  .addBands(s2.normalizedDifference(['B11', 'B8']).rename('NDSI_swir'))
  .addBands(s2.select('B4').multiply(s2.select('B3')).sqrt().rename('SI1'))
  .rename(['s2_B2', 's2_B3', 's2_B4', 's2_B5', 's2_B6', 's2_B7', 's2_B8', 's2_B8A', 's2_B11', 's2_B12', 's2_NDVI', 's2_NDSIswir', 's2_SI1']);
// 5. Terrain and water: Copernicus DEM 30 m, distance to permanent water (JRC occurrence > 50 %)
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(pts).select('DEM').mosaic().rename('dem');
var water = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').gt(50).unmask(0);
var dwater = water.fastDistanceTransform(2000).sqrt().multiply(ee.Image.pixelArea().sqrt()).rename('dist_water_m');
// height above the lake surface: DEM minus the median DEM of permanent water in the Siwa depression
var siwaBox = ee.Geometry.Rectangle([25.25, 29.08, 25.90, 29.32]);
var lakeLevel = ee.Number(dem.updateMask(water).reduceRegion({reducer: ee.Reducer.median(), geometry: siwaBox, scale: 90, maxPixels: 1e9}).get('dem'));
print('Lake level (m, Copernicus DEM):', lakeLevel);
var hand = dem.subtract(ee.Image.constant(lakeLevel)).rename('h_above_lake_m');

var stack = sg.addBands(isda).addBands(emb(2024)).addBands(emb(2025)).addBands(s2i)
  .addBands(dem).addBands(dwater).addBands(hand);
var out = stack.reduceRegions({collection: pts, reducer: ee.Reducer.first(), scale: 30, tileScale: 4});
print(ee.String.encodeJSON(out.toList(30).map(function (f) { return ee.Feature(f).toDictionary(); })));
