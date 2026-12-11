# Siwa Oasis soil salinity, shallow water table and global soil maps: data and code

Data and analysis code for the article:

El-Naggar, A.G., Abdel-Hamed, E.M.W., Alnaimy, M.A. *Soil salinity in relation to a shallow water table in a hyper-arid oasis, and the fitness of global soil maps for irrigation management.* Submitted to Geoderma Regional (2026).

The data describe 30 soil profiles in Siwa Oasis, Western Desert, Egypt, each excavated to the water table and sampled by horizon in November 2025, the water quality of 35 irrigation wells sampled in the same month, and the values of global soil and remote-sensing products extracted at the profile locations.

## Contents

### data/

| File | Rows | Content |
|---|---|---|
| `soil_horizons.csv` | 70 | Laboratory data per horizon: depth limits (cm), depth to the water table (cm), pH of the saturated paste, ECe (dS/m, saturated paste extract), organic matter, gypsum, CaCO3, coarse sand, fine sand, sand, silt, clay (% by mass), texture class as reported by the laboratory, CEC (cmolc/kg), available N, P and K (mg/kg), bulk density (g/cm3), ESP (%), salinity-sodicity class |
| `profiles_site.csv` | 30 | Coordinates (WGS84), depth to the water table, physiographic unit, drainage class, Soil Taxonomy order and subgroup (Keys to Soil Taxonomy, 13th edition, 2022), land use |
| `profiles_derived.csv` | 30 | Thickness-weighted means used in the article (0-30 cm, 30-100 cm, root zone = surface to 100 cm or to the water table), available water capacity of the root zone from the measured soil and from SoilGrids 2.0 (Saxton and Rawls, 2006), height above the lake surface, distance to open water, yield potential of the crop grown (FAO-29; date palm and berseem clover only) |
| `well_water.csv` | 35 | Coordinates, aquifer (carbonate: wells 1-17; Nubian sandstone: wells 18-35), group (saline: TDS above 2000 mg/L; fresh: TDS below 600 mg/L), total dissolved solids (mg/L, measured in the field), chloride (mg/L and meq/L, Mohr's method), sodium adsorption ratio, ECw estimated as TDS/640 (dS/m, not measured), infiltration restriction class (Ayers and Westcot, 1985) |
| `profiles_nearest_well.csv` | 30 | For each profile: nearest well, its distance (km), group and TDS, TDS of the saline wells interpolated by inverse distance weighting, and the ECe expected at steady state with that water (1.5 ECw) |
| `global_products_at_profiles.csv` | 30 | Values at the profile coordinates, in the units of each product: SoilGrids 2.0 (`sg_*`), iSDAsoil (`isda_*`), the global soil salinity map of Ivushkin et al. (2019) for 1986-2016 (`sal_*`, classes 0-4 = non-saline to extremely saline), Sentinel-2 surface reflectance, median June-September 2025 (`s2_*`), Copernicus GLO-30 elevation, and the 64 annual satellite embeddings of 2025 (`emb2025_A00` to `A63`) |

Units of the mapped products: SoilGrids 2.0 sand, silt and clay in g/kg, pH x 10, CEC in mmol(c)/kg, SOC in dg/kg; iSDAsoil texture in %, pH x 10, organic carbon and CEC as 10 x ln(x + 1). Empty cells in the iSDAsoil columns are locations without a prediction.

### code/

Python scripts in the order of use. `02_gee_extract.js` is the Google Earth Engine script used to extract the values in `global_products_at_profiles.csv`.

1. `01_prepare.py` cleans the horizon data and computes depth-weighted values per profile.
2. `02_merge.py` joins the profile data and the extracted map values.
3. `03_local_models.py` leave-one-out comparison of SoilGrids 2.0 with the oasis mean, inverse distance weighting and covariate models.
4. `04_learning_curve_awc.py` number of local profiles needed to beat SoilGrids 2.0; available water capacity.
5. `05_salinity_water.py` global salinity map against measured ECe; site variables (it also reads WaPOR evapotranspiration, which is not used in the article).
6. `06_bootstrap_ci.py` agreement statistics with bootstrap confidence intervals.
7. `07_moran.py` spatial autocorrelation (Moran's I).
8. `08_robustness.py` water-table regressions, Holm-adjusted correlations and the other checks reported in the article.
9. `09_wells.py` well water quality and its relation to root-zone salinity.
10. `figures_v1.py` and `fig_studyarea.py` draw Figures 1 to 6 (`siwa_context_v2.txt` holds the simplified outlines of the lakes, vegetated land and land below sea level used in Figure 1).

The scripts were written for Python 3.13 with NumPy, pandas, SciPy, scikit-learn, statsmodels and matplotlib. Scripts 01 and 09 read the original laboratory spreadsheets; their content is in `data/soil_horizons.csv`, `data/profiles_site.csv` and `data/well_water.csv`. Intermediate files are written by the scripts themselves.

## Methods in brief

Soil analyses followed Page et al. (1982): pH and ECe in the saturated paste, organic matter by Walkley-Black, particle size by the pipette method, CEC with sodium acetate, bulk density on 100 cm3 cores. Well water: TDS measured in the field, chloride by Mohr's method (Rhoades, 1982), SAR from Na, Ca and Mg. Full details are in the article.

## Licence

Data (`data/`) and documentation: Creative Commons Attribution 4.0 International (CC BY 4.0). Code (`code/`): MIT licence. See `LICENSE.md`.

## How to cite

Please cite the article and this dataset (see `CITATION.cff`; the DOI is shown on the Zenodo record).

## Acknowledgements

The well water data were provided by Dr Ahmed Nosair, Department of Geology, Faculty of Science, Zagazig University, Egypt.

## Contact

Ahmed G. El-Naggar, IHE Delft Institute for Water Education, Delft, The Netherlands (a.elnaggar@un-ihe.org).
