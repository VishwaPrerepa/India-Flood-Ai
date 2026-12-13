# Data sources and licences

The **source code** of India Flood AI is under the MIT License (see `LICENSE`).

The **data files and trained models** included in this project (`data/`, `models/`,
`outputs/`, and the copies inside the Windows and Linux apps) come from the sources
below. They keep the terms of those sources.

## The short version

- **Non-commercial use only** for the trained models and the flood records. The AI
  learned from the India Flood Inventory, which is licensed CC BY-NC 4.0. You may share
  and adapt them, with credit, but not for commercial purposes.
- **District boundaries** (`data/processed/districts.geojson` and tables built on it) are
  under the Open Database License (ODbL 1.0). Give credit, and keep changed versions of
  that data under the ODbL.
- The **live forecasts** use Open-Meteo's free API, which is for non-commercial use.
  Commercial users need an Open-Meteo plan.
- Please **credit the sources** below when you show results from this project.

## Sources

| Data | Used for | Source | Licence | Credit to give |
|---|---|---|---|---|
| India Flood Inventory (IFI-Impacts) v3, 1967-2023 | Past floods the AI learns from (`data/processed/flood_events.csv`, labels inside `outputs/`, the trained `models/`) | [HydroSense Lab, IIT Delhi, with IMD](https://github.com/hydrosenselab/India-Flood-Inventory) ([Zenodo](https://zenodo.org/doi/10.5281/zenodo.4742142)) | **CC BY-NC 4.0** | Saharia, M. et al. (2021). India flood inventory. *Natural Hazards* 108, 619-633. |
| District boundaries (India ADM1/ADM2) | Map, district list | [geoBoundaries](https://www.geoboundaries.org/), from Pathways Data / lgdirectory.gov.in | **ODbL 1.0** | geoBoundaries (Runfola et al., 2020) |
| NASA POWER daily weather (MERRA-2) | Rain, snow, temperature, soil wetness | [NASA POWER](https://power.larc.nasa.gov/) | Free and open (NASA data policy) | "Data from the NASA Langley Research Center (LaRC) POWER Project, funded through the NASA Earth Science/Applied Science Program." |
| HydroBASINS level 8 | Tracing rivers upstream (`data/processed/upstream_cells.csv`) | [HydroSHEDS](https://www.hydrosheds.org/) | HydroSHEDS licence (free use with credit) | Lehner, B. & Grill, G. (2013). *Hydrological Processes* 27(15). |
| Copernicus DEM GLO-90 | Height, slope, low land | [Copernicus / AWS Open Data](https://registry.opendata.aws/copernicus-dem/) | Copernicus DEM licence (free, with credit) | "Produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved." |
| WorldPop 2020 (1 km, UN-adjusted) | Population per district | [WorldPop](https://www.worldpop.org/) | CC BY 4.0 | WorldPop (www.worldpop.org), University of Southampton |
| Natural Earth rivers | River features | [Natural Earth](https://www.naturalearthdata.com/) | Public domain | Made with Natural Earth |
| Open-Meteo forecasts, archived forecasts and GFS ensemble | Live 7-day forecast, the 31 weather versions, the 2024-25 test | [Open-Meteo](https://open-meteo.com/) (GFS ensemble by NOAA) | CC BY 4.0 (data). The free API is for non-commercial use. | "Weather data by Open-Meteo.com" |
| Sentinel-1 RTC radar images | Satellite flood pictures (`outputs/satellite/`) | ESA Copernicus, via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) | Copernicus Sentinel data terms (free, with credit) | "Contains modified Copernicus Sentinel data (2022-2025)" |
| 2024-25 flood list | The real-forecast test (`data/manual/floods_2024_2025.csv`) | Compiled for this project from official and news reports; every row links its source | Facts with sources | See the `source` column |

The weather data that the project can download again (`data/raw/`, `weather.parquet`,
`cell_weather.parquet`, `dataset.parquet`) is not included. `run_all.py` recreates it.
