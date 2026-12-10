# Multi-task forecasting of a virtual PV–wind hybrid system in Uzbekistan — data and code

This folder contains the open dataset and the complete code behind the article
*"Forecasting Hourly and Daily Generation of a Multi-Source Hybrid Energy Supply System in Uzbekistan through
Resource-Aware Parallel Training of Multi-Task Deep Learning Models"* (I. Siddikov, A. Temirov).

## 1. Dataset

`data/processed/uz_hybrid_hourly_2015_2024.csv` — 87,672 hourly records (1 Jan 2015 00:00 – 31 Dec 2024 23:00, UTC),
42 columns, 22 MB.

| Group | Columns | Units |
|---|---|---|
| Generation | `pv_navoi_mw`, `pv_tashkent_mw`, `wind_nukus_mw` | MW |
| Capacity factor | `cf_pv_navoi`, `cf_pv_tashkent`, `cf_wind_nukus` | – |
| Weather (per site: `navoi`, `tashkent`, `nukus`) | `ghi_wm2`, `dni_wm2`, `dhi_wm2`, `ghi_clearsky_wm2`, `t2m_c`, `rh2m_pct`, `ps_kpa`, `ws10m_ms`, `ws50m_ms`, `wd50m_deg`, `prec_mm_h` | W/m², °C, %, kPa, m/s, °, mm/h |
| Solar geometry | `cos_zenith_navoi`, `cos_zenith_tashkent`, `cos_zenith_nukus` | – |

The three plants are **virtual**: a 100 MWp fixed-tilt PV plant in Navoi (40.10° N, 65.38° E), a 50 MWp PV plant in
Tashkent (41.31° N, 69.28° E) and a 100 MW wind farm in Nukus (42.46° N, 59.61° E). Their hourly output is
reconstructed from NASA POWER weather data (CERES SYN1deg irradiance, MERRA-2 meteorology) with physical PV and wind
models (`src/tizim/mtl.py`: `pv_quvvat`, `shamol_quvvat`). The NASA POWER files for these points contain no missing
values. The reconstruction was checked against independent PVGIS-ERA5 hourly PV simulations, and the sensitivity of the
capacity factors to the model parameters was quantified (`src/validatsiya_uz.py`).

## 2. Reproducing the article

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate mtl-hybrid-uz
python run_all.py                        # download -> experiments -> validation -> evaluation -> figures
```

`run_all.py` runs, in order:

1. `src/download_data.py` — NASA POWER (2015–2024), Open-Meteo previous-runs day-ahead NWP (2023–2024),
   PVGIS-ERA5 PV (2015–2023);
2. `src/tajriba_uz.py` — all experiments (main accuracy with 5 seeds, weather regimes R1–R4, permutation
   importance, ablation, quantile model, rolling origin, sensitivity, batch scaling, scheduling); results are saved
   after every model, so the run can be resumed;
3. `src/validatsiya_uz.py` — validation and sensitivity of the physical models;
4. `src/baho_uz.py` — metrics, confidence intervals, Diebold–Mariano tests with Holm correction, interval scores;
5. `src/make_figures.py` — all figures.

The complete run takes several hours on a 4-core laptop CPU (Intel Core i7-10510U, 8 GB RAM, no GPU).
Seeds: 42, 7, 123, 2024, 99. Data split: training 2015–2021, validation 2022, test 2023–2024.

## 3. Structure

```
data/raw/          downloaded inputs (created by download_data.py)
data/processed/    reconstructed hourly dataset (CSV)
src/tizim/         data preparation, physical models, MTL/STL/TCN/Transformer models, parallel workers
src/               experiment, validation, evaluation and download scripts
results/           CSV/PKL outputs of the experiments
figures/           figures of the article (PNG 300 dpi and PDF)
```

## 4. License and citation

Code: MIT License. Dataset: CC BY 4.0; it is derived from NASA POWER data — please also acknowledge NASA POWER
(https://power.larc.nasa.gov). Please cite the article and this repository (see `CITATION.cff`).
The archived version is available on Zenodo: https://doi.org/10.5281/zenodo.25035063

```bibtex
@software{temirov_energiya_monitoringi_2026,
  author    = {Temirov, Azizbek},
  title     = {Energiya Monitoring Tizimi},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25035063},
  url       = {https://doi.org/10.5281/zenodo.25035063}
}
```
