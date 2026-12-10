# Integrated Energy Monitoring and Multi-Task Forecasting Platform for Hybrid Energy Systems in Uzbekistan

**A research software suite for monitoring electrical energy systems, reconstructing renewable-energy generation, and forecasting hourly and daily PV–wind generation using machine-learning methods.**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-Web%20Framework-green.svg)](https://www.djangoproject.com/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25035063.svg)](https://doi.org/10.5281/zenodo.25035063)

---

## 1. Project Overview

The **Integrated Energy Monitoring and Multi-Task Forecasting Platform** is a research software suite that brings together two complementary capabilities:

1. **Energy-system monitoring and condition assessment:** a Python/Django-based web application for monitoring the principal electrical and operational parameters of hybrid energy-system components.
2. **Renewable-generation modelling and forecasting:** a reproducible data-and-code workflow for reconstructing hourly generation from virtual photovoltaic (PV) and wind installations in Uzbekistan and conducting hourly and daily forecasting experiments using machine-learning and deep-learning methods.

The two capabilities address different stages of an energy-management workflow. The monitoring application provides the software environment for viewing energy-system parameters, while the forecasting research package provides the processed meteorological and generation dataset, physical generation models, forecasting experiments, validation procedures, evaluation scripts, and publication figures.

**Implementation boundary:** these capabilities are documented together as one research software suite, but they have distinct code structures and execution workflows. The Django application and the article-specific forecasting package should not be described as a single fully integrated executable unless the relevant interfaces and data exchange have been implemented and tested. The Zenodo DOI in this README refers to the archived PV–wind forecasting dataset/code package, not automatically to every file in the Django repository.

### Research article supported by the forecasting package

*“Forecasting Hourly and Daily Generation of a Multi-Source Hybrid Energy Supply System in Uzbekistan through Resource-Aware Parallel Training of Multi-Task Deep Learning Models”*

**Authors as supplied with the project description:** I. Siddikov and A. Temirov.

The forecasting package is intended to support inspection of the processed dataset and reproduction of the computational workflow described in the article.

## 2. Aim and Objectives

The overall aim of this research software suite is to support the monitoring, modelling, analysis, and forecasting of hybrid energy systems by combining an energy-monitoring web application with a reproducible renewable-generation forecasting workflow.

The objectives are to:

1. Monitor the main electrical and operational parameters of energy-system components;
2. Organize monitoring information in a unified software environment;
3. Assess the operating condition of the main energy-system components;
4. Prepare and process meteorological and energy-related data;
5. Reconstruct hourly PV and wind generation using physical models;
6. Apply machine-learning and deep-learning methods to renewable-generation forecasting;
7. Conduct hourly and daily forecasting experiments;
8. Compare predicted values with reference values using appropriate evaluation metrics;
9. Analyze model performance across different experimental configurations;
10. Validate the physical generation models and assess parameter sensitivity; and
11. Provide reproducible code, data, and documentation for research use.

## 3. Overall Research Workflow

The research workflow can be represented as follows:

```text
ENERGY-SYSTEM MONITORING
        |
        v
Electrical and operational parameters
        |
        v
Monitoring and data organization
        |
        +-----------------------------------+
                                            |
RENEWABLE-GENERATION RESEARCH              |
        |                                   |
        v                                   |
Meteorological data sources                |
(NASA POWER, Open-Meteo, PVGIS-ERA5)        |
        |                                   |
        v                                   |
Data preprocessing                         |
        |                                   |
        v                                   |
Physical PV and wind generation models     |
        |                                   |
        v                                   |
Processed hourly hybrid-system dataset     |
        |                                   |
        v                                   |
Multi-task / single-task forecasting       |
        |                                   |
        v                                   |
Model validation and evaluation            |
        |                                   |
        v                                   |
Figures, results, and research outputs     |
        |                                   |
        +------------------+----------------+
                           |
                           v
             Research and decision support
```

The diagram represents the relationship between the two capabilities at the research-workflow level. It does not imply that the Django application automatically imports or executes every script in the forecasting package.

## 4. Monitored Hybrid Energy-System Components

The monitoring application documents the following energy-system components:

- Solar photovoltaic power supply system (PV);
- Wind energy conversion system (WECS);
- Battery storage system (BSS);
- Main utility grid (MUG);
- Diesel generator (DG); and
- Electrical load.

| Component | Main monitored parameters |
|---|---|
| Solar photovoltaic system (PV) | Current, voltage, solar irradiance, dust level, temperature, power, operating status |
| Wind energy conversion system (WECS) | Current, voltage, wind speed, wind direction, power, operating status |
| Battery storage system (BSS) | Current, voltage, power, state of charge (SoC), operating status |
| Main utility grid (MUG) | Current, voltage, frequency, power, operating status |
| Diesel generator (DG) | Current, voltage, fuel level, power, operating status |
| Electrical load | Current, voltage, active power, reactive power, operating status |

The monitoring application is intended to present the parameters and operating status of the corresponding energy-system components through a web-based interface.

## 5. Energy Monitoring Application

### 5.1. Technologies

The monitoring application is documented as using the following technologies:

| Technology | Role |
|---|---|
| Python | Main programming language |
| Django | Web application and server-side framework |
| SQLite | Database management |
| HTML/CSS | User-interface development |
| Pickle | Serialization and loading of trained model objects |
| XGBoost | Machine-learning model identified in the project documentation |
| ADAM | Optimization algorithm; it should not be described as a standalone predictive model |

**Terminology note:** ADAM (Adaptive Moment Estimation) is an optimization algorithm commonly used to train neural-network parameters. It is not, by itself, a forecasting model architecture. In a manuscript, identify the neural-network architecture separately and describe ADAM as the optimizer if that is how it is used in the implementation. XGBoost is a machine-learning model.

### 5.2. Monitoring workflow

The documented monitoring workflow is:

```text
Energy-system components
        |
        v
Parameter acquisition
        |
        v
Data processing
        |
        v
Operating-condition assessment
        |
        v
Database / application layer
        |
        v
Django web interface
        |
        v
Monitoring results
```

### 5.3. Documented forecasting horizons

The monitoring-platform documentation lists the following forecast horizons:

| Forecast horizon | Description |
|---|---|
| 1 hour | Short-term forecasting |
| 1 day | Day-ahead forecasting |
| 5 days | Multi-day forecasting |

These horizons describe the monitoring-platform documentation. The article-specific PV–wind forecasting experiments described in Sections 6–10 focus on hourly and daily generation forecasting. Only horizons that were actually executed and evaluated should be reported as experimental results in a manuscript.

### 5.4. Installation

Clone the monitoring application repository:

```bash
git clone https://github.com/aaotemirov/Energiya_monitoringi.git
cd Energiya_monitoringi
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies, apply database migrations, and start the development server:

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

The application is normally available at:

```text
http://127.0.0.1:8000/
```

These commands apply to the Django monitoring application. They do not replace the setup instructions for the forecasting research package.

## 6. PV–Wind Hybrid Forecasting Dataset

### 6.1. Dataset file and temporal coverage

The processed hourly dataset is stored in the forecasting package at:

`mtl_hybrid_uz/data/processed/uz_hybrid_hourly_2015_2024.csv`

According to the supplied package documentation, it contains:

- **87,672 hourly records**;
- **42 columns**;
- **Time coverage:** 1 January 2015, 00:00 to 31 December 2024, 23:00 (UTC); and
- **Approximate file size:** 22 MB.

The stated record count is consistent with a complete hourly series for the ten calendar years 2015–2024, including leap years 2016, 2020, and 2024.

### 6.2. Dataset variables

| Data group | Columns | Units |
|---|---|---|
| Generation | `pv_navoi_mw`, `pv_tashkent_mw`, `wind_nukus_mw` | MW |
| Capacity factor | `cf_pv_navoi`, `cf_pv_tashkent`, `cf_wind_nukus` | Dimensionless |
| Weather at each site (`navoi`, `tashkent`, `nukus`) | `ghi_wm2`, `dni_wm2`, `dhi_wm2`, `ghi_clearsky_wm2`, `t2m_c`, `rh2m_pct`, `ps_kpa`, `ws10m_ms`, `ws50m_ms`, `wd50m_deg`, `prec_mm_h` | W/m², °C, %, kPa, m/s, degrees, mm/h |
| Solar geometry | `cos_zenith_navoi`, `cos_zenith_tashkent`, `cos_zenith_nukus` | Dimensionless |

The 42-column structure comprises three generation variables, three capacity-factor variables, 33 site-specific weather variables (11 for each of the three sites), and three solar-geometry variables.

### 6.3. Virtual power plants

The dataset represents three **virtual, physically modelled installations**. They should not be interpreted as measured output from three operating power plants.

| Virtual installation | Location | Coordinates | Installed capacity |
|---|---|---|---:|
| Fixed-tilt PV plant | Navoi | 40.10° N, 65.38° E | 100 MWp |
| PV plant | Tashkent | 41.31° N, 69.28° E | 50 MWp |
| Wind farm | Nukus | 42.46° N, 59.61° E | 100 MW |

### 6.4. Physical reconstruction of generation

Hourly generation is reconstructed from NASA POWER weather data, using:

- CERES SYN1deg solar-irradiance data; and
- MERRA-2 meteorological data.

The physical PV and wind models are implemented in:

`src/tizim/mtl.py`

The functions identified in the project documentation are:

- `pv_quvvat` — PV generation model; and
- `shamol_quvvat` — wind generation model.

The project documentation states that the NASA POWER files for the selected locations contain no missing values. It also states that the reconstructed PV generation was checked against independent hourly PVGIS-ERA5 PV simulations and that the sensitivity of capacity factors to model parameters was quantified in:

`src/validatsiya_uz.py`

Because these installations are virtual and their generation is reconstructed using physical models, the dataset variables should be described as **modelled** or **reconstructed generation**, not as direct operational measurements.

## 7. External Data Sources

The forecasting workflow documents the following data sources:

| Source | Period stated in the project | Role |
|---|---|---|
| NASA POWER | 2015–2024 | Solar-resource and meteorological inputs, including CERES SYN1deg irradiance and MERRA-2 meteorology |
| Open-Meteo previous-runs day-ahead NWP | 2023–2024 | Numerical weather prediction inputs |
| PVGIS-ERA5 hourly PV simulations | 2015–2023 | Independent PV simulation data for comparison/validation |

NASA POWER: https://power.larc.nasa.gov  
Open-Meteo: https://open-meteo.com  
PVGIS: https://re.jrc.ec.europa.eu/pvg_tools/en/

The derived dataset should be accompanied by an acknowledgment of NASA POWER as the source of the underlying weather and solar-resource data. The exact attribution wording and any applicable source-specific terms should be checked against the source providers' current documentation.

## 8. Forecasting Models and Experimental Design

### 8.1. Model families

The forecasting package structure identifies implementations for:

- Multi-task learning (MTL);
- Single-task learning (STL);
- Temporal Convolutional Networks (TCN); and
- Transformer models.

The package also documents parallel workers and resource-aware experiment execution.

The monitoring application separately identifies XGBoost and an ADAM optimization component. These should not be presented as though they are necessarily the same model set used in the article-specific MTL experiments. The manuscript should name the exact architectures, baselines, optimizers, and configurations that appear in the executed experiment outputs.

### 8.2. Forecasting task

The research article is described as addressing hourly and daily generation forecasting for the virtual multi-source hybrid energy system. The generation series identified in the dataset are:

- `pv_navoi_mw`;
- `pv_tashkent_mw`; and
- `wind_nukus_mw`.

The exact target construction, input-window lengths, prediction horizons, loss functions, model hyperparameters, and baseline definitions should be reported from the experiment configuration and article methodology. They are not inferred in this README where they were not specified in the supplied project description.

### 8.3. Chronological data split

The documented chronological split is:

| Subset | Period |
|---|---|
| Training | 2015–2021 |
| Validation | 2022 |
| Testing | 2023–2024 |

The documented random seeds are:

`42`, `7`, `123`, `2024`, and `99`.

The chronological separation should be preserved when reproducing the reported results. Any preprocessing, scaling, feature selection, or model tuning must be fitted using training data only, with validation data used for model selection and test data reserved for final evaluation, if that is the protocol implemented in the experiments.

## 9. Reproducing the Forecasting Experiments

### 9.1. Environment setup

The forecasting package is in the `mtl_hybrid_uz/` folder. Run all commands below from that folder:

```bash
cd mtl_hybrid_uz
conda env create -f environment.yml
conda activate mtl-hybrid-uz
```

Alternatively, install the pip dependencies:

```bash
pip install -r requirements.txt
```

### 9.2. Run the complete workflow

Execute:

```bash
python run_all.py
```

According to the supplied documentation, `run_all.py` executes the following stages in order:

1. **Data download — `src/download_data.py`:** downloads NASA POWER data (2015–2024), Open-Meteo previous-runs day-ahead NWP data (2023–2024), and PVGIS-ERA5 PV data (2015–2023).
2. **Experiments — `src/tajriba_uz.py`:** runs the main accuracy experiments with five seeds, weather-regime experiments R1–R4, permutation importance, ablation, quantile modelling, rolling-origin evaluation, sensitivity analysis, batch scaling, and scheduling. Results are saved after each model so that execution can be resumed.
3. **Physical-model validation — `src/validatsiya_uz.py`:** performs validation and sensitivity analysis of the physical generation models.
4. **Evaluation — `src/baho_uz.py`:** calculates evaluation metrics and confidence intervals, performs Diebold–Mariano tests with Holm correction, and calculates interval scores.
5. **Figure generation — `src/make_figures.py`:** generates the figures used in the research workflow.

### 9.3. Computational requirements

The supplied project documentation reports that a complete run takes several hours on a four-core laptop CPU. The reference machine is:

- **CPU:** Intel Core i7-10510U;
- **RAM:** 8 GB;
- **GPU:** none (CPU execution).

Actual runtime may vary with the operating system, Python and library versions, CPU performance, and the selected experiment configuration.

## 10. Model Evaluation and Statistical Analysis

The monitoring-platform documentation identifies the following regression error metrics.

### Mean Absolute Error (MAE)

```text
MAE = (1/n) * sum(|y_i - y_hat_i|)
```

### Root Mean Square Error (RMSE)

```text
RMSE = sqrt((1/n) * sum((y_i - y_hat_i)^2))
```

Here, `y_i` denotes an observed/reference value and `y_hat_i` denotes the corresponding predicted value.

The forecasting package documentation further identifies:

- Evaluation metrics;
- Confidence intervals;
- Diebold–Mariano statistical tests;
- Holm correction for multiple comparisons; and
- Interval scores.

The exact metric definitions, aggregation levels, confidence-interval procedure, Diebold–Mariano test settings, and interval-score formulation should be stated in the manuscript based on the implemented evaluation code and generated results.

**Accuracy terminology:** for continuous generation forecasting, MAE, RMSE, and other explicitly defined regression metrics are generally more interpretable than an undefined generic “accuracy” percentage. If an accuracy measure is reported, its formula and interpretation must be provided.

## 11. Software and Repository Structure

### 11.1. Django monitoring application

The documented monitoring application structure is:

```text
Energiya_monitoringi/
|
+-- config/
|   +-- settings.py
|   +-- urls.py
|   +-- asgi.py
|   +-- wsgi.py
|
+-- core/
|   +-- views.py
|   +-- ml_utils.py
|   +-- models.py
|   +-- ...
|
+-- ml_models/
|   +-- 1h/
|   +-- 1day/
|   +-- 5day/
|
+-- static/
+-- templates/
+-- mtl_hybrid_uz/      forecasting package (see Section 11.2)
+-- manage.py
+-- requirements.txt
+-- .gitignore
+-- README.md
```

### 11.2. PV–wind forecasting package

The forecasting package is located in the [`mtl_hybrid_uz/`](mtl_hybrid_uz/) folder:

```text
mtl_hybrid_uz/
|   data/
|   +-- raw/             downloaded input data (created by download_data.py)
|   +-- processed/       reconstructed hourly dataset (CSV)
|
|   src/
|   +-- tizim/           data preparation, physical models, MTL/STL/TCN/
|   |                    Transformer models, and parallel workers
|   +-- download_data.py
|   +-- tajriba_uz.py
|   +-- validatsiya_uz.py
|   +-- baho_uz.py
|   +-- make_figures.py
|
|   results/              CSV/PKL experiment outputs
|   figures/              article figures (PNG, 300 dpi, and PDF)
|   run_all.py
|   environment.yml
|   requirements.txt
```

The exact file tree should be checked against the released archive before publication. Local environments, credentials, private configuration files, and temporary databases should not be committed to public repositories.

## 12. Data, Code, and Software Availability

### 12.1. GitHub repository: monitoring application

The Django-based energy monitoring application is documented in the following repository:

https://github.com/aaotemirov/Energiya_monitoringi

### 12.2. Zenodo archive: forecasting dataset and code

The supplied Zenodo DOI for the PV–wind hybrid forecasting dataset and code package is:

**https://doi.org/10.5281/zenodo.25035063**

The forecasting package documentation identifies the processed dataset as:

`mtl_hybrid_uz/data/processed/uz_hybrid_hourly_2015_2024.csv`

The DOI should be used to cite the exact archived Zenodo record. Before manuscript submission, verify that the public Zenodo record contains the dataset and code described here, and that its title, creators, publication date, version, and license match the citation used in the manuscript.

**Important:** the Zenodo DOI is not automatically a DOI for the separate Django GitHub repository. Do not state that the Zenodo record archives the Django application unless that application is actually included in the Zenodo deposit.

## 13. License and Third-Party Data

The supplied forecasting-package documentation states:

- **Forecasting code:** MIT License;
- **Processed dataset:** Creative Commons Attribution 4.0 International (CC BY 4.0);
- **Underlying meteorological and solar-resource data:** NASA POWER, which should also be acknowledged.

The license of the Django monitoring repository must be confirmed from its actual `LICENSE` file. The monitoring application and forecasting package should not be assigned the same license unless the relevant files and repository metadata establish that this is correct.

Before release, check that:

1. The forecasting repository contains the stated MIT `LICENSE` file;
2. The Zenodo record declares the intended dataset license;
3. The dataset attribution and third-party source acknowledgments are present; and
4. The license terms are compatible with the contents being redistributed.

## 14. Citation

### 14.1. Zenodo dataset and code citation

Cite the archived record using the citation metadata exported directly from Zenodo:

https://doi.org/10.5281/zenodo.25035063

The creator names, exact record title, publication year, and version in the formal reference must match the Zenodo record. Do not use a manually constructed BibTeX entry with guessed metadata. Zenodo provides citation exports and record metadata that should be used as the authoritative source.

### 14.2. GitHub monitoring application citation

A provisional software citation for the GitHub monitoring application is:

Temirov, A. (2026). *Energiya Monitoring Tizimi* [Computer software]. GitHub. https://github.com/aaotemirov/Energiya_monitoringi

Use the actual release year and version corresponding to the software used in the study.

### 14.3. Research article citation

The article details supplied with the project are:

Siddikov, I., and Temirov, A. “Forecasting Hourly and Daily Generation of a Multi-Source Hybrid Energy Supply System in Uzbekistan through Resource-Aware Parallel Training of Multi-Task Deep Learning Models.”

Add the journal name, publication year, volume, issue, page range or article number, and article DOI when these details become available. Do not invent publication metadata for an unpublished or under-review manuscript.

## 15. Recommended Text for an MDPI Manuscript

The following statements are drafted for an MDPI submission. Use them only after confirming that the linked public resources contain the files described.

### 15.1. Software Availability

The energy monitoring application is available in the GitHub repository at https://github.com/aaotemirov/Energiya_monitoringi. The processed hourly dataset and the computational code supporting the PV–wind hybrid generation forecasting experiments are archived in Zenodo at https://doi.org/10.5281/zenodo.25035063. The archived forecasting package provides the dataset and scripts for data acquisition, physical generation modelling, forecasting experiments, model validation, statistical evaluation, and figure generation. The Django monitoring application and the article-specific forecasting package are maintained as distinct software components within the broader research workflow.

### 15.2. Data Availability Statement

The processed hourly dataset and the associated computational code supporting the forecasting experiments are openly available in the Zenodo repository at https://doi.org/10.5281/zenodo.25035063. The dataset is derived from meteorological and solar-resource data obtained from NASA POWER (https://power.larc.nasa.gov), with additional data products from Open-Meteo and PVGIS-ERA5 used in the documented workflow. The Django-based energy monitoring application is available at https://github.com/aaotemirov/Energiya_monitoringi.

If any source data are not redistributed in the Zenodo archive, state that they are obtained from the respective providers and give the relevant access links and retrieval details. The statement must accurately distinguish archived derived data from third-party source data.

### 15.3. Code and software citation in the manuscript

In the main text, the authors may write:

“The software implementation of the energy monitoring application is publicly available on GitHub, while the processed PV–wind generation dataset and the computational workflow for the forecasting experiments are archived in Zenodo [dataset/software citation].”

Insert the formal numbered reference generated from the Zenodo record and the GitHub software reference according to the target MDPI journal's reference style.

## 16. Reproducibility Checklist

For reproducibility, the manuscript and archived package should identify, where applicable:

- Python version;
- Operating system;
- Versions of required libraries;
- Model architecture and hyperparameters;
- Optimizer and learning-rate configuration;
- Random seeds;
- Input variables and target variables;
- Input-window length and forecast horizons;
- Data preprocessing and normalization procedures;
- Chronological training, validation, and test periods;
- Dataset source and version;
- Evaluation metrics and statistical tests;
- Software release/version;
- Git commit or release identifier; and
- Hardware used for the reported experiments.

For the supplied forecasting package, the documented random seeds are `42`, `7`, `123`, `2024`, and `99`, and the documented chronological split is training (2015–2021), validation (2022), and testing (2023–2024).

## 17. Versioning

Software versions should be managed using Git tags and releases. An example versioning scheme is:

```text
v1.0.0 — Initial research release
v1.1.0 — Model improvements
v1.2.0 — Monitoring improvements
v2.0.0 — Major system update
```

The version cited in a manuscript must correspond to the version actually used to produce the reported results. If the Zenodo archive represents a specific release, cite that version-specific DOI.

## 18. Acknowledgments

The research software suite was developed to support energy-system monitoring, renewable-energy generation modelling, processing of meteorological and energy-related data, and machine-learning-based forecasting.

NASA POWER should be acknowledged as a source of the meteorological and solar-resource data used to reconstruct the virtual PV and wind generation series. Open-Meteo and PVGIS-ERA5 should also be acknowledged where their data products are used in the reported experiments, in accordance with their applicable attribution requirements.

## 19. Authors and Project Links

**Forecasting article authors (as supplied):** I. Siddikov and A. Temirov.

**GitHub profile:**  
https://github.com/aaotemirov

**Energy monitoring application:**  
https://github.com/aaotemirov/Energiya_monitoringi

**Zenodo archive for the forecasting dataset/code package:**  
https://doi.org/10.5281/zenodo.25035063

---

**Project:** Integrated Energy Monitoring and Multi-Task Forecasting Platform for Hybrid Energy Systems in Uzbekistan  
**Monitoring application:** Python / Django  
**Forecasting package:** Python-based physical modelling and MTL/STL/TCN/Transformer experiments  
**Dataset:** 87,672 hourly records, 42 columns, 2015–2024 (UTC)  
**Virtual installations:** Navoi PV (100 MWp), Tashkent PV (50 MWp), Nukus wind (100 MW)  
**Forecasting package DOI:** https://doi.org/10.5281/zenodo.25035063
