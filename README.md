from pathlib import Path

content = r'''# Energy Monitoring System

**A software platform for monitoring, condition assessment, and machine-learning-based forecasting of energy systems.**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-Web%20Framework-green.svg)](https://www.djangoproject.com/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-ADAM%20%7C%20XGBoost-orange.svg)](#machine-learning)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25035063.svg)](https://doi.org/10.5281/zenodo.25035063)

---

## 1. Project Overview

The **Energy Monitoring System** is a software platform designed to monitor, process, and analyze the main parameters of electrical power systems and to forecast their future values using machine-learning techniques.

The system is developed using Python and the Django framework. Its web-based interface enables users to view and monitor the operating conditions of energy-system components.

The project models the following energy-system components:

- Solar photovoltaic power supply system (PV);
- Wind energy conversion system (WECS);
- Battery storage system (BSS);
- Main utility grid (MUG);
- Diesel generator (DG);
- Electrical load.

## 2. Project Aim and Objectives

The main aim of the project is to develop an integrated software environment for monitoring parameters obtained from electrical energy systems and forecasting their future operating conditions based on the available monitoring information.

The main objectives are to:

1. Process data obtained from energy-system components;
2. Monitor the principal electrical parameters;
3. Assess the current operating condition of energy systems;
4. Apply machine-learning techniques to energy-related data;
5. Forecast parameter values over different time horizons;
6. Compare forecast values with corresponding actual values;
7. Evaluate forecasting performance; and
8. Present monitoring and forecasting results through a web-based interface.

## 3. System Architecture

The overall workflow of the platform consists of the following stages:

```text
Energy systems
      |
      v
Data acquisition
      |
      v
Data preprocessing
      |
      v
Machine-learning models
      |
      +---- 1-hour-ahead forecast
      +---- 1-day-ahead forecast
      +---- 5-day-ahead forecast
      |
      v
Performance evaluation
      |
      v
Django web application
      |
      v
User interface
```

## 4. Monitored Energy-System Components

### 4.1. Solar Photovoltaic System (PV)

The following parameters are monitored for the solar photovoltaic system:

- Current;
- Voltage;
- Solar irradiance;
- Dust level;
- Temperature;
- Power; and
- System operating status.

### 4.2. Wind Energy Conversion System (WECS)

The monitored parameters include:

- Current;
- Voltage;
- Wind speed;
- Wind direction;
- Power; and
- System operating status.

### 4.3. Battery Storage System (BSS)

The monitored parameters include:

- Current;
- Voltage;
- Power;
- State of charge (SoC); and
- Battery operating status.

### 4.4. Main Utility Grid (MUG)

The monitored parameters include:

- Current;
- Voltage;
- Frequency;
- Power; and
- Grid operating status.

### 4.5. Diesel Generator (DG)

The monitored parameters include:

- Current;
- Voltage;
- Fuel level;
- Power; and
- Generator operating status.

### 4.6. Electrical Load

The following load parameters are monitored:

- Current;
- Voltage;
- Active power;
- Reactive power; and
- Load operating status.

## 5. Machine Learning and Forecasting

Machine-learning techniques are used to forecast energy-system parameters.

The principal machine-learning components identified in the project are:

- **ADAM**;
- **XGBoost**.

Forecasts are generated for three time horizons:

| Forecast horizon | Purpose |
|---|---|
| 1 hour | Short-term forecasting |
| 1 day | Day-ahead forecasting |
| 5 days | Multi-day forecasting |

The forecasting results are compared with actual values to assess model performance.

## 6. Model Performance Evaluation

The project documentation identifies the following measures for evaluating forecasting performance.

### Accuracy

Accuracy is listed as an indicator of the predictive performance of the implemented approach. Its precise definition should be specified in the research manuscript if it is used for a regression-forecasting task.

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values:

```text
MAE = (1/n) * sum(|y_i - y_hat_i|)
```

### Root Mean Square Error (RMSE)

RMSE measures the square root of the average squared prediction error:

```text
RMSE = sqrt((1/n) * sum((y_i - y_hat_i)^2))
```

These measures can be used to compare forecasting performance across models and forecast horizons.

## 7. Software and Technologies

The platform is documented as using the following technologies:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Django | Web application and server-side framework |
| Machine learning | Forecasting and analytical processing |
| ADAM | Machine-learning component, as identified in the project |
| XGBoost | Machine-learning model |
| SQLite | Database management |
| HTML/CSS | User-interface development |
| Pickle | Serialization and loading of trained model objects |

## 8. Repository Structure

The documented repository structure is as follows:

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
|
+-- templates/
|
+-- manage.py
+-- requirements.txt
+-- .gitignore
+-- README.md
```

Local or confidential files, such as `venv/`, `db.sqlite3`, and `.env`, should not be committed to the public repository.

## 9. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/aaotemirov/Energiya_monitoringi.git
cd Energiya_monitoringi
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Apply database migrations:

```bash
python manage.py migrate
```

Start the development server:

```bash
python manage.py runserver
```

The web application is normally available at:

```text
http://127.0.0.1:8000/
```

## 10. Machine-Learning Model Files

Model files are stored in the `ml_models/` directory.

They are intended to forecast selected parameters of the energy-system components over the corresponding time horizons.

The documented prediction workflow is:

```text
Actual value
     |
     v
Machine-learning model
     |
     v
Forecast value
     |
     +---- Accuracy (as implemented)
     +---- MAE
     +---- RMSE
```

## 11. Energy-System Components and Monitored Parameters

| Component | Main monitored parameters |
|---|---|
| PV | Current, voltage, irradiance, dust level, temperature, power, operating status |
| WECS | Current, voltage, wind speed, wind direction, power, operating status |
| BSS | Current, voltage, power, state of charge, operating status |
| MUG | Current, voltage, frequency, power, operating status |
| DG | Current, voltage, fuel level, power, operating status |
| Electrical load | Current, voltage, active power, reactive power, operating status |

## 12. Potential Use in Scientific Research

The repository may be relevant to research in the following areas:

- Monitoring of electrical energy systems;
- Monitoring of renewable energy sources;
- Electrical-load forecasting;
- Machine-learning-based forecasting of energy parameters;
- XGBoost-based energy forecasting;
- Short-term and multi-day energy forecasting;
- Condition assessment of power-supply systems; and
- Digital platforms for energy monitoring.

The actual scope of use in a scientific study should be limited to the functions and experiments that have been implemented and verified.

## 13. Software Citation

If the software is used in a scientific article, dissertation, conference paper, or other research output, it should be cited.

### GitHub repository

**Temirov, A. (2026). _Energiya Monitoring Tizimi_ [Computer software]. GitHub.**

Repository:  
https://github.com/aaotemirov/Energiya_monitoringi

### Zenodo record

**Temirov, A. (2026). _Energiya Monitoring Tizimi_ [Computer software]. Zenodo.**

https://doi.org/10.5281/zenodo.25035063

The Zenodo DOI should be used to identify and cite the archived release. The GitHub repository provides the development and source-code location. Before manuscript submission, ensure that the Zenodo record metadata (author, title, publication year, version, and license) accurately matches the archived software release.

### Suggested BibTeX entry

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

## 14. Software Availability and Reproducibility

The source code is publicly available through the GitHub repository:

https://github.com/aaotemirov/Energiya_monitoringi

The archived software release is identified by the following Zenodo DOI:

https://doi.org/10.5281/zenodo.25035063

For reproducibility, a research report using this platform should identify, where applicable:

- The Python version;
- The versions of the required software libraries;
- The machine-learning method and its configuration;
- The software release or version used;
- The forecast horizon;
- The evaluation metrics;
- The dataset source and version, if a dataset was used; and
- The relevant Git commit or release identifier.

The software DOI identifies the archived software record; it should not be described as a dataset DOI unless the Zenodo record actually contains the dataset.

## 15. Versioning

Software versions should be managed using Git tags and releases to support reproducibility and traceability.

An example versioning scheme is:

```text
v1.0.0 — Initial research release
v1.1.0 — Model improvements
v1.2.0 — Monitoring improvements
v2.0.0 — Major system update
```

A scientific article should specify the exact software version used in the reported experiments.

## 16. Suggested Wording for an MDPI Manuscript

The following wording may be adapted for the manuscript:

> The source code of the energy monitoring and forecasting platform developed in this study is publicly available on GitHub. The corresponding archived software record is available through Zenodo under DOI: [10.5281/zenodo.25035063](https://doi.org/10.5281/zenodo.25035063). The repository provides the implementation and project documentation required to inspect the software structure and reproduce the software setup.

### Suggested Data Availability Statement

Use this statement only if the DOI record contains the software and the study's supporting data are not being claimed as part of that record:

> The software code supporting the findings of this study is openly available on GitHub at https://github.com/aaotemirov/Energiya_monitoringi and in the Zenodo archive at https://doi.org/10.5281/zenodo.25035063. The Zenodo record provides the archived software version. [Add a separate statement identifying the source and availability of the datasets used in the study.]

If no new dataset was generated or analyzed, replace the bracketed sentence with an accurate statement explaining that circumstance. Do not use the software DOI as evidence that a dataset is publicly available unless the dataset is actually deposited there.

## 17. Author

**Azizbek Temirov**

GitHub profile:  
https://github.com/aaotemirov

Project repository:  
https://github.com/aaotemirov/Energiya_monitoringi

## 18. License

The applicable license should be stated in a separate `LICENSE` file in the repository and should match the license metadata of the archived Zenodo record.

A license badge should only be displayed after the corresponding license has actually been selected and included. Do not label the repository as MIT-licensed unless an MIT `LICENSE` file is present and the author has chosen that license.

## 19. Acknowledgments

This software project was developed to support research on the monitoring of energy systems, the processing of monitoring data, and machine-learning-based forecasting of energy-system parameters.

---

**Project status:** Research / Academic Software  
**Repository:** `aaotemirov/Energiya_monitoringi`  
**Software version:** `1.0.0` (as stated in the project documentation; verify against the archived release)  
**Year:** 2026  
**Zenodo DOI:** https://doi.org/10.5281/zenodo.25035063
'''

path = Path("/mnt/data/Energy_Monitoring_System_MDPI_README.md")
path.write_text(content, encoding="utf-8")
print(f"Created: {path}")
