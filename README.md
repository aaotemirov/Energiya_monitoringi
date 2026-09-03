# ⚡ Energiya Monitoring Tizimi

**Energiya Monitoring Tizimi** — energetik tizimlarning asosiy parametrlarini monitoring qilish, tahlil qilish va mashinali o‘qitish (Machine Learning) yordamida kelajakdagi qiymatlarni prognozlash uchun ishlab chiqilgan Django web-ilova.

## 🇺🇿 Loyiha haqida

Ushbu tizim turli xil elektr energiyasi manbalari va iste’mol yuklamalarining holatini kuzatish hamda ularning parametrlarini tahlil qilish imkonini beradi.

Tizim quyidagi energiya obyektlarini monitoring qiladi:

* ☀️ Quyosh elektr ta’minoti
* 🌬️ Shamol elektr ta’minoti
* 🔋 Akkumulyator batareyasi
* ⚡ Markazlashgan elektr ta’minoti
* ⛽ Dizel generatori
* 🏭 Elektr yuklanmasi

Har bir tizim uchun tegishli sensorlardan olinadigan parametrlar monitoring qilinadi va mashinali o‘qitish modellari yordamida prognozlar shakllantiriladi.

## 🔬 Monitoring qilinadigan parametrlar

### ☀️ Quyosh elektr ta’minoti

* Tok
* Kuchlanish
* Quyosh radiatsiyasi
* Chang miqdori
* Harorat
* Quvvat
* Tizim holati

### 🌬️ Shamol elektr ta’minoti

* Tok
* Kuchlanish
* Shamol tezligi
* Shamol yo‘nalishi
* Quvvat
* Tizim holati

### 🔋 Akkumulyator batareyasi

* Tok
* Kuchlanish
* Quvvat
* Zaryad miqdori
* Tizim holati

### ⚡ Markazlashgan elektr ta’minoti

* Tok
* Kuchlanish
* Chastota
* Quvvat
* Tizim holati

### ⛽ Dizel generatori

* Tok
* Kuchlanish
* Yoqilg‘i miqdori
* Quvvat
* Tizim holati

### 🏭 Yuklanma

* Tok
* Kuchlanish
* Aktiv quvvat
* Reaktiv quvvat
* Tizim holati

## 🤖 Machine Learning

Tizimda energiya parametrlarini prognozlash uchun ikkita asosiy mashinali o‘qitish yondashuvi qo‘llaniladi:

* **ADAM**
* **XGBoost**

Prognozlash quyidagi vaqt oralig‘lari uchun amalga oshiriladi:

| Prognoz | Muddat |
| ------- | ------ |
| 1 soat  | 1h     |
| 1 kun   | 1 day  |
| 5 kun   | 5 days |

## 📊 Baholash ko‘rsatkichlari

Modellarning ishlash samaradorligini baholash uchun quyidagi metrikalar qo‘llaniladi:

* **Accuracy** — model aniqligi
* **MAE (Mean Absolute Error)** — o‘rtacha absolyut xatolik
* **RMSE (Root Mean Square Error)** — o‘rtacha kvadratik ildiz xatolik

## 🛠️ Texnologiyalar

* **Python**
* **Django**
* **Machine Learning**
* **XGBoost**
* **ADAM**
* **SQLite**
* **HTML / CSS / JavaScript**

## 📁 Loyiha strukturasi

```text
Energiya_monitoringi/
│
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
│
├── core/
│   ├── models.py
│   ├── views.py
│   ├── urls.py
│   └── ml_utils.py
│
├── ml_models/
│   ├── adam/
│   └── xgboost/
│
├── static/
├── templates/
├── manage.py
├── requirements.txt
└── README.md
```

## 🚀 O‘rnatish

### 1. Repository'ni klon qilish

```bash
git clone git@github.com:aaotemirov/Energiya_monitoringi.git
cd Energiya_monitoringi
```

### 2. Virtual environment yaratish

Windows:

```powershell
python -m venv venv
```

Virtual environment'ni faollashtirish:

```powershell
venv\Scripts\activate
```

### 3. Kerakli kutubxonalarni o‘rnatish

```powershell
pip install -r requirements.txt
```

### 4. Django migratsiyalarini bajarish

```powershell
python manage.py migrate
```

### 5. Serverni ishga tushirish

```powershell
python manage.py runserver
```

Keyin brauzerda:

```text
http://127.0.0.1:8000/
```

manzilini oching.

---

# 🇬🇧 Energy Monitoring System

**Energy Monitoring System** is a Django-based web application developed for monitoring, analyzing, and forecasting key parameters of energy systems using Machine Learning techniques.

## Overview

The system provides monitoring and analysis capabilities for:

* ☀️ Solar Power Supply
* 🌬️ Wind Power Supply
* 🔋 Battery Storage
* ⚡ Centralized Power Supply
* ⛽ Diesel Generator
* 🏭 Electrical Load

The application collects and processes system parameters and uses Machine Learning models to generate forecasts.

## Machine Learning Models

The system uses:

* **ADAM**
* **XGBoost**

Forecast horizons:

* **1 hour**
* **1 day**
* **5 days**

## Evaluation Metrics

Model performance is evaluated using:

* Accuracy
* MAE (Mean Absolute Error)
* RMSE (Root Mean Square Error)

## Technology Stack

* Python
* Django
* Machine Learning
* XGBoost
* ADAM
* SQLite
* HTML / CSS / JavaScript

## Installation

```bash
git clone git@github.com:aaotemirov/Energiya_monitoringi.git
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

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run migrations:

```powershell
python manage.py migrate
```

Start the development server:

```powershell
python manage.py runserver
```

Open:

```text
http://127.0.0.1:8000/
```

## 👤 Author

**Azizbek Temirov**

GitHub: `aaotemirov`

---

## 📌 Project Status

The project is under active development. New monitoring, analysis, visualization, and forecasting capabilities may be added in future versions.
