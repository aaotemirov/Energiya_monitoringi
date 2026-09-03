# Mashinali o‘qitish asosida Energiya Monitoring Tizimi

## Umumiy ma’lumot

Ushbu repository turli xil energetik tizimlarning asosiy parametrlarini **monitoring qilish, tahlil qilish va mashinali o‘qitish (Machine Learning) yordamida prognozlash** uchun ishlab chiqilgan Django web-ilovaning to‘liq dasturiy amalga oshirilishini o‘z ichiga oladi.

Loyiha energetik tizimlarni monitoring qilish imkoniyatlarini mashinali o‘qitish modellari bilan birlashtiradi. Tizim energiya manbalari, energiya saqlash qurilmalari, markazlashgan elektr ta’minoti, dizel generatori va elektr yuklanmasining asosiy parametrlarini kuzatish, tahlil qilish hamda kelajakdagi qiymatlarini prognozlash imkonini beradi.

Tizimda oltita asosiy energetik tizim amalga oshirilgan:

* **Quyosh elektr ta’minoti** (`QETM`)
* **Shamol elektr ta’minoti** (`SHETM`)
* **Akkumulyator batareyasi** (`AB`)
* **Markazlashgan elektr ta’minoti** (`METM`)
* **Dizel generatori** (`DG`)
* **Elektr yuklanmasi** (`Yuklanma`)

Mashinali o‘qitish modellari yordamida **1 soat, 1 kun va 5 kun** uchun prognozlar shakllantiriladi.

---

## Tizim komponentlari

### ☀️ Quyosh elektr ta’minoti

Quyosh elektr ta’minoti monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Quyosh radiatsiyasi
* Chang miqdori
* Harorat
* Quvvat
* Tizim holati

### 🌬️ Shamol elektr ta’minoti

Shamol elektr ta’minoti monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Shamol tezligi
* Shamol yo‘nalishi
* Quvvat
* Tizim holati

### 🔋 Akkumulyator batareyasi

Akkumulyator batareyasi monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Quvvat
* Zaryad miqdori
* Tizim holati

### ⚡ Markazlashgan elektr ta’minoti

Markazlashgan elektr ta’minoti monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Chastota
* Quvvat
* Tizim holati

### ⛽ Dizel generatori

Dizel generatori monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Yoqilg‘i miqdori
* Quvvat
* Tizim holati

### 🏭 Elektr yuklanmasi

Elektr yuklanmasi monitoring moduli quyidagi parametrlarni o‘z ichiga oladi:

* Tok
* Kuchlanish
* Aktiv quvvat
* Reaktiv quvvat
* Tizim holati

---

## Mashinali o‘qitish

Loyihada energetik tizim parametrlarini prognozlash uchun mashinali o‘qitish modellari qo‘llaniladi.

Tizimda ikkita asosiy mashinali o‘qitish yondashuvi ishlatiladi:

* **ADAM**
* **XGBoost**

O‘qitilgan modellar `ml_models/` katalogida saqlanadi va Django web-ilovasi tomonidan prognozlarni shakllantirish uchun foydalaniladi.

### Prognozlash muddatlari

| Prognoz | Vaqt oralig‘i |
| ------- | ------------- |
| 1 soat  | `1h`          |
| 1 kun   | `1day`        |
| 5 kun   | `5day`        |

Prognozlash tizimi quyidagi natijalarni taqdim etadi:

* Haqiqiy qiymatlar
* Prognoz qilingan qiymatlar
* Aniqlik
* MAE
* RMSE

---

## Repository strukturasi

```text id="5zj8fp"
.
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── core/
│   ├── __init__.py
│   ├── models.py
│   ├── views.py
│   ├── urls.py
│   └── ml_utils.py
│
├── ml_models/
│   ├── adam/
│   │   └── ...
│   │
│   └── xgboost/
│       └── ...
│
├── static/
│   └── ...
│
├── templates/
│   └── ...
│
├── manage.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## O‘rnatish

Repository'ni klon qilish:

```bash id="m6lqrx"
git clone https://github.com/aaotemirov/Energiya_monitoringi.git
cd Energiya_monitoringi
```

Virtual muhit yaratish:

```powershell id="9r2z0m"
python -m venv venv
```

Virtual muhitni faollashtirish:

```powershell id="n9k7wx"
venv\Scripts\activate
```

Kerakli kutubxonalarni o‘rnatish:

```powershell id="c5d8kl"
pip install -r requirements.txt
```

---

## Django konfiguratsiyasi

Ma’lumotlar bazasi migratsiyalarini bajarish:

```powershell id="1n4t0p"
python manage.py migrate
```

Administrator foydalanuvchisini yaratish:

```powershell id="7r3k5a"
python manage.py createsuperuser
```

Django serverini ishga tushirish:

```powershell id="q8z2lm"
python manage.py runserver
```

Ilovaga quyidagi manzil orqali kirish mumkin:

```text id="2h9v4x"
http://127.0.0.1:8000/
```

---

## Monitoring

Web-ilova turli energetik tizimlarning holatini monitoring qilish va ularning asosiy parametrlarini ko‘rish imkonini beradi.

Monitoring tizimi quyidagi tuzilishga ega:

```text id="7a3p9x"
Energiya monitoring tizimi
│
├── Quyosh elektr ta’minoti
│   ├── Tok
│   ├── Kuchlanish
│   ├── Radiatsiya
│   ├── Chang
│   ├── Harorat
│   ├── Quvvat
│   └── Holat
│
├── Shamol elektr ta’minoti
│   ├── Tok
│   ├── Kuchlanish
│   ├── Shamol tezligi
│   ├── Shamol yo‘nalishi
│   ├── Quvvat
│   └── Holat
│
├── Akkumulyator batareyasi
│   ├── Tok
│   ├── Kuchlanish
│   ├── Quvvat
│   ├── Zaryad miqdori
│   └── Holat
│
├── Markazlashgan elektr ta’minoti
│   ├── Tok
│   ├── Kuchlanish
│   ├── Chastota
│   ├── Quvvat
│   └── Holat
│
├── Dizel generatori
│   ├── Tok
│   ├── Kuchlanish
│   ├── Yoqilg‘i miqdori
│   ├── Quvvat
│   └── Holat
│
└── Elektr yuklanmasi
    ├── Tok
    ├── Kuchlanish
    ├── Aktiv quvvat
    ├── Reaktiv quvvat
    └── Holat
```

---

## Prognozlash

Prognozlash funksiyalari `core/ml_utils.py` faylida amalga oshirilgan.

Tizim tanlangan energetik tizim va prognozlash muddatiga mos mashinali o‘qitish modelini aniqlaydi.

Qo‘llab-quvvatlanadigan tizimlar:

```text id="4w2z6n"
Quyosh        → QETM
Shamol        → SHETM
Akkumulyator  → AB
Markazlashgan → METM
Dizel         → DG
Yuklanma      → Yuklanma
```

Har bir energetik tizim uchun mos o‘qitilgan model yuklanadi va prognoz natijasi shakllantiriladi.

---

## Model natijalarini baholash

Mashinali o‘qitish modellarining ishlash samaradorligini baholash uchun bir nechta ko‘rsatkichlardan foydalaniladi.

### Aniqlik (Accuracy)

Modelning prognoz qilishdagi umumiy aniqligini ifodalaydi.

### MAE

**MAE (Mean Absolute Error)** — haqiqiy va prognoz qilingan qiymatlar orasidagi absolyut xatoliklarning o‘rtacha qiymati.

### RMSE

**RMSE (Root Mean Square Error)** — prognoz xatoliklarini kvadratik shaklda baholovchi ko‘rsatkich bo‘lib, katta xatolarga ko‘proq og‘irlik beradi.

---

## Asosiy imkoniyatlar

* Energetik tizimlarni web orqali monitoring qilish
* Bir nechta energetik tizimlarni birgalikda kuzatish
* Energiya parametrlarini tahlil qilish
* Haqiqiy qiymatlarni ko‘rsatish
* Prognoz qilingan qiymatlarni ko‘rsatish
* Mashinali o‘qitish asosida prognozlash
* ADAM modeli asosida prognozlash
* XGBoost modeli asosida prognozlash
* 1 soatlik prognoz
* 1 kunlik prognoz
* 5 kunlik prognoz
* Model aniqligini baholash
* MAE hisoblash
* RMSE hisoblash
* Django autentifikatsiyasi
* Himoyalangan web-sahifalar
* Modulli mashinali o‘qitish tizimi
* Turli energetik tizimlar uchun alohida o‘qitilgan modellar

---

## Texnologiyalar

**Dasturlash tili**

* Python

**Web-framework**

* Django

**Mashinali o‘qitish**

* XGBoost
* ADAM
* Scikit-learn

**Ma’lumotlar bazasi**

* SQLite

**Frontend**

* HTML
* CSS
* JavaScript

**Model formati**

* Pickle (`.pkl`)

---

## Tizimning ishlash jarayoni

Tizimning umumiy ishlash jarayoni:

```text id="9q1w7s"
Energetik tizim
       │
       ▼
Sensor parametrlari
       │
       ▼
Ma’lumotlarni qayta ishlash
       │
       ▼
Mashinali o‘qitish modeli
       │
       ├───────────────┐
       ▼               ▼
     ADAM           XGBoost
       │               │
       └───────┬───────┘
               ▼
           Prognoz
               │
               ▼
       Modelni baholash
        │      │      │
        ▼      ▼      ▼
     Accuracy MAE    RMSE
               │
               ▼
        Django web-ilovasi
               │
               ▼
      Monitoring va tahlil
```

---

## Loyiha holati

Loyiha ishlab chiqish va takomillashtirish bosqichida.

Kelgusida quyidagi imkoniyatlarni qo‘shish rejalashtirilishi mumkin:

* Qo‘shimcha energetik parametrlarni monitoring qilish
* Yangi prognozlash modellarini qo‘shish
* Grafik va vizualizatsiya imkoniyatlarini kengaytirish
* Real vaqt rejimida sensor ma’lumotlarini qabul qilish
* Modellarni baholashning qo‘shimcha usullarini joriy qilish
* Qo‘shimcha prognozlash muddatlarini qo‘shish
* Energiya boshqaruv tizimi funksiyalarini kengaytirish

---

## Muallif

**Azizbek Temirov**

GitHub: **aaotemirov**

---

## Iqtibos

Agar ushbu loyiha ilmiy tadqiqot yoki akademik ishda foydalanilsa, repository'ga quyidagicha iqtibos keltirish mumkin:

```bibtex id="8p2x6m"
@misc{temirov_energy_monitoring,
  author       = {Azizbek Temirov},
  title        = {Mashinali o‘qitish asosida Energiya Monitoring Tizimi},
  year         = {2026},
  howpublished = {\url{https://github.com/aaotemirov/Energiya_monitoringi}}
}
```

---

## Litsenziya

Ushbu loyiha hozirda tadqiqot va ishlab chiqish maqsadlarida foydalanilmoqda.

Litsenziyalash bo‘yicha batafsil ma’lumot repository'dagi tegishli fayllarda keltiriladi.
