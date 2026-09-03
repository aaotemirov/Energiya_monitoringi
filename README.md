# Energiya Monitoring Tizimi

**Energiya tizimlarini monitoring qilish, holatini baholash va mashinali o‘qitish asosida prognozlash uchun dasturiy platforma.**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-Web%20Framework-green.svg)](https://www.djangoproject.com/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-ADAM%20%7C%20XGBoost-orange.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](#license)

---

## 1. Loyiha haqida

**Energiya Monitoring Tizimi** — elektr energetika tizimlarining asosiy parametrlarini kuzatish, qayta ishlash, tahlil qilish va kelajakdagi qiymatlarini mashinali o‘qitish algoritmlari yordamida prognozlashga mo‘ljallangan dasturiy platforma.

Tizim Python va Django texnologiyalari asosida ishlab chiqilgan bo‘lib, foydalanuvchi uchun web-interfeys orqali energetik obyektlarning holatini ko‘rish va monitoring qilish imkonini beradi.

Loyihada quyidagi asosiy energetik tizimlar modellashtiriladi:

* Quyosh elektr ta’minoti tizimi — **QETM**
* Shamol elektr ta’minoti tizimi — **SHETM**
* Akkumulyator batareyasi — **AB**
* Markazlashgan elektr ta’minoti — **METM**
* Dizel generatori — **DG**
* Elektr yuklanmasi — **Yuklanma**

---

## 2. Loyihaning asosiy maqsadi

Loyihaning asosiy maqsadi elektr energetika tizimlaridan olinadigan parametrlarni yagona dasturiy muhitda monitoring qilish va ushbu ma’lumotlar asosida tizimning kelajakdagi holatini prognozlash imkonini beruvchi platformani yaratishdan iborat.

Asosiy vazifalar:

1. Energetik tizimlardan olinadigan ma’lumotlarni qayta ishlash;
2. Asosiy elektr parametrlarini monitoring qilish;
3. Energetik tizimlarning joriy holatini baholash;
4. Mashinali o‘qitish modellaridan foydalanish;
5. Kelajak qiymatlarini prognozlash;
6. Prognoz natijalarini real qiymatlar bilan taqqoslash;
7. Model aniqligini baholash;
8. Monitoring natijalarini web-interfeys orqali taqdim etish.

---

## 3. Tizim arxitekturasi

Loyiha quyidagi umumiy ishlash ketma-ketligi asosida tashkil etilgan:

```text
Energetik tizimlar
       │
       ▼
Ma'lumotlarni yig‘ish
       │
       ▼
Ma'lumotlarni qayta ishlash
       │
       ▼
Machine Learning modellari
       │
       ├── 1 soatlik prognoz
       ├── 1 kunlik prognoz
       └── 5 kunlik prognoz
       │
       ▼
Natijalarni baholash
       │
       ▼
Django Web Application
       │
       ▼
Foydalanuvchi interfeysi
```

---

## 4. Monitoring qilinadigan tizimlar

### 4.1. Quyosh elektr ta’minoti tizimi — QETM

Quyosh elektr ta’minoti tizimi uchun quyidagi parametrlar monitoring qilinadi:

* Tok;
* Kuchlanish;
* Quyosh radiatsiyasi;
* Chang miqdori;
* Harorat;
* Quvvat;
* Tizim holati.

### 4.2. Shamol elektr ta’minoti tizimi — SHETM

Monitoring qilinadigan parametrlar:

* Tok;
* Kuchlanish;
* Shamol tezligi;
* Shamol yo‘nalishi;
* Quvvat;
* Tizim holati.

### 4.3. Akkumulyator batareyasi — AB

Monitoring qilinadigan parametrlar:

* Tok;
* Kuchlanish;
* Quvvat;
* Zaryad miqdori;
* Batareya holati.

### 4.4. Markazlashgan elektr ta’minoti — METM

Monitoring qilinadigan parametrlar:

* Tok;
* Kuchlanish;
* Chastota;
* Quvvat;
* Tizim holati.

### 4.5. Dizel generatori — DG

Monitoring qilinadigan parametrlar:

* Tok;
* Kuchlanish;
* Yoqilg‘i miqdori;
* Quvvat;
* Generator holati.

### 4.6. Elektr yuklanmasi

Yuklanma tizimi uchun:

* Tok;
* Kuchlanish;
* Aktiv quvvat;
* Reaktiv quvvat;
* Yuklanma holati.

---

## 5. Machine Learning

Loyihada energetik parametrlarni prognozlash uchun mashinali o‘qitish modellari qo‘llanilgan.

Asosiy modellar:

* **ADAM**
* **XGBoost**

Prognozlash uchta vaqt oralig‘ida amalga oshiriladi:

| Prognoz oralig‘i | Maqsad                   |
| ---------------- | ------------------------ |
| 1 soat           | Qisqa muddatli prognoz   |
| 1 kun            | O‘rta muddatli prognoz   |
| 5 kun            | Uzoqroq muddatli prognoz |

Model natijalari real qiymatlar bilan taqqoslanib, prognoz sifati baholanadi.

---

## 6. Modelni baholash

Loyihada prognozlash sifatini baholash uchun quyidagi ko‘rsatkichlardan foydalaniladi:

### Accuracy

Model tomonidan berilgan prognozning aniqlik darajasini ifodalash uchun foydalaniladi.

### MAE — Mean Absolute Error

O‘rtacha absolyut xatolik:

```text
MAE = (1/n) Σ |yᵢ − ŷᵢ|
```

### RMSE — Root Mean Square Error

O‘rtacha kvadratik xatolikning ildizi:

```text
RMSE = √[(1/n) Σ(yᵢ − ŷᵢ)²]
```

Bu ko‘rsatkichlar yordamida turli modellar va prognoz vaqt oralig‘ining samaradorligini taqqoslash mumkin.

---

## 7. Dasturiy ta’minot

Loyiha quyidagi texnologiyalar asosida ishlab chiqilgan:

| Texnologiya      | Vazifasi                              |
| ---------------- | ------------------------------------- |
| Python           | Asosiy dasturlash tili                |
| Django           | Web-ilova va server qismi             |
| Machine Learning | Prognozlash va tahlil                 |
| ADAM             | ML modeli                             |
| XGBoost          | ML modeli                             |
| SQLite           | Ma’lumotlar bazasi                    |
| HTML/CSS         | Foydalanuvchi interfeysi              |
| Pickle           | Tayyor ML modellarini saqlash/yuklash |

---

## 8. Repository tuzilishi

```text
Energiya_monitoringi/
│
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── core/
│   ├── views.py
│   ├── ml_utils.py
│   ├── models.py
│   └── ...
│
├── ml_models/
│   ├── 1h/
│   ├── 1day/
│   └── 5day/
│
├── static/
│
├── templates/
│
├── manage.py
├── requirements.txt
├── .gitignore
└── README.md
```

> `venv/`, `db.sqlite3`, `.env` va boshqa lokal/konfidensial fayllar repositoryga kiritilmasligi kerak.

---

## 9. O‘rnatish

Repositoryni yuklab olish:

```bash
git clone https://github.com/aaotemirov/Energiya_monitoringi.git
cd Energiya_monitoringi
```

Virtual muhit yaratish:

```bash
python -m venv venv
```

Windows:

```powershell
venv\Scripts\activate
```

Kerakli kutubxonalarni o‘rnatish:

```bash
pip install -r requirements.txt
```

Ma’lumotlar bazasini sozlash:

```bash
python manage.py migrate
```

Serverni ishga tushirish:

```bash
python manage.py runserver
```

Web-ilova odatda quyidagi manzilda ishga tushadi:

```text
http://127.0.0.1:8000/
```

---

## 10. ML modellari

Model fayllari `ml_models/` katalogida saqlanadi.

Ularning vazifasi energetik tizimlarning tegishli parametrlarini turli vaqt oralig‘ida prognozlashdan iborat.

Dastur modelni yuklash va natijalarni qaytarish jarayonida:

```text
Real qiymat
      │
      ▼
ML Model
      │
      ▼
Prognoz qiymat
      │
      ├── Accuracy
      ├── MAE
      └── RMSE
```

ketma-ketligidan foydalanadi.

---

## 11. Energetik tizimlar va parametrlar

| Tizim    | Asosiy parametrlar                                         |
| -------- | ---------------------------------------------------------- |
| QETM     | Tok, kuchlanish, radiatsiya, chang, harorat, quvvat, holat |
| SHETM    | Tok, kuchlanish, shamol tezligi, yo‘nalishi, quvvat, holat |
| AB       | Tok, kuchlanish, quvvat, zaryad miqdori, holat             |
| METM     | Tok, kuchlanish, chastota, quvvat, holat                   |
| DG       | Tok, kuchlanish, yoqilg‘i, quvvat, holat                   |
| Yuklanma | Tok, kuchlanish, quvvat, reaktiv quvvat, holat             |

---

## 12. Ilmiy tadqiqotlarda foydalanish

Ushbu repository ilmiy maqolalarda quyidagi yo‘nalishlarda manba sifatida keltirilishi mumkin:

* energetika tizimlarini monitoring qilish;
* qayta tiklanuvchi energiya manbalarini monitoring qilish;
* elektr yuklanmasini prognozlash;
* energetik parametrlarni mashinali o‘qitish yordamida bashoratlash;
* XGBoost asosida energetik prognozlash;
* qisqa va o‘rta muddatli energetik prognozlash;
* elektr ta’minoti tizimlarining holatini baholash;
* energetik monitoringning raqamli platformalari.

---

# 13. Citation

Agar ushbu repository yoki undagi dasturiy yechimlar ilmiy maqola, dissertatsiya, konferensiya materiali yoki boshqa ilmiy ishda foydalanilsa, quyidagi shaklda havola berish tavsiya etiladi.

### GitHub citation

**Temirov, A. (2026). Energiya Monitoring Tizimi. GitHub.**

Repository:

```text
https://github.com/aaotemirov/Energiya_monitoringi
```

### BibTeX

```bibtex
@software{temirov_energiya_monitoringi_2026,
  author       = {Temirov, Azizbek},
  title        = {Energiya Monitoring Tizimi},
  year         = {2026},
  publisher    = {GitHub},
  organization = {aaotemirov},
  url          = {https://github.com/aaotemirov/Energiya_monitoringi},
  version      = {1.0.0}
}
```

### APA

```text
Temirov, A. (2026). Energiya Monitoring Tizimi
(Version 1.0.0) [Computer software]. GitHub.
https://github.com/aaotemirov/Energiya_monitoringi
```

---

# 14. DOI orqali ilmiy citation

Ilmiy maqolalarda repositoryga **DOI orqali citation olish** uchun GitHub repositoryni Zenodo orqali arxivlash tavsiya etiladi.

Tavsiya etiladigan jarayon:

```text
GitHub Repository
       │
       ▼
GitHub Release
       │
       ▼
Zenodo
       │
       ▼
DOI
       │
       ▼
Ilmiy maqola / Dissertatsiya
```

DOI yaratilgandan so‘ng ushbu README ichiga DOI badge va DOI orqali citation ma’lumotlarini qo‘shish mumkin.

### DOI

```text
DOI: To be assigned by Zenodo
```

> DOI yaratilmaguncha soxta DOI ko‘rsatmaslik kerak. Zenodo orqali repository arxivlangandan keyin berilgan haqiqiy DOI shu yerga joylashtiriladi.

---

# 15. Versioning

Ilmiy tadqiqotlarda natijalarni qayta ishlab chiqish imkoniyatini ta’minlash uchun versiyalarni Git tag/release orqali saqlash tavsiya etiladi.

Masalan:

```text
v1.0.0 — Initial research release
v1.1.0 — Model improvements
v1.2.0 — Monitoring improvements
v2.0.0 — Major system update
```

Maqolada aynan foydalanilgan versiya ko‘rsatilishi kerak.

Masalan:

```text
Energiya Monitoring Tizimi, Version 1.0.0
```

---

# 16. Reproducibility

Ilmiy natijalarni qayta ishlab chiqish uchun quyidagilarni ko‘rsatish tavsiya etiladi:

* Python versiyasi;
* foydalanilgan kutubxonalar;
* ML model turi;
* model versiyasi;
* prognoz oralig‘i;
* baholash metrikalari;
* ma’lumotlar to‘plami versiyasi;
* Git commit yoki GitHub Release versiyasi.

Shu sababli repositoryda tajriba natijalarini ma’lum bir Git versiyasi bilan bog‘lash mumkin.

---

# 17. Ilmiy maqolada tavsiya etiladigan citation

Maqolada quyidagicha yozish mumkin:

> The source code and implementation of the proposed energy monitoring and forecasting system are publicly available in the GitHub repository maintained by Temirov [1].

Adabiyotlar ro‘yxatida:

```text
[1] A. Temirov, "Energiya Monitoring Tizimi,"
GitHub repository, 2026.
Available: https://github.com/aaotemirov/Energiya_monitoringi
```

DOI olingandan keyin esa [1] manbada GitHub URL o‘rniga yoki unga qo‘shimcha ravishda **DOI** ko‘rsatiladi.

---

# 18. Muallif

**Azizbek Temirov**

GitHub:
https://github.com/aaotemirov

Repository:
https://github.com/aaotemirov/Energiya_monitoringi

---

# 19. License

Ushbu repository uchun foydalanish shartlari loyiha muallifi tomonidan belgilanadi.

Agar loyiha ochiq kod sifatida tarqatilsa, tegishli open-source litsenziyani (`MIT`, `Apache-2.0` va boshqalar) alohida `LICENSE` fayli orqali ko‘rsatish tavsiya etiladi.

---

## 20. Acknowledgement

Ushbu loyiha energetik tizimlarni monitoring qilish, ma’lumotlarni qayta ishlash va mashinali o‘qitish asosida prognozlash masalalarini tadqiq qilish maqsadida ishlab chiqilgan.

---

**Project status:** Research / Academic Project

**Repository:** `aaotemirov/Energiya_monitoringi`

**Version:** `1.0.0`

**Year:** `2026`
