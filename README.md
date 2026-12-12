# Sistem Peringatan Dini Risiko Karhutla Indonesia (7 Hari Ke Depan)

Prototipe aplikasi **Prediksi Risiko Kebakaran Hutan dan Lahan (Karhutla) 7 Hari Ke Depan di Indonesia** berbasis data hotspot **NASA FIRMS (VIIRS 375 m)**, data cuaca **Open-Meteo**, indeks iklim **ENSO (ONI)**, dan indikator lahan gambut menggunakan **XGBoost** dan **Random Forest**.

- **Mata Kuliah:** COMP6065001 — Artificial Intelligence (BINUS University)
- **Topik SDG:** #13 Climate Action — *Forest and peatland fires*
- **Tim:** Dixon Edward, Jonathan Yauri, Benaya Christandena Alfa

## Struktur Proyek

```text
Karhutla_AI/
├── data/            # Dataset olahan, GeoJSON provinsi, & dokumentasi sumber data
├── models/          # Artefak model terlatih & metadata fitur
├── notebooks/       # Notebook Google Colab (EDA, feature engineering, training, ablasi)
├── src/             # Modul preprocessing, feature engineering, & inferensi
├── app.py           # Aplikasi web Streamlit + Folium
├── requirements.txt
└── README.md
```

## Sumber Data

1. **Hotspot Satelit:** *Indonesia Fire Hotspots (NASA FIRMS, daily)* — Kaggle (`danielaijdkx/indonesia-fire-hotspots-nasa-firms`), deteksi sensor VIIRS 375 m per provinsi sejak 2012 (lisensi CC BY 4.0).
2. **Cuaca Historis & Prakiraan Live:** [Open-Meteo API](https://open-meteo.com/) (curah hujan, suhu maksimum, kelembaban relatif, kecepatan angin).
3. **Indeks Iklim Global:** Oceanic Niño Index (ONI) bulanan dari NOAA Climate Prediction Center.
4. **Indikator Lahan Gambut:** Proporsi/status kerentanan lahan gambut per provinsi di Indonesia.

## Cara Menjalankan (Instruction Manual)

1. Buat dan aktifkan virtual environment Python, lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
