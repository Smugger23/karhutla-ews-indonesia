# Sistem Peringatan Dini Risiko Karhutla Indonesia (7 Hari Ke Depan)

Aplikasi web berbasis **Streamlit + Folium + Plotly** untuk **Prediksi Probabilistik Risiko Kebakaran Hutan dan Lahan (Siaga Karhutla) 7 Hari Ke Depan** di seluruh **34 provinsi Indonesia** menggunakan model **XGBoost** terlatih pada data hotspot satelit **NASA FIRMS (VIIRS 375 m)**, cuaca **Open-Meteo**, indeks iklim **ENSO (ONI NOAA)**, dan kerentanan **lahan gambut**.

- **Mata Kuliah:** COMP6065001 — Artificial Intelligence (BINUS University Alam Sutera)
- **Topik SDG:** #13 Climate Action — *Forest and peatland fires*
- **Dosen Pembimbing:** Fiqri Ramadhan Tambunan, S.Kom., M.Kom.
- **Tim:** Dixon Edward, Jonathan Yauri, Benaya Christandena Alfa

---

## Ringkasan Hasil Evaluasi Model (Opsi 2B — Data Uji Kronologis, 27.370 baris)

| Model | Accuracy | Precision Siaga | Recall Siaga | F1 Siaga | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Persistensi | 91,49% | 74,48% | 73,45% | 0,7396 | — | — |
| Random Forest (`thr=0.42`) | 92,96% | 79,18% | 77,63% | 0,7839 | 0,9652 | 0,8746 |
| **XGBoost (`thr=0.44`) — Terpilih** | **93,20%** | **80,64%** | **77,18%** | **0,7887** | **0,9677** | **0,8828** |

- **Ambang Definisi Siaga (`T_siaga`):** Kuantil ke-85 pada data latih (> 131 hotspot VIIRS terakumulasi dalam 7 hari ke depan).
- **Tingkat Peringatan Operasional 3 Warna:**
  - 🟢 **Rendah / Aman:** `P(Siaga) < 30%`
  - 🟡 **Sedang / Waspada:** `30% ≤ P(Siaga) < 44%`
  - 🔴 **Tinggi / Siaga:** `P(Siaga) ≥ 44%`
- **Uji Ablasi:** Seluruh 4 kelompok fitur (**Riwayat Hotspot/Lag**, **Cuaca & Kekeringan**, **Musim & ENSO**, dan **Karakteristik Wilayah/Gambut**) terbukti berkontribusi positif terhadap performa model.

---

## Fitur Aplikasi Web (4 Tab)

1. **🗺️ Peta Peringatan Dini Nasional:** Peta *choropleth* Folium interaktif 34 provinsi, 4 kartu KPI nasional, prakiraan cuaca *live* Open-Meteo 7 hari (dengan *fallback* snapshot otomatis jika *offline*), tabel prioritas pengawasan + rekomendasi mitigasi per provinsi, serta ekspor CSV.
2. **📊 Detail Provinsi & Tren Historis:** *Gauge* probabilitas Siaga, ringkasan pemicu risiko dominan, grafik prakiraan cuaca 7 hari ke depan (Open-Meteo), serta tren historis bulanan hotspot vs curah hujan dan pola musiman kemarau/hujan.
3. **🎛️ Simulator Skenario ("What-If"):** Uji sensitivitas model secara *real-time* menggunakan *slider* Bulan, Indeks ONI (El Niño/La Niña), curah hujan harian/7h/30h, *dry spell*, suhu maksimum, kelembaban, kecepatan angin, dan hotspot 7 hari terakhir (beserta 3 *preset* cepat).
4. **📈 Evaluasi Model & Uji Ablasi:** Tabel & grafik perbandingan model vs *baseline*, uji ablasi 4 kelompok fitur, *Top-15 Permutation Feature Importance*, analisis galat per musim & klaster gambut, serta galeri visualisasi EDA & evaluasi.

---

## Struktur Proyek

```text
Karhutla_AI/
├── .streamlit/
│   └── config.toml                 # Tema & konfigurasi server Streamlit
├── data/
│   ├── reference/                  # GeoJSON 34 provinsi, metadata gambut, ONI, snapshot state & tren bulanan
│   └── README.md
├── figures/                        # 5 grafik PNG hasil EDA, Confusion Matrix, Ablasi & Feature Importance
├── models/
│   ├── best_model.joblib           # Model XGBoost terlatih (28 fitur kausal)
│   └── model_metadata.json         # Parameter, threshold, metrik evaluasi uji, ablasi, & analisis galat
├── notebooks/
│   └── 01_train_and_evaluate.ipynb # Notebook Google Colab (EDA, feature engineering, training, ablasi)
├── src/
│   ├── download_reference_data.ps1 # Skrip unduh GeoJSON, NOAA ONI, dan metadata provinsi
│   ├── download_weather.ps1        # Skrip unduh cuaca historis Open-Meteo 34 provinsi
│   ├── features.py                 # Rekayasa 28 fitur kausal, split kronologis, & metrik evaluasi
│   └── inference.py                # Mesin inferensi, fetch batch Open-Meteo live, & simulator skenario
├── app.py                          # Aplikasi web utama Streamlit + Folium + Plotly
├── requirements.txt                # Daftar dependensi Python
└── README.md                       # Dokumentasi & Instruction Manual
```

---

## Sumber Data

1. **Hotspot Satelit:** *Indonesia Fire Hotspots (NASA FIRMS, daily)* — Kaggle (`danielaijdkx/indonesia-fire-hotspots-nasa-firms`), deteksi sensor VIIRS Suomi NPP 375 m per provinsi sejak Januari 2012 (lisensi CC BY 4.0).
2. **Cuaca Historis & Prakiraan Live:** [Open-Meteo API](https://open-meteo.com/) (curah hujan, suhu maksimum, kelembaban relatif rata-rata, dan kecepatan angin maksimum).
3. **Indeks Iklim Global:** Oceanic Niño Index (ONI) bulanan resmi dari NOAA Climate Prediction Center.
4. **Indikator Lahan Gambut:** Proporsi dan status kerentanan lahan gambut per provinsi di Indonesia.

---

## Panduan Penggunaan & Deploy (Instruction Manual)

### A. Menjalankan Secara Lokal

1. Pastikan **Python 3.10–3.12** terpasang di komputer, lalu masuk ke folder proyek:
   ```bash
   cd Karhutla_AI
   ```
2. Buat *virtual environment* (opsional tapi disarankan) dan pasang seluruh dependensi:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```
4. Buka alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).

### B. Deploy Online Gratis di Streamlit Community Cloud

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan masuk menggunakan akun GitHub.
2. Klik **Create app** → pilih **Deploy a public app from GitHub**.
3. Isi konfigurasi berikut:
   - **Repository:** `Smugger23/karhutla-ews-indonesia`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** — dalam ±1–2 menit aplikasi langsung aktif dan dapat diakses melalui link publik oleh dosen maupun penguji tanpa perlu instalasi apa pun.
