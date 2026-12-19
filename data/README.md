# Dokumentasi Sumber Data (`data/`)

Seluruh data dalam proyek **Sistem Peringatan Dini Risiko Karhutla Indonesia** berasal dari sumber terbuka resmi dan dapat ditelusuri ulang. Folder `data/raw/` tidak disimpan di GitHub agar ukuran repositori tetap ringan, sedangkan seluruh data referensi di `data/reference/` ikut dilacak di repositori.

## 1. Titik Panas (Hotspot) Satelit — NASA FIRMS VIIRS 375 m
- **File lokal:** `data/raw/daily_province.csv` (dan `monthly_province.csv` opsional untuk EDA)
- **Sumber:** Kaggle — *Indonesia Fire Hotspots (NASA FIRMS, daily)* (`https://www.kaggle.com/datasets/danielaijdkx/indonesia-fire-hotspots-nasa-firms`), lisensi **CC BY 4.0**.
- **Catatan penggunaan:** Hanya memakai kolom `hotspots_snpp` (sensor **VIIRS Suomi NPP**, konsisten sejak `2012-01-20` s/d cutoff `2026-11-02`). Kolom `hotspots_noaa20` tidak digunakan untuk pelatihan karena baru beroperasi pada tahun 2018.

## 2. Cuaca Harian Historis & Prakiraan Live — Open-Meteo
- **File lokal:** `data/raw/weather_daily_provinces.csv` (`2012-01-01` s/d `2026-11-05`, 34/34 provinsi)
- **Sumber:** [Open-Meteo Archive API](https://archive-api.open-meteo.com/v1/archive) untuk pelatihan dan [Open-Meteo Forecast API](https://api.open-meteo.com/v1/forecast) untuk prakiraan 7 hari *live* di aplikasi web.
- **Variabel:** `precipitation_sum`, `temperature_2m_max`, `relative_humidity_2m_mean`, dan `wind_speed_10m_max`.

## 3. Indeks Iklim Global (ENSO) — NOAA CPC ONI
- **File lokal:** `data/reference/oni_monthly.csv` (`2011-01` s/d `2026-10`)
- **Sumber:** Oceanic Niño Index (ONI) bulanan resmi dari [NOAA Climate Prediction Center](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt).

## 4. Karakteristik Lahan Gambut & Luas Wilayah Provinsi
- **File lokal:** `data/reference/provinces_metadata.csv` (34 provinsi, selaras dengan batas administrasi pra-pemekaran dataset FIRMS 2012–2026)
- **Sumber luas lahan gambut (`peat_area_ha`):**
  - Peta Lahan Gambut Indonesia skala 1:50.000 edisi 2019 oleh **BBSDLP Kementerian Pertanian RI**, yang dipublikasikan secara ilmiah oleh Anda, M., Ritung, S., Suryani, E., Sukarman, Hikmat, M., Yatno, E., Mulyani, A., Subandiono, R. E., Suratman, & Husnain (2021), *"Revisiting tropical peatlands in Indonesia: Semi-detailed mapping, extent and depth distribution assessment"*, *Geoderma*, 402, 115235 ([doi:10.1016/j.geoderma.2021.115235](https://doi.org/10.1016/j.geoderma.2021.115235)).
  - Kompilasi rincian per provinsi (dalam hektar) merujuk pada tabel luasan lahan gambut resmi BBSDLP 2019 / Pantau Gambut (provinsi dengan gambut ≥50 cm di Sumatra, Kalimantan, Papua, dan Sulawesi).
  - *Catatan skala:* Lima provinsi di Sumatra dengan sebaran gambut lebih kecil (Sumatera Barat, Lampung, Kepulauan Bangka Belitung, Kepulauan Riau, Bengkulu) menggunakan data sebaran fisik/kesesuaian lahan gambut BBSDLP.
- **Sumber luas wilayah daratan provinsi (`land_area_km2`):**
  - **Badan Pusat Statistik (BPS) / Kementerian Dalam Negeri** — *Luas Daerah dan Jumlah Pulau Menurut Provinsi* (km², format 34 provinsi sebelum pemekaran 4 provinsi baru di Papua akhir 2022 agar konsisten 1-to-1 dengan `daily_province.csv`).
- **Rumus turunan (terverifikasi otomatis):**
  ```text
  peat_share_pct   = round(peat_area_ha / (land_area_km2 * 100) * 100, 2)
                   = round(peat_area_ha / land_area_km2, 2)
  is_peat_province = 1 jika peat_area_ha > 0, selainnya 0
  ```
- **Koordinat representatif (`lat`, `lon`):** Titik tengah/representatif tiap provinsi yang dipakai sebagai lokasi query Open-Meteo dan fitur lokasi spasial.

## 5. Peta Batas Provinsi (GeoJSON)
- **File lokal:** `data/reference/indonesia_provinces.geojson` (34 fitur)
- **Sumber:** Diunduh oleh `src/download_reference_data.ps1` dari repositori terbuka `ans-4175/peta-indonesia-geojson`, berbasis **Peta Dasar BAKOSURTANAL / Badan Informasi Geospasial (BIG) skala 1:250.000**. Nama properti `province` dinormalisasi agar cocok 1-to-1 dengan `daily_province.csv`.
