import streamlit as st

st.set_page_config(
    page_title="Peringatan Dini Risiko Karhutla Indonesia",
    page_icon="🔥",
    layout="wide",
)

st.title("Sistem Peringatan Dini Risiko Karhutla Indonesia — 7 Hari Ke Depan")
st.caption(
    "Berbasis data hotspot NASA FIRMS (VIIRS 375 m), cuaca Open-Meteo, indeks ENSO (ONI), dan indikator lahan gambut."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ Peta Peringatan Dini",
        "📊 Detail Provinsi",
        "🎛️ Simulator Skenario",
        "📈 Evaluasi Model",
    ]
)

with tab1:
    st.subheader("Peta Risiko Karhutla Nasional (7 Hari Ke Depan)")
    st.info("Placeholder MVP: Peta choropleth Folium & prakiraan cuaca live Open-Meteo akan dihubungkan di tahap integrasi model.")

with tab2:
    st.subheader("Analisis Tren & Pemicu per Provinsi")
    st.info("Placeholder MVP: Grafik tren historis hotspot, curah hujan, dan probabilitas kelas risiko per provinsi.")

with tab3:
    st.subheader("Simulator Skenario Cuaca & El Niño")
    st.info("Placeholder MVP: Simulasi interaktif curah hujan, dry spell, suhu, dan indeks ONI.")

with tab4:
    st.subheader("Perbandingan Model & Uji Ablasi")
    st.info("Placeholder MVP: Perbandingan XGBoost, Random Forest, dan Baseline Persistensi serta confusion matrix.")
