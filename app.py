"""Streamlit + Folium web application for 7-day-ahead Indonesia Karhutla Early Warning System."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit_folium import st_folium

from src.inference import (
    ALERT_BG,
    ALERT_COLORS,
    ALERT_ORDER,
    ALERT_TEXT,
    MONTH_NAMES_ID,
    build_inference_table,
    fetch_live_open_meteo,
    load_artifacts,
    simulate_scenario,
)

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Karhutla EWS Indonesia | Peringatan Dini 7 Hari",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}
.hero-banner {
    background: linear-gradient(120deg, #0f172a 0%, #134e4a 60%, #0f766e 100%);
    padding: 1.35rem 1.6rem;
    border-radius: 14px;
    color: #f8fafc;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
}
.hero-banner h1 {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
}
.hero-banner p {
    margin: 0.35rem 0 0 0;
    font-size: 0.94rem;
    color: #cbd5e1;
}
.badge-sdg {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #ecfdf5;
    margin-bottom: 0.45rem;
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
}
.kpi-label {
    font-size: 0.8rem;
    color: #475569;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.22rem;
}
.alert-pill {
    display: inline-block;
    padding: 0.22rem 0.75rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
}
.action-box {
    background: #f8fafc;
    border-left: 4px solid #0f766e;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-top: 0.65rem;
    font-size: 0.9rem;
    color: #1e293b;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model XGBoost dan data referensi Indonesia...")
def get_artifacts() -> Dict[str, Any]:
    return load_artifacts(PROJECT_ROOT)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_live_weather(lat_lon_key: str, _state_df: pd.DataFrame) -> Any:
    return fetch_live_open_meteo(_state_df)


def make_alert_pill(level: str) -> str:
    bg = ALERT_BG.get(level, "#e2e8f0")
    fg = ALERT_TEXT.get(level, "#1e293b")
    label = {
        "Tinggi": "TINGGI / SIAGA",
        "Sedang": "SEDANG / WASPADA",
        "Rendah": "RENDAH / AMAN",
    }.get(level, level.upper())
    return '<span class="alert-pill" style="background:{};color:{};">{}</span>'.format(bg, fg, label)


def build_risk_gauge(prob_siaga: float, high_cut: float, title: str) -> go.Figure:
    """Create Plotly gauge showing P(Siaga) in percent."""
    pct = round(float(prob_siaga) * 100.0, 1)
    high_pct = round(float(high_cut) * 100.0, 1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 30, "color": "#0f172a"}},
            title={"text": title, "font": {"size": 14, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": "#0f172a", "thickness": 0.25},
                "bgcolor": "#ffffff",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 30], "color": "#bbf7d0"},
                    {"range": [30, high_pct], "color": "#fde68a"},
                    {"range": [high_pct, 100], "color": "#fecaca"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.85,
                    "value": high_pct,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def build_folium_map(
    base_geojson: Dict[str, Any],
    pred_df: pd.DataFrame,
    selected_provinces: set,
) -> folium.Map:
    """Render Folium choropleth map of 34 Indonesian provinces."""
    geo_copy = copy.deepcopy(base_geojson)
    lookup = pred_df.set_index("province").to_dict(orient="index")

    for feat in geo_copy.get("features", []):
        props = feat.get("properties", {})
        prov = props.get("province", "")
        row = lookup.get(prov)
        if row is not None:
            is_selected = prov in selected_provinces
            level = str(row["alert_level"])
            props["province_id"] = str(row["province_id"])
            props["island_group"] = str(row["island_group"])
            props["alert_level"] = level
            props["fill_color"] = ALERT_COLORS.get(level, "#94a3b8") if is_selected else "#cbd5e1"
            props["fill_opacity"] = 0.72 if is_selected else 0.18
            props["prob_str"] = "{:.1f}%".format(float(row["prob_pct"]))
            props["hotspot_7d_str"] = "{:,.0f} titik".format(float(row["hotspot_sum_7d"]))
            props["rain_7d_str"] = "{:.1f} mm".format(float(row["rain_sum_7d"]))
            props["dry_spell_str"] = "{:.0f} hari".format(float(row["dry_spell"]))
            props["temp_str"] = "{:.1f} °C".format(float(row["temp_max_7d"]))
            props["peat_str"] = "{:.1f}%".format(float(row["peat_share_pct"]))
        else:
            props["province_id"] = prov
            props["island_group"] = "-"
            props["alert_level"] = "Tidak Ada Data"
            props["fill_color"] = "#cbd5e1"
            props["fill_opacity"] = 0.25
            props["prob_str"] = "-"
            props["hotspot_7d_str"] = "-"
            props["rain_7d_str"] = "-"
            props["dry_spell_str"] = "-"
            props["temp_str"] = "-"
            props["peat_str"] = "-"

    m = folium.Map(location=[-2.2, 118.0], zoom_start=5, tiles="CartoDB positron", control_scale=True)

    folium.GeoJson(
        geo_copy,
        name="Risiko Karhutla 7 Hari",
        style_function=lambda feature: {
            "fillColor": feature["properties"]["fill_color"],
            "color": "#334155",
            "weight": 0.9,
            "fillOpacity": feature["properties"]["fill_opacity"],
        },
        highlight_function=lambda feature: {
            "weight": 2.5,
            "color": "#0f172a",
            "fillOpacity": 0.88,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "province_id",
                "island_group",
                "alert_level",
                "prob_str",
                "hotspot_7d_str",
                "rain_7d_str",
                "dry_spell_str",
                "peat_str",
            ],
            aliases=[
                "Provinsi:",
                "Wilayah:",
                "Status 7 Hari:",
                "Prob. Siaga:",
                "Hotspot 7h:",
                "Hujan 7h:",
                "Hari Kering:",
                "Lahan Gambut:",
            ],
            localize=True,
            sticky=True,
            style="background-color: #ffffff; color: #0f172a; font-family: sans-serif; font-size: 12px; padding: 8px; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.15);",
        ),
    ).add_to(m)

    legend_html = """
    <div style="
        position: fixed;
        bottom: 24px;
        left: 24px;
        z-index: 9999;
        background-color: rgba(255, 255, 255, 0.94);
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        color: #0f172a;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
    ">
      <div style="font-weight: 700; margin-bottom: 6px;">Tingkat Peringatan P(Siaga)</div>
      <div style="margin-bottom: 3px;"><span style="display:inline-block;width:12px;height:12px;background:#ef4444;border-radius:3px;margin-right:6px;"></span>Tinggi / Siaga (&ge; 44%)</div>
      <div style="margin-bottom: 3px;"><span style="display:inline-block;width:12px;height:12px;background:#f59e0b;border-radius:3px;margin-right:6px;"></span>Sedang / Waspada (30% &ndash; 44%)</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#22c55e;border-radius:3px;margin-right:6px;"></span>Rendah / Aman (&lt; 30%)</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def format_metric_cell(val: Any, is_pct: bool = True) -> str:
    if val is None or pd.isna(val):
        return "—"
    v = float(val)
    if is_pct:
        return "{:.2f}%".format(v * 100.0)
    return "{:+.4f}".format(v)


def main() -> None:
    artifacts = get_artifacts()
    model = artifacts["model"]
    metadata = artifacts["metadata"]
    state_df = artifacts["state_df"]
    trends_df = artifacts["trends_df"]
    geojson = artifacts["geojson"]

    cuts = metadata.get("alert_cuts", {"low_max": 0.30, "high_min": 0.44})
    high_cut = float(cuts.get("high_min", metadata.get("prob_threshold", 0.44)))

    st.markdown(
        """
        <div class="hero-banner">
            <span class="badge-sdg">SDG #13 Climate Action &bull; Forest &amp; Peatland Fires EWS</span>
            <h1>Sistem Peringatan Dini Risiko Karhutla Indonesia (7 Hari Ke Depan)</h1>
            <p>Prediksi probabilistik status <strong>Siaga Karhutla</strong> di 34 provinsi menggunakan XGBoost terlatih pada data hotspot satelit NASA FIRMS VIIRS 375 m, cuaca Open-Meteo, indeks El Ni&ntilde;o (ONI NOAA), dan kerentanan lahan gambut.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Pengaturan & Filter")
        use_live = st.toggle("Gunakan Cuaca Live (Open-Meteo)", value=True)
        if st.button("🔄 Segarkan Cuaca Live", use_container_width=True):
            cached_live_weather.clear()
            st.rerun()

        live_df = None
        live_status_msg = "Mode Snapshot Historis ({})".format(metadata.get("snpp_cutoff_date", "2026-11-02"))
        if use_live:
            lat_lon_key = "{}_{}".format(len(state_df), float(state_df["lat"].sum()))
            live_df, live_status_msg = cached_live_weather(lat_lon_key, state_df)

        pred_df, active_date, is_live_active = build_inference_table(
            state_df=state_df,
            model=model,
            metadata=metadata,
            live_weather_df=live_df,
            use_live_weather=use_live,
        )

        if is_live_active:
            st.success(live_status_msg)
        else:
            st.warning("{}\nMenggunakan snapshot baseline.".format(live_status_msg))

        island_options = ["Semua Pulau"] + sorted(pred_df["island_group"].dropna().unique().tolist())
        selected_island = st.selectbox("Filter Wilayah / Pulau", island_options, index=0)
        only_peat = st.checkbox("Hanya Provinsi Bergambut", value=False)

        filtered_df = pred_df.copy()
        if selected_island != "Semua Pulau":
            filtered_df = filtered_df[filtered_df["island_group"] == selected_island]
        if only_peat:
            filtered_df = filtered_df[filtered_df["is_peat_province"] == 1]

        if filtered_df.empty:
            filtered_df = pred_df.copy()
            st.info("Filter tidak menghasilkan provinsi; menampilkan seluruh 34 provinsi.")

        st.divider()
        st.subheader("Ringkasan Model Terlatih")
        test_comp = metadata.get("test_comparison", [])
        xgb_row = next((r for r in test_comp if "XGBoost" in str(r.get("Model", ""))), None)
        acc_str = "{:.2f}%".format(float(xgb_row["Accuracy"]) * 100.0) if xgb_row else "93.20%"
        auc_str = "{:.2f}%".format(float(xgb_row["ROC_AUC"]) * 100.0) if xgb_row else "96.77%"
        st.markdown(
            "- **Model:** `{}` (28 fitur kausal)\n"
            "- **Akurasi Uji:** `{}`\n"
            "- **ROC-AUC:** `{}`\n"
            "- **Ambang Siaga (T):** `>{:.0f} hotspot/7h`\n"
            "- **Ambang Probabilitas (&tau;):** `{:.2f}`".format(
                metadata.get("best_model_name", "XGBoost"),
                acc_str,
                auc_str,
                float(metadata.get("t_siaga_threshold", 131.0)),
                high_cut,
            )
        )

        st.divider()
        st.caption(
            "**COMP6065001 Artificial Intelligence**\n"
            "BINUS University Alam Sutera\n\n"
            "Tim: Dixon Edward, Jonathan Yauri, Benaya Christandena Alfa\n\n"
            "*Catatan: Prediksi untuk dukungan keputusan dini; keputusan lapangan tetap mengacu pada instansi berwenang (BMKG, KLHK, BNPB).*"
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Peta Peringatan Dini Nasional",
            "📊 Detail Provinsi & Tren Historis",
            "🎛️ Simulator Skenario (What-If)",
            "📈 Evaluasi Model & Uji Ablasi",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: NATIONAL MAP & PRIORITY TABLE
    # ------------------------------------------------------------------
    with tab1:
        oni_val = float(pred_df["oni"].iloc[0])
        enso_phase = "El Niño" if oni_val >= 0.5 else ("La Niña" if oni_val <= -0.5 else "Netral")
        mode_label = (
            "Cuaca Live Open-Meteo ({}) + Basis Hotspot VIIRS ({})".format(
                active_date, metadata.get("snpp_cutoff_date", "2026-11-02")
            )
            if is_live_active
            else "Snapshot Offline Terakhir ({})".format(active_date)
        )
        st.caption("Sumber Sinyal Aktif: **{}** | Indeks ENSO (ONI): **{:.2f} ({})**".format(mode_label, oni_val, enso_phase))

        n_high = int((filtered_df["alert_level"] == "Tinggi").sum())
        n_med = int((filtered_df["alert_level"] == "Sedang").sum())
        n_low = int((filtered_df["alert_level"] == "Rendah").sum())
        top_row = filtered_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #ef4444;">'
                '<div class="kpi-label">Provinsi Status Tinggi (Siaga)</div>'
                '<div class="kpi-value" style="color:#b91c1c;">{}</div>'
                '<div class="kpi-sub">P(Siaga) &ge; {:.0f}%</div></div>'.format(n_high, high_cut * 100.0),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #f59e0b;">'
                '<div class="kpi-label">Provinsi Status Sedang (Waspada)</div>'
                '<div class="kpi-value" style="color:#b45309;">{}</div>'
                '<div class="kpi-sub">30% &le; P(Siaga) &lt; {:.0f}%</div></div>'.format(n_med, high_cut * 100.0),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #22c55e;">'
                '<div class="kpi-label">Provinsi Status Rendah (Aman)</div>'
                '<div class="kpi-value" style="color:#15803d;">{}</div>'
                '<div class="kpi-sub">P(Siaga) &lt; 30%</div></div>'.format(n_low),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #0f766e;">'
                '<div class="kpi-label">Risiko Tertinggi Saat Ini</div>'
                '<div class="kpi-value" style="font-size:1.2rem;">{}</div>'
                '<div class="kpi-sub">P(Siaga): <strong>{:.1f}%</strong> ({})</div></div>'.format(
                    top_row["province_id"], float(top_row["prob_pct"]), top_row["alert_level"]
                ),
                unsafe_allow_html=True,
            )

        st.write("")
        st.subheader("Peta Choropleth Risiko Karhutla 34 Provinsi (7 Hari Ke Depan)")
        selected_prov_set = set(filtered_df["province"].tolist())
        fmap = build_folium_map(geojson, pred_df, selected_prov_set)
        st_folium(fmap, use_container_width=True, height=510, returned_objects=[])

        st.subheader("Daftar Prioritas Pengawasan Provinsi ({} Provinsi)".format(len(filtered_df)))
        table_df = filtered_df.copy()
        table_df["Urutan"] = table_df["alert_level"].map(ALERT_ORDER)
        table_df = table_df.sort_values(["Urutan", "prob_siaga"], ascending=[True, False]).reset_index(drop=True)

        display_cols = {
            "province_id": "Provinsi",
            "island_group": "Wilayah",
            "alert_level": "Status",
            "prob_pct": "P(Siaga) %",
            "hotspot_sum_7d": "Hotspot 7h",
            "rain_sum_7d": "Hujan 7h (mm)",
            "dry_spell": "Hari Kering",
            "peat_share_pct": "Gambut (%)",
            "risk_drivers": "Pemicu Utama",
            "mitigation_action": "Rekomendasi Aksi",
        }
        view_df = table_df[list(display_cols.keys())].rename(columns=display_cols)

        st.dataframe(
            view_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "P(Siaga) %": st.column_config.ProgressColumn(
                    "P(Siaga) %",
                    help="Probabilitas masuk kategori Siaga Karhutla (>131 hotspot dalam 7 hari ke depan)",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Hotspot 7h": st.column_config.NumberColumn("Hotspot 7h", format="%d"),
                "Hujan 7h (mm)": st.column_config.NumberColumn("Hujan 7h (mm)", format="%.1f"),
                "Gambut (%)": st.column_config.NumberColumn("Gambut (%)", format="%.1f%%"),
            },
        )

        csv_bytes = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Unduh Tabel Peringatan Dini (CSV)",
            data=csv_bytes,
            file_name="karhutla_ews_{}.csv".format(active_date),
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 2: PROVINCE DETAIL & HISTORICAL TRENDS
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Profil Risiko & Tren Historis per Provinsi")
        prov_choices = filtered_df[["province", "province_id"]].drop_duplicates().reset_index(drop=True)
        id_to_en = dict(zip(prov_choices["province_id"], prov_choices["province"]))
        selected_label = st.selectbox(
            "Pilih Provinsi untuk Analisis Mendalam",
            prov_choices["province_id"].tolist(),
            index=0,
            key="detail_prov_select",
        )
        selected_prov = id_to_en[selected_label]
        prow = pred_df[pred_df["province"] == selected_prov].iloc[0]

        left_col, right_col = st.columns([1.05, 1.35])
        with left_col:
            fig_gauge = build_risk_gauge(
                float(prow["prob_siaga"]),
                high_cut,
                "Probabilitas Siaga 7 Hari — {}".format(selected_label),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            peat_tag = (
                "Provinsi Bergambut ({:.1f}% luas provinsi)".format(float(prow["peat_share_pct"]))
                if int(prow["is_peat_province"]) == 1
                else "Dominan Non-Gambut ({:.1f}%)".format(float(prow["peat_share_pct"]))
            )
            st.markdown(
                "{} &nbsp; <span style='color:#475569;font-size:0.88rem;'><strong>{}</strong></span>".format(
                    make_alert_pill(str(prow["alert_level"])), peat_tag
                ),
                unsafe_allow_html=True,
            )
            st.markdown("**Pemicu Terdeteksi:** {}".format(prow["risk_drivers"]))
            st.markdown(
                '<div class="action-box"><strong>Rekomendasi Mitigasi:</strong><br>{}</div>'.format(
                    prow["mitigation_action"]
                ),
                unsafe_allow_html=True,
            )

        with right_col:
            m1, m2, m3 = st.columns(3)
            m1.metric("Hotspot 7 Hari", "{:,.0f}".format(float(prow["hotspot_sum_7d"])))
            m2.metric("Hotspot 30 Hari", "{:,.0f}".format(float(prow["hotspot_sum_30d"])))
            m3.metric("Hari Tanpa Hujan", "{:.0f} hari".format(float(prow["dry_spell"])))

            m4, m5, m6 = st.columns(3)
            m4.metric("Hujan 7 Hari Lalu", "{:.1f} mm".format(float(prow["rain_sum_7d"])))
            m5.metric("Suhu Maks Rata-rata", "{:.1f} °C".format(float(prow["temp_max_7d"])))
            m6.metric("Indeks ONI (ENSO)", "{:.2f}".format(float(prow["oni"])))

            fc_dates = prow.get("forecast_dates")
            fc_precip = prow.get("forecast_precip_list")
            fc_temp = prow.get("forecast_temp_list")
            if is_live_active and isinstance(fc_dates, list) and len(fc_dates) > 0:
                fig_fc = make_subplots(specs=[[{"secondary_y": True}]])
                fig_fc.add_trace(
                    go.Bar(
                        x=fc_dates,
                        y=fc_precip,
                        name="Prakiraan Hujan (mm)",
                        marker_color="#0ea5e9",
                        opacity=0.8,
                    ),
                    secondary_y=False,
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=fc_dates,
                        y=fc_temp,
                        name="Suhu Maks (°C)",
                        mode="lines+markers",
                        line=dict(color="#ef4444", width=2.5),
                    ),
                    secondary_y=True,
                )
                fig_fc.update_layout(
                    title="Prakiraan Cuaca Open-Meteo 7 Hari Ke Depan",
                    height=265,
                    margin=dict(l=10, r=10, t=40, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                fig_fc.update_yaxes(title_text="Hujan (mm)", secondary_y=False)
                fig_fc.update_yaxes(title_text="Suhu (°C)", secondary_y=True)
                st.plotly_chart(fig_fc, use_container_width=True)
            else:
                st.info("Aktifkan **Cuaca Live (Open-Meteo)** di sidebar untuk melihat grafik prakiraan cuaca 7 hari ke depan.")

        st.divider()
        prov_trends = trends_df[trends_df["province"] == selected_prov].copy()
        prov_trends["ym"] = pd.to_datetime(
            prov_trends["year"].astype(str) + "-" + prov_trends["month"].astype(str).str.zfill(2) + "-01"
        )
        min_year = int(prov_trends["year"].min())
        max_year = int(prov_trends["year"].max())
        yr_range = st.slider(
            "Rentang Tahun Tren Historis",
            min_value=min_year,
            max_value=max_year,
            value=(max(min_year, 2018), max_year),
        )
        sub_trends = prov_trends[
            (prov_trends["year"] >= yr_range[0]) & (prov_trends["year"] <= yr_range[1])
        ].sort_values("ym")

        c_hist, c_seas = st.columns([1.45, 1.0])
        with c_hist:
            fig_hist = make_subplots(specs=[[{"secondary_y": True}]])
            fig_hist.add_trace(
                go.Bar(
                    x=sub_trends["ym"],
                    y=sub_trends["hotspots_snpp"],
                    name="Hotspot Bulanan (VIIRS)",
                    marker_color="#ea580c",
                    opacity=0.82,
                ),
                secondary_y=False,
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=sub_trends["ym"],
                    y=sub_trends["precipitation_sum"],
                    name="Curah Hujan Bulanan (mm)",
                    line=dict(color="#0284c7", width=1.8),
                ),
                secondary_y=True,
            )
            fig_hist.update_layout(
                title="Tren Hotspot vs Curah Hujan ({}-{})".format(yr_range[0], yr_range[1]),
                height=340,
                margin=dict(l=10, r=10, t=42, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_hist.update_yaxes(title_text="Hotspot", secondary_y=False)
            fig_hist.update_yaxes(title_text="Hujan (mm)", secondary_y=True)
            st.plotly_chart(fig_hist, use_container_width=True)

        with c_seas:
            seas = prov_trends.groupby("month", as_index=False)["hotspots_snpp"].mean()
            seas["Bulan"] = seas["month"].map(lambda m: MONTH_NAMES_ID.get(int(m), str(m))[:3])
            seas["Warna"] = seas["month"].apply(lambda m: "#ef4444" if int(m) in (5, 6, 7, 8, 9, 10) else "#0ea5e9")
            fig_seas = go.Figure(
                go.Bar(
                    x=seas["Bulan"],
                    y=seas["hotspots_snpp"],
                    marker_color=seas["Warna"],
                    text=seas["hotspots_snpp"].round(0).astype(int),
                    textposition="outside",
                )
            )
            fig_seas.update_layout(
                title="Pola Musiman Rata-Rata Hotspot (Merah = Kemarau)",
                height=340,
                margin=dict(l=10, r=10, t=42, b=10),
                yaxis_title="Rata-rata Hotspot / Bulan",
            )
            st.plotly_chart(fig_seas, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: WHAT-IF SCENARIO SIMULATOR
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Simulator Skenario (\"What-If\") — Uji Sensitivitas Model")
        st.caption(
            "Ubah parameter iklim (El Niño/ONI), kekeringan (curah hujan & dry spell), suhu, angin, dan aktivitas hotspot "
            "untuk melihat perubahan langsung probabilitas Siaga Karhutla."
        )

        sim_choices = filtered_df[["province", "province_id"]].drop_duplicates().reset_index(drop=True)
        sim_id_to_en = dict(zip(sim_choices["province_id"], sim_choices["province"]))
        sim_prov_label = st.selectbox(
            "Pilih Provinsi Target Simulasi",
            sim_choices["province_id"].tolist(),
            index=0,
            key="sim_prov_select",
        )
        sim_prov = sim_id_to_en[sim_prov_label]
        sim_base = pred_df[pred_df["province"] == sim_prov].iloc[0]

        def get_default_params(row: pd.Series) -> Dict[str, Any]:
            return {
                "month": int(row["month"]),
                "oni": float(np.clip(float(row["oni"]), -2.5, 3.0)),
                "precipitation_sum": float(np.clip(float(row["precipitation_sum"]), 0.0, 80.0)),
                "rain_sum_7d": float(np.clip(float(row["rain_sum_7d"]), 0.0, 400.0)),
                "rain_sum_30d": float(np.clip(float(row["rain_sum_30d"]), 0.0, 1200.0)),
                "dry_spell": int(np.clip(float(row["dry_spell"]), 0, 45)),
                "temp_max_7d": float(np.clip(float(row["temp_max_7d"]), 20.0, 40.0)),
                "rh_mean_7d": float(np.clip(float(row["rh_mean_7d"]), 40.0, 98.0)),
                "wind_speed_10m_max": float(np.clip(float(row["wind_speed_10m_max"]), 0.0, 40.0)),
                "hotspot_sum_7d": int(np.clip(float(row["hotspot_sum_7d"]), 0, 5000)),
            }

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        p_key = "sim_params_{}".format(sim_prov)
        if p_key not in st.session_state:
            st.session_state[p_key] = get_default_params(sim_base)

        if preset_col1.button("↺ Reset ke Kondisi Aktual", use_container_width=True):
            st.session_state[p_key] = get_default_params(sim_base)
            st.rerun()
        if preset_col2.button("☀️ Skenario El Niño & Kemarau Ekstrem", use_container_width=True):
            st.session_state[p_key] = {
                "month": 9,
                "oni": 2.1,
                "precipitation_sum": 0.0,
                "rain_sum_7d": 2.0,
                "rain_sum_30d": 15.0,
                "dry_spell": 21,
                "temp_max_7d": 36.0,
                "rh_mean_7d": 58.0,
                "wind_speed_10m_max": 20.0,
                "hotspot_sum_7d": max(350, int(sim_base["hotspot_sum_7d"])),
            }
            st.rerun()
        if preset_col3.button("🌧️ Skenario Hujan Deras / Operasi TMC", use_container_width=True):
            st.session_state[p_key] = {
                "month": 12,
                "oni": -0.8,
                "precipitation_sum": 35.0,
                "rain_sum_7d": 180.0,
                "rain_sum_30d": 520.0,
                "dry_spell": 0,
                "temp_max_7d": 28.5,
                "rh_mean_7d": 90.0,
                "wind_speed_10m_max": 10.0,
                "hotspot_sum_7d": 5,
            }
            st.rerun()

        cur = st.session_state[p_key]
        s_col1, s_col2, res_col = st.columns([1.0, 1.0, 1.15])

        with s_col1:
            sim_month = st.slider("Bulan", 1, 12, int(cur["month"]), key="sl_m_{}".format(sim_prov))
            sim_oni = st.slider("Indeks ONI (ENSO)", -2.5, 3.0, float(cur["oni"]), step=0.1, key="sl_oni_{}".format(sim_prov))
            sim_rain_today = st.slider("Hujan Hari Ini (mm)", 0.0, 80.0, float(cur["precipitation_sum"]), step=1.0, key="sl_r1_{}".format(sim_prov))
            sim_rain_7d = st.slider("Akumulasi Hujan 7 Hari (mm)", 0.0, 400.0, float(cur["rain_sum_7d"]), step=5.0, key="sl_r7_{}".format(sim_prov))
            sim_rain_30d = st.slider("Akumulasi Hujan 30 Hari (mm)", 0.0, 1200.0, float(cur["rain_sum_30d"]), step=10.0, key="sl_r30_{}".format(sim_prov))

        with s_col2:
            sim_dry = st.slider("Hari Tanpa Hujan Beruntun (Dry Spell)", 0, 45, int(cur["dry_spell"]), key="sl_dry_{}".format(sim_prov))
            sim_tmax = st.slider("Suhu Maksimum 7 Hari (°C)", 20.0, 40.0, float(cur["temp_max_7d"]), step=0.5, key="sl_tmax_{}".format(sim_prov))
            sim_rh = st.slider("Kelembaban Relatif 7 Hari (%)", 40.0, 98.0, float(cur["rh_mean_7d"]), step=1.0, key="sl_rh_{}".format(sim_prov))
            sim_wind = st.slider("Kecepatan Angin Maks (km/jam)", 0.0, 40.0, float(cur["wind_speed_10m_max"]), step=1.0, key="sl_wind_{}".format(sim_prov))
            sim_hs7 = st.slider("Total Hotspot 7 Hari Terakhir", 0, 5000, int(cur["hotspot_sum_7d"]), step=10, key="sl_hs7_{}".format(sim_prov))

        live_params = {
            "month": sim_month,
            "oni": sim_oni,
            "precipitation_sum": sim_rain_today,
            "rain_sum_7d": sim_rain_7d,
            "rain_sum_30d": max(sim_rain_7d, sim_rain_30d),
            "dry_spell": sim_dry,
            "temp_max_7d": sim_tmax,
            "rh_mean_7d": sim_rh,
            "wind_speed_10m_max": sim_wind,
            "hotspot_sum_7d": sim_hs7,
        }
        st.session_state[p_key] = live_params
        sim_out = simulate_scenario(sim_base, model, metadata, live_params)

        with res_col:
            fig_sim = build_risk_gauge(
                sim_out["prob_sim"],
                high_cut,
                "Hasil Simulasi — {}".format(sim_prov_label),
            )
            st.plotly_chart(fig_sim, use_container_width=True)
            c_a, c_b = st.columns(2)
            c_a.metric("Probabilitas Baseline", "{:.1f}%".format(sim_out["prob_base"] * 100.0), sim_out["alert_base"])
            c_b.metric(
                "Probabilitas Simulasi",
                "{:.1f}%".format(sim_out["prob_sim"] * 100.0),
                "{:+.1f}% poin".format(sim_out["delta_prob"] * 100.0),
                delta_color="inverse",
            )
            st.markdown(
                "Status Baru: {} &nbsp; *(sebelumnya: {})*".format(
                    make_alert_pill(sim_out["alert_sim"]), sim_out["alert_base"]
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="action-box"><strong>Rekomendasi Aksi Skenario:</strong><br>{}</div>'.format(
                    sim_out["mitigation_sim"]
                ),
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: MODEL EVALUATION & ABLATION STUDY
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Evaluasi Model pada Data Uji Kronologis (27.370 Observasi Provinsi-Hari)")
        comp_raw = pd.DataFrame(metadata.get("test_comparison", []))
        xgb_metrics = comp_raw[comp_raw["Model"].str.contains("XGBoost", na=False)].iloc[0]

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Model Terpilih", str(metadata.get("best_model_name", "XGBoost")))
        e2.metric("Accuracy Uji", "{:.2f}%".format(float(xgb_metrics["Accuracy"]) * 100.0))
        e3.metric("ROC-AUC", "{:.2f}%".format(float(xgb_metrics["ROC_AUC"]) * 100.0))
        e4.metric("PR-AUC", "{:.2f}%".format(float(xgb_metrics["PR_AUC"]) * 100.0))
        e5.metric("F1-Score Siaga", "{:.2f}%".format(float(xgb_metrics["F1_Siaga"]) * 100.0))

        comp_disp = pd.DataFrame(
            {
                "Model": comp_raw["Model"],
                "Accuracy": comp_raw["Accuracy"].map(lambda v: format_metric_cell(v, True)),
                "Precision Siaga": comp_raw["Precision_Siaga"].map(lambda v: format_metric_cell(v, True)),
                "Recall Siaga": comp_raw["Recall_Siaga"].map(lambda v: format_metric_cell(v, True)),
                "F1 Siaga": comp_raw["F1_Siaga"].map(lambda v: format_metric_cell(v, True)),
                "ROC-AUC": comp_raw["ROC_AUC"].map(lambda v: format_metric_cell(v, True)),
                "PR-AUC": comp_raw["PR_AUC"].map(lambda v: format_metric_cell(v, True)),
            }
        )

        c_tbl, c_bar = st.columns([1.25, 1.0])
        with c_tbl:
            st.markdown("**1. Perbandingan Model vs Baseline Persistensi**")
            st.dataframe(comp_disp, use_container_width=True, hide_index=True)
        with c_bar:
            fig_comp = go.Figure()
            for metric_col, color in [
                ("Accuracy", "#0f766e"),
                ("Precision_Siaga", "#0284c7"),
                ("Recall_Siaga", "#f59e0b"),
                ("F1_Siaga", "#dc2626"),
            ]:
                fig_comp.add_trace(
                    go.Bar(
                        name=metric_col.replace("_", " "),
                        x=comp_raw["Model"],
                        y=(comp_raw[metric_col] * 100.0).round(2),
                        marker_color=color,
                    )
                )
            fig_comp.update_layout(
                title="Perbandingan Performa Data Uji (%)",
                barmode="group",
                height=290,
                margin=dict(l=10, r=10, t=38, b=10),
                yaxis=dict(range=[60, 100], title="Skor (%)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        st.divider()
        ab_raw = pd.DataFrame(metadata.get("ablation_results", []))
        ab_disp = pd.DataFrame(
            {
                "Skenario": ab_raw["Skenario"],
                "Accuracy": ab_raw["Accuracy"].map(lambda v: format_metric_cell(v, True)),
                "F1 Siaga": ab_raw["F1_Siaga"].map(lambda v: format_metric_cell(v, True)),
                "ROC-AUC": ab_raw["ROC_AUC"].map(lambda v: format_metric_cell(v, True)),
                "Delta F1 Siaga": ab_raw["Delta_F1_Siaga"].map(lambda v: format_metric_cell(v, False)),
                "Delta ROC-AUC": ab_raw["Delta_ROC_AUC"].map(lambda v: format_metric_cell(v, False)),
            }
        )

        a_col1, a_col2 = st.columns([1.15, 1.0])
        with a_col1:
            st.markdown("**2. Uji Ablasi 4 Kelompok Fitur**")
            st.dataframe(ab_disp, use_container_width=True, hide_index=True)
            st.caption(
                "Seluruh 4 kelompok fitur memberikan kontribusi positif (penghapusan masing-masing kelompok menurunkan F1-Siaga dan ROC-AUC)."
            )
        with a_col2:
            ab_only = ab_raw[ab_raw["Delta_F1_Siaga"] != 0].sort_values("Delta_F1_Siaga")
            fig_ab = go.Figure(
                go.Bar(
                    x=ab_only["Delta_F1_Siaga"],
                    y=ab_only["Skenario"],
                    orientation="h",
                    marker_color="#dc2626",
                    text=ab_only["Delta_F1_Siaga"].map(lambda v: "{:+.4f}".format(float(v))),
                    textposition="outside",
                )
            )
            fig_ab.update_layout(
                title="Dampak Penghapusan Kelompok Fitur (Delta F1 Siaga)",
                height=280,
                margin=dict(l=10, r=40, t=38, b=10),
                xaxis_title="Perubahan F1 Siaga",
            )
            st.plotly_chart(fig_ab, use_container_width=True)

        st.divider()
        top_feat_df = pd.DataFrame(metadata.get("top_features", []))
        feat_groups = metadata.get("feature_groups", {})
        feat_to_group: Dict[str, str] = {}
        for gname, cols in feat_groups.items():
            for col in cols:
                feat_to_group[col] = gname
        group_colors = {
            "Riwayat Hotspot (Lag)": "#ea580c",
            "Cuaca dan Kekeringan": "#0284c7",
            "Musim dan Iklim Global": "#7c3aed",
            "Karakteristik Wilayah": "#0f766e",
        }

        f_col1, f_col2 = st.columns([1.05, 1.1])
        with f_col1:
            tf_plot = top_feat_df.iloc[::-1].copy()
            tf_plot["Kelompok"] = tf_plot["feature"].map(lambda c: feat_to_group.get(c, "Lainnya"))
            tf_plot["Warna"] = tf_plot["Kelompok"].map(lambda g: group_colors.get(g, "#64748b"))
            fig_fi = go.Figure(
                go.Bar(
                    x=tf_plot["importance_mean"],
                    y=tf_plot["feature"],
                    orientation="h",
                    marker_color=tf_plot["Warna"],
                    customdata=tf_plot["Kelompok"],
                    hovertemplate="%{y} (%{customdata}): %{x:.5f}<extra></extra>",
                )
            )
            fig_fi.update_layout(
                title="Top-15 Permutation Importance (XGBoost, ROC-AUC)",
                height=420,
                margin=dict(l=10, r=10, t=42, b=10),
                xaxis_title="Penurunan ROC-AUC saat Permutasi",
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        with f_col2:
            st.markdown("**3. Analisis Galat per Musim & Klaster Gambut**")
            err_raw = pd.DataFrame(metadata.get("error_analysis", []))
            err_disp = pd.DataFrame(
                {
                    "Segmen": err_raw["Segmen"],
                    "Sampel": err_raw["n"],
                    "Accuracy": err_raw["Accuracy"].map(lambda v: format_metric_cell(v, True)),
                    "Precision": err_raw["Precision_Siaga"].map(lambda v: format_metric_cell(v, True)),
                    "Recall": err_raw["Recall_Siaga"].map(lambda v: format_metric_cell(v, True)),
                    "F1 Siaga": err_raw["F1_Siaga"].map(lambda v: format_metric_cell(v, True)),
                    "ROC-AUC": err_raw["ROC_AUC"].map(lambda v: format_metric_cell(v, True)),
                }
            )
            st.dataframe(err_disp, use_container_width=True, hide_index=True)
            st.info(
                "**Interpretasi Kritis:** Pada puncak **Musim Kemarau (Mei–Okt)** model mencapai Recall Siaga **80,26%** "
                "(ROC-AUC **95,41%**). Pada **Sumatra & Kalimantan (Gambut)** akurasi **90,78%** dengan ROC-AUC **94,28%**. "
                "Pada **Musim Hujan (Nov–Apr)** akurasi tinggi (**97,75%**), tetapi Recall lebih rendah (**35,69%**) karena "
                "anomali kebakaran saat musim hujan sangat jarang (*extreme class imbalance*)."
            )

        st.divider()
        st.markdown("**4. Galeri Visualisasi Eksplorasi Data (EDA) & Hasil Colab**")
        fig_dir = PROJECT_ROOT / "figures"
        gallery_items: List[tuple] = [
            ("confusion_matrix.png", "Confusion Matrix 2x2 XGBoost pada Data Uji Kronologis"),
            ("ablation_and_importance.png", "Uji Ablasi & Top-15 Permutation Feature Importance"),
            ("eda_1_yearly_snpp_vs_noaa20.png", "Tren Tahunan Hotspot VIIRS Suomi NPP vs NOAA-20 (2012–2026)"),
            ("eda_2_seasonality_top10_provinces.png", "Pola Musiman & Top-10 Provinsi Hotspot Tertinggi"),
            ("eda_3_dry_spell_vs_target.png", "Hubungan Hari Kering Beruntun (Dry Spell) terhadap Target 7 Hari"),
        ]
        existing_gallery = [(fig_dir / fname, cap) for fname, cap in gallery_items if (fig_dir / fname).exists()]
        for i in range(0, len(existing_gallery), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(existing_gallery):
                    img_path, caption = existing_gallery[i + j]
                    cols[j].image(str(img_path), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
