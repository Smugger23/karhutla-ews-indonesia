"""Clean 2-tab Streamlit + Folium web application for Indonesia Karhutla Early Warning System."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import folium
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
)

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Peringatan Dini Kebakaran Hutan Indonesia",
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
    margin: 0.4rem 0 0 0;
    font-size: 0.96rem;
    color: #e2e8f0;
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
}
.kpi-label {
    font-size: 0.82rem;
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
    padding: 0.24rem 0.8rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
}
.action-box {
    background: #f8fafc;
    border-left: 4px solid #0f766e;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-top: 0.75rem;
    font-size: 0.92rem;
    color: #1e293b;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat data Indonesia...")
def get_artifacts() -> Dict[str, Any]:
    return load_artifacts(PROJECT_ROOT)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_live_weather(lat_lon_key: str, _state_df: pd.DataFrame) -> Any:
    return fetch_live_open_meteo(_state_df)


def make_alert_pill(level: str) -> str:
    bg = ALERT_BG.get(level, "#e2e8f0")
    fg = ALERT_TEXT.get(level, "#1e293b")
    label = {
        "Sangat Tinggi": "RISIKO SANGAT TINGGI",
        "Tinggi": "RISIKO TINGGI",
        "Sedang": "RISIKO SEDANG",
        "Rendah": "RISIKO RENDAH",
    }.get(level, level.upper())
    return '<span class="alert-pill" style="background:{};color:{};">{}</span>'.format(bg, fg, label)


def build_risk_gauge(prob_siaga: float, high_cut: float, title: str) -> go.Figure:
    """Create a simple risk percentage gauge."""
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
                    {"range": [30, high_pct], "color": "#fef08a"},
                    {"range": [high_pct, 75], "color": "#fdba74"},
                    {"range": [75, 100], "color": "#f87171"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.85,
                    "value": high_pct,
                },
            },
        )
    )
    fig.update_layout(height=255, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def build_folium_map(
    base_geojson: Dict[str, Any],
    pred_df: pd.DataFrame,
    selected_provinces: set,
) -> folium.Map:
    """Render an interactive OpenStreetMap risk map for all 34 Indonesian provinces."""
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
            props["alert_level"] = level
            props["fill_color"] = ALERT_COLORS.get(level, "#94a3b8") if is_selected else "#cbd5e1"
            props["fill_opacity"] = 0.72 if is_selected else 0.18
            props["prob_str"] = "{:.1f}%".format(float(row["prob_pct"]))
            props["hotspot_7d_str"] = "{:,.0f} titik".format(float(row["hotspot_sum_7d"]))
            props["rain_7d_str"] = "{:.1f} mm".format(float(row["rain_sum_7d"]))
            props["dry_spell_str"] = "{:.0f} hari".format(float(row["dry_spell"]))
        else:
            props["province_id"] = prov
            props["alert_level"] = "Tidak Ada Data"
            props["fill_color"] = "#cbd5e1"
            props["fill_opacity"] = 0.25
            props["prob_str"] = "-"
            props["hotspot_7d_str"] = "-"
            props["rain_7d_str"] = "-"
            props["dry_spell_str"] = "-"

    m = folium.Map(location=[-2.2, 118.0], zoom_start=5, tiles="OpenStreetMap", control_scale=True)

    folium.GeoJson(
        geo_copy,
        name="Tingkat Risiko 7 Hari",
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
                "alert_level",
                "prob_str",
                "hotspot_7d_str",
                "rain_7d_str",
                "dry_spell_str",
            ],
            aliases=[
                "Provinsi:",
                "Status Risiko:",
                "Tingkat Risiko:",
                "Titik Panas (7 Hari):",
                "Hujan (7 Hari):",
                "Hari Tanpa Hujan:",
            ],
            localize=True,
            sticky=True,
            style=(
                "background-color: #ffffff; color: #0f172a; font-family: sans-serif; "
                "font-size: 12px; padding: 8px; border-radius: 6px; "
                "box-shadow: 0 2px 8px rgba(0,0,0,0.15);"
            ),
        ),
    ).add_to(m)

    legend_html = """
    <div style="
        position: fixed;
        top: 14px;
        right: 14px;
        z-index: 9999;
        background-color: rgba(255, 255, 255, 0.94);
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        color: #0f172a;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
    ">
      <div style="font-weight: 700; margin-bottom: 6px;">Tingkat Risiko 7 Hari</div>
      <div style="margin-bottom: 3px;"><span style="display:inline-block;width:12px;height:12px;background:#dc2626;border-radius:3px;margin-right:6px;"></span>Sangat Tinggi</div>
      <div style="margin-bottom: 3px;"><span style="display:inline-block;width:12px;height:12px;background:#f97316;border-radius:3px;margin-right:6px;"></span>Tinggi</div>
      <div style="margin-bottom: 3px;"><span style="display:inline-block;width:12px;height:12px;background:#eab308;border-radius:3px;margin-right:6px;"></span>Sedang</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#22c55e;border-radius:3px;margin-right:6px;"></span>Rendah</div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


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
            <h1>Peringatan Dini Kebakaran Hutan Indonesia</h1>
            <p>Perkiraan risiko kebakaran hutan dan lahan untuk 7 hari ke depan di seluruh Indonesia berdasarkan data satelit dan cuaca.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Filter & Cuaca")
        use_live = st.toggle("Gunakan data cuaca terkini", value=True)
        if st.button("🔄 Perbarui Cuaca", use_container_width=True):
            cached_live_weather.clear()
            st.rerun()

        live_df = None
        if use_live:
            lat_lon_key = "{}_{}".format(len(state_df), float(state_df["lat"].sum()))
            live_df, _ = cached_live_weather(lat_lon_key, state_df)

        pred_df, active_date, is_live_active = build_inference_table(
            state_df=state_df,
            model=model,
            metadata=metadata,
            live_weather_df=live_df,
            use_live_weather=use_live,
        )

        if is_live_active:
            st.success("Cuaca terkini: {}".format(active_date))
        else:
            st.warning("Mode data cadangan ({})".format(active_date))

        island_options = ["Semua Wilayah"] + sorted(pred_df["island_group"].dropna().unique().tolist())
        selected_island = st.selectbox("Pilih Wilayah / Pulau", island_options, index=0)
        only_peat = st.checkbox("Hanya wilayah lahan gambut", value=False)

        filtered_df = pred_df.copy()
        if selected_island != "Semua Wilayah":
            filtered_df = filtered_df[filtered_df["island_group"] == selected_island]
        if only_peat:
            filtered_df = filtered_df[filtered_df["is_peat_province"] == 1]

        if filtered_df.empty:
            filtered_df = pred_df.copy()
            st.info("Tidak ada provinsi yang cocok; menampilkan semua provinsi.")

        st.divider()
        st.subheader("Tentang Aplikasi")
        st.caption(
            "Prediksi 7 hari ke depan menggunakan model AI yang dilatih dari data 2012–2026 "
            "(akurasi uji 93,3%).\n\n"
            "Tim BINUS University: Dixon Edward, Jonathan Yauri, Benaya Christandena Alfa.\n\n"
            "*Sebagai informasi awal; keputusan lapangan tetap mengacu pada instansi resmi (BMKG, KLHK, BNPB).*"
        )

    tab1, tab2 = st.tabs(["🗺️ Peta Risiko", "📍 Cek Provinsi"])

    # ------------------------------------------------------------------
    # TAB 1: PETA RISIKO NASIONAL
    # ------------------------------------------------------------------
    with tab1:
        st.caption("Pembaruan cuaca: **{}**".format(active_date))

        n_crit = int((filtered_df["alert_level"] == "Sangat Tinggi").sum())
        n_high = int((filtered_df["alert_level"] == "Tinggi").sum())
        n_med = int((filtered_df["alert_level"] == "Sedang").sum())
        n_low = int((filtered_df["alert_level"] == "Rendah").sum())
        top_row = filtered_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            crit_sub = (
                "Tertinggi: {} ({:.0f}%)".format(top_row["province_id"], float(top_row["prob_pct"]))
                if n_crit > 0
                else "Prioritas utama"
            )
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #dc2626;">'
                '<div class="kpi-label">Sangat Tinggi</div>'
                '<div class="kpi-value" style="color:#dc2626;">{}</div>'
                '<div class="kpi-sub">{}</div></div>'.format(n_crit, crit_sub),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #f97316;">'
                '<div class="kpi-label">Tinggi</div>'
                '<div class="kpi-value" style="color:#ea580c;">{}</div>'
                '<div class="kpi-sub">Perlu perhatian segera</div></div>'.format(n_high),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #eab308;">'
                '<div class="kpi-label">Sedang</div>'
                '<div class="kpi-value" style="color:#ca8a04;">{}</div>'
                '<div class="kpi-sub">Perlu dipantau</div></div>'.format(n_med),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                '<div class="kpi-card" style="border-top: 4px solid #22c55e;">'
                '<div class="kpi-label">Rendah</div>'
                '<div class="kpi-value" style="color:#15803d;">{}</div>'
                '<div class="kpi-sub">Kondisi relatif aman</div></div>'.format(n_low),
                unsafe_allow_html=True,
            )

        st.write("")
        selected_prov_set = set(filtered_df["province"].tolist())
        fmap = build_folium_map(geojson, pred_df, selected_prov_set)
        st_folium(fmap, use_container_width=True, height=510, returned_objects=[])

        st.subheader("Daftar Provinsi Prioritas ({} Provinsi)".format(len(filtered_df)))
        table_df = filtered_df.copy()
        table_df["Urutan"] = table_df["alert_level"].map(ALERT_ORDER)
        table_df = table_df.sort_values(["Urutan", "prob_siaga"], ascending=[True, False]).reset_index(drop=True)

        display_cols = {
            "province_id": "Provinsi",
            "island_group": "Wilayah",
            "alert_level": "Status",
            "prob_pct": "Tingkat Risiko (%)",
            "hotspot_sum_7d": "Titik Panas (7 Hari)",
            "rain_sum_7d": "Hujan (7 Hari)",
            "dry_spell": "Hari Tanpa Hujan",
            "risk_drivers": "Penyebab Utama",
            "mitigation_action": "Saran Pencegahan",
        }
        view_df = table_df[list(display_cols.keys())].rename(columns=display_cols)

        st.dataframe(
            view_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Tingkat Risiko (%)": st.column_config.ProgressColumn(
                    "Tingkat Risiko (%)",
                    help="Perkiraan tingkat risiko kebakaran dalam 7 hari ke depan",
                    format="%.0f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Titik Panas (7 Hari)": st.column_config.NumberColumn("Titik Panas (7 Hari)", format="%d"),
                "Hujan (7 Hari)": st.column_config.NumberColumn("Hujan (7 Hari)", format="%.1f mm"),
                "Hari Tanpa Hujan": st.column_config.NumberColumn("Hari Tanpa Hujan", format="%d hari"),
            },
        )

        csv_bytes = view_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Unduh Data (CSV)",
            data=csv_bytes,
            file_name="peringatan_kebakaran_{}.csv".format(active_date),
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 2: CEK PROVINSI
    # ------------------------------------------------------------------
    with tab2:
        prov_choices = filtered_df[["province", "province_id"]].drop_duplicates().reset_index(drop=True)
        id_to_en = dict(zip(prov_choices["province_id"], prov_choices["province"]))
        selected_label = st.selectbox(
            "Pilih Provinsi",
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
                "Tingkat Risiko 7 Hari — {}".format(selected_label),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            peat_label = (
                "Wilayah Lahan Gambut"
                if int(prow["is_peat_province"]) == 1
                else "Wilayah Non-Gambut"
            )
            st.markdown(
                "{} &nbsp; <span style='color:#475569;font-size:0.9rem;'><strong>{}</strong></span>".format(
                    make_alert_pill(str(prow["alert_level"])), peat_label
                ),
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown("**Penyebab Utama:** {}".format(prow["risk_drivers"]))
            st.markdown(
                '<div class="action-box"><strong>Saran Pencegahan:</strong><br>{}</div>'.format(
                    prow["mitigation_action"]
                ),
                unsafe_allow_html=True,
            )

        with right_col:
            m1, m2 = st.columns(2)
            m1.metric("Titik Panas (7 Hari)", "{:,.0f} titik".format(float(prow["hotspot_sum_7d"])))
            m2.metric("Hujan (7 Hari)", "{:.1f} mm".format(float(prow["rain_sum_7d"])))

            m3, m4 = st.columns(2)
            m3.metric("Hari Tanpa Hujan", "{:.0f} hari".format(float(prow["dry_spell"])))
            m4.metric("Suhu Rata-rata", "{:.1f} °C".format(float(prow["temp_max_7d"])))

            fc_dates = prow.get("forecast_dates")
            fc_precip = prow.get("forecast_precip_list")
            fc_temp = prow.get("forecast_temp_list")
            if is_live_active and isinstance(fc_dates, list) and len(fc_dates) > 0:
                fig_fc = make_subplots(specs=[[{"secondary_y": True}]])
                fig_fc.add_trace(
                    go.Bar(
                        x=fc_dates,
                        y=fc_precip,
                        name="Curah Hujan (mm)",
                        marker_color="#0ea5e9",
                        opacity=0.82,
                    ),
                    secondary_y=False,
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=fc_dates,
                        y=fc_temp,
                        name="Suhu Maksimum (°C)",
                        mode="lines+markers",
                        line=dict(color="#ef4444", width=2.5),
                    ),
                    secondary_y=True,
                )
                fig_fc.update_layout(
                    title="Prakiraan Cuaca 7 Hari Ke Depan",
                    height=275,
                    margin=dict(l=10, r=10, t=42, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                fig_fc.update_yaxes(title_text="Hujan (mm)", secondary_y=False)
                fig_fc.update_yaxes(title_text="Suhu (°C)", secondary_y=True)
                st.plotly_chart(fig_fc, use_container_width=True)
            else:
                st.info("Aktifkan **Gunakan data cuaca terkini** di menu kiri untuk melihat prakiraan cuaca 7 hari ke depan.")

        st.divider()
        prov_trends = trends_df[trends_df["province"] == selected_prov].copy()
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
            title="Bulan Paling Rawan Kebakaran — {} (Merah = Musim Kemarau)".format(selected_label),
            height=340,
            margin=dict(l=10, r=10, t=45, b=10),
            yaxis_title="Rata-rata Titik Panas per Bulan",
        )
        st.plotly_chart(fig_seas, use_container_width=True)

        yearly = (
            prov_trends[(prov_trends["year"] >= 2016) & (prov_trends["year"] <= 2026)]
            .groupby("year", as_index=False)["hotspots_snpp"]
            .sum()
            .sort_values("year")
        )
        fig_yearly = go.Figure(
            go.Bar(
                x=yearly["year"].astype(str),
                y=yearly["hotspots_snpp"],
                marker_color="#ea580c",
                text=yearly["hotspots_snpp"].map(lambda v: "{:,.0f}".format(float(v))),
                textposition="outside",
                hovertemplate="Tahun %{x}: %{y:,.0f} titik panas<extra></extra>",
            )
        )
        fig_yearly.update_layout(
            title="Riwayat Titik Panas per Tahun (2016–2026) — {}".format(selected_label),
            height=330,
            margin=dict(l=10, r=10, t=45, b=10),
            xaxis=dict(type="category", title="Tahun"),
            yaxis_title="Total Titik Panas",
        )
        st.plotly_chart(fig_yearly, use_container_width=True)


if __name__ == "__main__":
    main()
