"""
Interactive Streamlit GUI for EV Motorway Energy Consumption Analysis & Optimization.

Multi-page button-navigated dashboard designed to fit cleanly on screen without long
vertical scrolling (Home | Inputs | Calculations | Graphs | Scenarios).

Course: Introduction to Computer Programming for Data Science (Session 2025, 3rd Semester)
Department: Automotive Engineering Department, UET Lahore
Group Members: Muhammad Waleed Ahmed (Roll No 12), Muhammad Sawaiz Ahmed (Roll No 19)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from model import (
    CONFIG,
    build_full_scenario_matrix,
    compare_all_vehicles,
    compare_driving_modes,
    compare_two_vehicles,
    compare_wind_conditions,
    generate_recommendation,
    generate_soc_profile,
    generate_speed_sweep,
    get_vehicle_record,
    load_vehicle_dataset,
    simulate_trip,
)

# ---------------------------------------------------------------------------
# Page Configuration & Compact No-Scroll Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Motorway Energy Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_PAGES: List[tuple[str, str]] = [
    ("Home", "🏠 Home"),
    ("Inputs", "⚙️ Inputs"),
    ("Calculations", "🧮 Calculations"),
    ("Graphs", "📊 Graphs"),
    ("Scenarios", "📋 Scenarios"),
]

CUSTOM_CSS = """
<style>
    /* Keep dashboard crisp and compact to minimize/avoid vertical scrolling */
    header[data-testid="stHeader"] {
        height: 0rem;
        visibility: hidden;
    }
    .block-container {
        padding-top: 0.65rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 1400px;
    }
    div[data-testid="stVerticalBlock"] {
        gap: 0.55rem;
    }
    .app-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0d9488 100%);
        color: #ffffff;
        padding: 0.68rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.15rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    .app-header .h-left h1 {
        font-size: 1.28rem;
        font-weight: 700;
        margin: 0;
        color: #ffffff;
        line-height: 1.2;
    }
    .app-header .course-tag {
        font-size: 0.7rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #99f6e4;
        font-weight: 600;
        margin-bottom: 0.1rem;
    }
    .app-header .h-right {
        font-size: 0.78rem;
        color: #e2e8f0;
        text-align: right;
        line-height: 1.35;
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 0.35rem 0.75rem;
        border-radius: 8px;
    }
    /* Style top navigation button bar cleanly */
    .stButton > button {
        border-radius: 9px !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.6rem !important;
        font-size: 0.88rem !important;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        border-left: 4px solid #0d9488;
        padding: 0.1rem 0 0.1rem 0.6rem;
        margin: 0.15rem 0 0.3rem 0;
    }
    .hero-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #0d9488;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        height: 100%;
    }
    .hero-card h3 {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.3rem 0;
    }
    .hero-card p, .hero-card li {
        font-size: 0.81rem;
        color: #334155;
        line-height: 1.4;
        margin: 0 0 0.22rem 0;
    }
    .hero-card ul {
        padding-left: 1.15rem;
        margin: 0.2rem 0 0 0;
    }
    .spec-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        padding: 0.45rem 0.7rem;
        text-align: center;
    }
    .spec-box .spec-label {
        font-size: 0.7rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .spec-box .spec-val {
        font-size: 1.04rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.05rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3.5px solid #0d9488;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        box-shadow: 0 1px 6px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .metric-card.warn {
        border-top-color: #dc2626;
        background: #fef2f2;
    }
    .metric-card .m-label {
        font-size: 0.75rem;
        color: #475569;
        font-weight: 600;
        margin-bottom: 0.1rem;
    }
    .metric-card .m-value {
        font-size: 1.32rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }
    .metric-card .m-unit {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748b;
        margin-left: 0.18rem;
    }
    .metric-card .m-sub {
        font-size: 0.71rem;
        color: #64748b;
        margin-top: 0.18rem;
    }
    .status-badge {
        border-radius: 10px;
        padding: 0.55rem 0.95rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.86rem;
    }
    .status-badge.feasible {
        background: #ecfdf5;
        border: 1.5px solid #10b981;
        color: #065f46;
    }
    .status-badge.not-feasible {
        background: #fef2f2;
        border: 1.5px solid #ef4444;
        color: #991b1b;
    }
    .status-pill {
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        white-space: nowrap;
        color: #ffffff;
    }
    .status-pill.feasible {
        background: #059669;
    }
    .status-pill.not-feasible {
        background: #dc2626;
    }
    .rec-card {
        background: #f0fdfa;
        border: 1.5px solid #0d9488;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        color: #134e4a;
        font-size: 0.86rem;
        line-height: 1.45;
    }
    .rec-card.alert {
        background: #fff7ed;
        border-color: #ea580c;
        color: #7c2d12;
    }
    .app-footer {
        margin-top: 0.45rem;
        padding: 0.42rem 0.9rem;
        border-top: 1px solid #cbd5e1;
        background: #f8fafc;
        border-radius: 8px;
        text-align: center;
        font-size: 0.76rem;
        color: #475569;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "ev_dataset.csv"


@st.cache_data
def get_dataset() -> pd.DataFrame:
    """Cache the validated EV dataset CSV."""
    return load_vehicle_dataset(DATA_PATH)


def format_hours_hm(hours: float) -> str:
    """Format decimal hours into 'Xh Ym' string."""
    total_minutes = int(round(hours * 60))
    hrs, mins = divmod(total_minutes, 60)
    return f"{hrs}h {mins:02d}m"


def describe_wind(wind_kmh: float) -> str:
    """Return a concise readable label for signed wind speed."""
    if wind_kmh == 0:
        return "No wind (0 km/h)"
    if wind_kmh < 0:
        return f"Headwind ({wind_kmh:.0f} km/h)"
    return f"Tailwind (+{wind_kmh:.0f} km/h)"


def init_session_state() -> None:
    """Initialize persistent navigation, active simulation, and draft input states."""
    defaults = CONFIG["defaults"]
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"
    if "active_params" not in st.session_state:
        st.session_state["active_params"] = dict(defaults)
    if "draft_params" not in st.session_state:
        st.session_state["draft_params"] = dict(defaults)
    if "graph_view" not in st.session_state:
        st.session_state["graph_view"] = "Overview (2×2)"


def go_to_page(page_name: str) -> None:
    """Navigate cleanly to a top-level dashboard page."""
    st.session_state["active_page"] = page_name


def set_graph_view(view_name: str) -> None:
    """Switch active chart view inside the Graphs page."""
    st.session_state["graph_view"] = view_name


def sync_draft_from_widget(widget_key: str, param_key: str, cast_fn: Any = None) -> None:
    """Persist widget value into draft_params so it survives page switches."""
    val = st.session_state[widget_key]
    st.session_state["draft_params"][param_key] = cast_fn(val) if cast_fn else val


def reset_defaults_callback() -> None:
    """Restore every input control and active results to exact default values."""
    defaults = CONFIG["defaults"]
    st.session_state["draft_params"] = dict(defaults)
    st.session_state["active_params"] = dict(defaults)
    st.session_state["input_manufacturer"] = defaults["manufacturer"]
    st.session_state["input_model"] = defaults["model"]
    st.session_state["input_mode"] = defaults["mode"]
    st.session_state["input_distance_km"] = float(defaults["distance_km"])
    st.session_state["input_load_mass_kg"] = float(defaults["load_mass_kg"])
    st.session_state["input_max_time_hours"] = float(defaults["max_time_hours"])
    st.session_state["input_soc_initial"] = int(defaults["soc_initial"])
    st.session_state["input_wind_kmh"] = int(defaults["wind_kmh"])
    st.session_state["input_soc_min"] = int(defaults["soc_min"])
    st.session_state["input_heating_on"] = bool(defaults["heating_on"])


def apply_and_navigate_calc() -> None:
    """Commit draft inputs to active_params and navigate straight to Calculations."""
    st.session_state["active_params"] = dict(st.session_state["draft_params"])
    st.session_state["active_page"] = "Calculations"


def render_metric_card(
    label: str,
    value_str: str,
    unit: str,
    subtext: str = "",
    warn: bool = False,
) -> None:
    """Render a compact styled metric card HTML block."""
    warn_cls = " warn" if warn else ""
    sub_html = f'<div class="m-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="metric-card{warn_cls}">
            <div class="m-label">{label}</div>
            <div class="m-value">{value_str}<span class="m-unit">{unit}</span></div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_spec_box(label: str, value: str) -> None:
    """Render a compact vehicle specification display field."""
    st.markdown(
        f"""
        <div class="spec-box">
            <div class="spec-label">{label}</div>
            <div class="spec-val">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_feasibility_cell(val: str) -> str:
    """Color-code Feasible / Not Feasible cells in pandas Styler."""
    if val == "Feasible":
        return "background-color: #d1fae5; color: #065f46; font-weight: 700;"
    if val == "Not Feasible":
        return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
    return ""


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_energy_vs_speed_fig(
    sweep_df: pd.DataFrame,
    modes_df: pd.DataFrame,
    result: Dict[str, Any],
    height: int = 250,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["speed_kmh"],
            y=sweep_df["e100_kwh"],
            mode="lines",
            name="E100",
            line=dict(color="#0d9488", width=2.8),
            hovertemplate="Speed: %{x:.0f} km/h<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=modes_df["speed_kmh"],
            y=modes_df["e100_kwh"],
            mode="markers+text",
            name="Modes",
            text=modes_df["mode"],
            textposition="top center",
            marker=dict(size=8, color="#1e3a5f"),
            hovertemplate="%{text} (%{x:.0f} km/h)<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[result["speed_kmh"]],
            y=[result["e100_kwh"]],
            mode="markers",
            name=f"{result['mode']}",
            marker=dict(size=12, color="#ea580c", symbol="diamond"),
            hovertemplate="Selected: %{x:.0f} km/h<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"Energy vs. Speed ({result['vehicle_name']})", font=dict(size=13)),
        xaxis_title="Speed (km/h)",
        yaxis_title="kWh/100 km",
        template="plotly_white",
        height=height,
        margin=dict(l=45, r=18, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
    )
    return fig


def build_range_vs_speed_fig(
    sweep_df: pd.DataFrame,
    result: Dict[str, Any],
    height: int = 250,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["speed_kmh"],
            y=sweep_df["range_total_km"],
            mode="lines",
            name="Total Range",
            line=dict(color="#1d4ed8", width=2.8),
            hovertemplate="Speed: %{x:.0f} km/h<br>Total Range: %{y:.1f} km<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["speed_kmh"],
            y=sweep_df["range_usable_km"],
            mode="lines",
            name=f"Usable (≥{result['soc_min']:.0f}%)",
            line=dict(color="#0d9488", width=2.2, dash="dash"),
            hovertemplate="Speed: %{x:.0f} km/h<br>Usable Range: %{y:.1f} km<extra></extra>",
        )
    )
    fig.add_hline(
        y=result["distance_km"],
        line_dash="dot",
        line_color="#dc2626",
        annotation_text=f"Trip {result['distance_km']:.0f} km",
        annotation_position="top right",
        annotation_font=dict(size=10),
    )
    fig.add_trace(
        go.Scatter(
            x=[result["speed_kmh"]],
            y=[result["range_usable_km"]],
            mode="markers",
            name="Selected",
            marker=dict(size=11, color="#ea580c", symbol="diamond"),
            hovertemplate="Usable Range: %{y:.1f} km<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"Range vs. Speed ({result['vehicle_name']})", font=dict(size=13)),
        xaxis_title="Speed (km/h)",
        yaxis_title="Range (km)",
        template="plotly_white",
        height=height,
        margin=dict(l=45, r=18, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
    )
    return fig


def build_soc_vs_distance_fig(
    soc_df: pd.DataFrame,
    result: Dict[str, Any],
    height: int = 250,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=soc_df["distance_km"],
            y=soc_df["soc_pct"],
            mode="lines",
            name=f"{result['mode']} SOC",
            line=dict(color="#0d9488", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(13, 148, 136, 0.12)",
            hovertemplate="Distance: %{x:.1f} km<br>SOC: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=result["soc_min"],
        line_dash="dash",
        line_color="#dc2626",
        line_width=2,
        annotation_text=f"Min SOC ({result['soc_min']:.0f}%)",
        annotation_position="bottom left",
        annotation_font=dict(size=10),
    )
    if 0 < result["range_usable_km"] < result["distance_km"]:
        fig.add_trace(
            go.Scatter(
                x=[result["range_usable_km"]],
                y=[result["soc_min"]],
                mode="markers+text",
                name="Min SOC",
                text=[f"{result['range_usable_km']:.0f} km"],
                textposition="top right",
                marker=dict(size=9, color="#dc2626", symbol="x"),
            )
        )
    if result["is_depleted"] and 0 < result["range_total_km"] < result["distance_km"]:
        fig.add_trace(
            go.Scatter(
                x=[result["range_total_km"]],
                y=[0.0],
                mode="markers+text",
                name="0% SOC",
                text=[f"0% @ {result['range_total_km']:.0f} km"],
                textposition="top center",
                marker=dict(size=10, color="#7f1d1d", symbol="x"),
            )
        )
    fig.update_layout(
        title=dict(text=f"Battery SOC vs. Distance ({result['mode']})", font=dict(size=13)),
        xaxis_title="Distance (km)",
        yaxis_title="SOC (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_white",
        height=height,
        margin=dict(l=45, r=18, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
    )
    return fig


def build_modes_bar_fig(
    modes_df: pd.DataFrame,
    result: Dict[str, Any],
    height: int = 250,
) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            name="Energy (kWh)",
            x=modes_df["mode"],
            y=modes_df["trip_energy_kwh"],
            marker_color="#0d9488",
            text=[f"{v:.1f}" for v in modes_df["trip_energy_kwh"]],
            textposition="outside",
            hovertemplate="%{x}<br>Trip Energy: %{y:.2f} kWh<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            name="Final SOC (%)",
            x=modes_df["mode"],
            y=modes_df["soc_final"],
            marker_color="#1d4ed8",
            text=[f"{v:.1f}%" for v in modes_df["soc_final"]],
            textposition="outside",
            hovertemplate="%{x}<br>Final SOC: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            name="Time (h)",
            x=modes_df["mode"],
            y=modes_df["time_hours"],
            marker_color="#f59e0b",
            text=[f"{v:.2f}h" for v in modes_df["time_hours"]],
            textposition="outside",
            hovertemplate="%{x}<br>Time: %{y:.2f} h<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_layout(
        barmode="group",
        title=dict(text=f"Eco / Normal / Sport ({result['vehicle_name']})", font=dict(size=13)),
        xaxis_title="Driving Mode",
        template="plotly_white",
        height=height,
        margin=dict(l=45, r=40, t=42, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10)),
    )
    fig.update_yaxes(title_text="kWh / %", secondary_y=False)
    fig.update_yaxes(title_text="Hours", secondary_y=True)
    return fig


def build_all_vehicles_fig(
    all_veh_df: pd.DataFrame,
    result: Dict[str, Any],
    veh_metric: str,
    wind_desc: str,
    height: int = 380,
) -> go.Figure:
    metric_map = {
        "Energy Consumption (kWh/100 km)": ("e100_kwh", "kWh/100 km", True),
        "Total Driving Range (km)": ("range_total_km", "km", False),
        "Usable Driving Range (km)": ("range_usable_km", "km", False),
        "Trip Energy (kWh)": ("trip_energy_kwh", "kWh", True),
    }
    col_key, y_unit, asc = metric_map[veh_metric]
    plot_veh_df = all_veh_df.sort_values(col_key, ascending=asc).reset_index(drop=True)
    bar_colors = [
        "#ea580c" if name == result["vehicle_name"] else ("#0d9488" if f else "#94a3b8")
        for name, f in zip(plot_veh_df["vehicle_name"], plot_veh_df["feasible"])
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_veh_df["vehicle_name"],
                y=plot_veh_df[col_key],
                marker_color=bar_colors,
                text=[f"{v:.2f}" if y_unit != "km" else f"{v:.1f}" for v in plot_veh_df[col_key]],
                textposition="outside",
                customdata=plot_veh_df[["feasibility_label", "soc_final", "battery_kwh"]].values,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{veh_metric}: %{{y:.2f}} {y_unit}<br>"
                    "Status: %{customdata[0]}<br>"
                    "Final SOC: %{customdata[1]:.1f}%<br>"
                    "Battery: %{customdata[2]:.1f} kWh<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text=(
                f"All 10 EV Models — {veh_metric} "
                f"({result['mode']} {result['speed_kmh']:.0f} km/h, {wind_desc}, "
                f"{result['load_mass_kg']:.0f} kg)"
            ),
            font=dict(size=14),
        ),
        xaxis_title="Orange = Selected Vehicle | Teal = Feasible | Gray = Not Feasible",
        yaxis_title=veh_metric,
        xaxis_tickangle=-20,
        template="plotly_white",
        height=height,
        margin=dict(l=50, r=20, t=48, b=80),
    )
    return fig


# ---------------------------------------------------------------------------
# Page Renderers (Each designed to fit cleanly without long vertical scrolling)
# ---------------------------------------------------------------------------
def render_home_page(
    df_vehicles: pd.DataFrame,
    result: Dict[str, Any],
    modes_df: pd.DataFrame,
    active: Dict[str, Any],
    wind_desc: str,
) -> None:
    """Front page dashboard: summary snapshot, quick nav actions, dataset preview & equations."""
    badge_cls = "feasible" if result["feasible"] else "not-feasible"
    badge_icon = "✅" if result["feasible"] else "⛔"
    heat_short = "Heat ON (1000 W)" if active["heating_on"] else "Aux 210 W"

    st.markdown(
        f"""
        <div class="status-badge {badge_cls}">
            <span class="status-pill {badge_cls}">{badge_icon} {result['feasibility_label']}</span>
            <span>
                <strong>Current Active Scenario:</strong>
                {result['vehicle_name']} &bull; {result['mode']} ({result['speed_kmh']:.0f} km/h) &bull;
                {result['distance_km']:.0f} km &bull; Load {result['load_mass_kg']:.0f} kg &bull;
                {wind_desc} &bull; Init SOC {result['soc_initial']:.0f}% (Min {result['soc_min']:.0f}%) &bull;
                {heat_short}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top 4 KPI summary cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card(
            "Required Battery Power (Pbat)",
            f"{result['p_bat_kw']:.2f}",
            "kW",
            f"Fr {result['f_roll_n']:.1f} N + Faero {result['f_aero_n']:.1f} N",
        )
    with k2:
        render_metric_card(
            "Energy Consumption (E100)",
            f"{result['e100_kwh']:.2f}",
            "kWh/100 km",
            f"Total Trip: {result['trip_energy_kwh']:.2f} kWh",
            warn=result["trip_energy_kwh"] > result["usable_energy_kwh"],
        )
    with k3:
        render_metric_card(
            "Estimated Range (R)",
            f"{result['range_total_km']:.1f}",
            "km",
            f"Usable (≥{result['soc_min']:.0f}%): {result['range_usable_km']:.1f} km",
            warn=result["range_usable_km"] < result["distance_km"],
        )
    with k4:
        render_metric_card(
            "Arrival SOC / Time",
            f"{result['soc_final']:.1f}",
            "%",
            f"Time: {result['time_hours']:.2f} h (limit {result['max_time_hours']:.2f} h)",
            warn=not result["feasible"],
        )

    # Recommendation snippet right on Home page
    rec = generate_recommendation(
        modes_df=modes_df,
        vehicle_name=result["vehicle_name"],
        distance_km=active["distance_km"],
        soc_min=active["soc_min"],
        max_time_hours=active["max_time_hours"],
        heating_on=active["heating_on"],
    )
    rec_cls = "rec-card" if rec["has_feasible"] else "rec-card alert"
    rec_label = "✅ Best Mode:" if rec["has_feasible"] else "⚠️ Action Needed:"
    st.markdown(
        f'<div class="{rec_cls}"><strong>{rec_label}</strong> {rec["sentence"]}</div>',
        unsafe_allow_html=True,
    )

    # Main 2-column compact overview
    left_col, right_col = st.columns([1.05, 1.25])
    with left_col:
        st.markdown(
            """
            <div class="hero-card">
                <h3>📘 Physics Model &amp; Quick Navigation</h3>
                <p>Simplified motorway EV energy model adapted from <em>Wang, Besselink &amp; Nijmeijer (2018)</em> (flat road α = 0, constant speed, η = 0.95, f<sub>r</sub> = 0.012, ρ = 1.2 kg/m³, g = 9.81 m/s²).</p>
                <ul>
                    <li><strong>⚙️ Inputs:</strong> Choose EV model, mode (Eco 60 / Normal 80 / Sport 100 km/h), wind, load, SOC &amp; heating.</li>
                    <li><strong>🧮 Calculations:</strong> All 8 result cards, feasibility badge &amp; exact 15-step equation table.</li>
                    <li><strong>📊 Graphs:</strong> Energy vs Speed, Range vs Speed, SOC vs Distance, Modes &amp; All 10 EVs.</li>
                    <li><strong>📋 Scenarios:</strong> Modes, Wind Penalty, Tesla Model 3 vs BYD Atto 3 &amp; 72-scenario CSV export.</li>
                </ul>
                <p style="margin-top:0.45rem;"><strong>Equations:</strong> F<sub>r</sub> = f<sub>r</sub>mg &bull; F<sub>aero</sub> = ½ρC<sub>d</sub>A<sub>f</sub>(v−W)² &bull; P<sub>bat</sub> = [(F<sub>r</sub>+F<sub>aero</sub>)v]/η + P<sub>aux</sub> &bull; SOC<sub>fin</sub> = max(0, SOC<sub>init</sub> − E<sub>trip</sub>/C<sub>b</sub> × 100)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        qb1, qb2, qb3, qb4 = st.columns(4)
        qb1.button("Open Inputs →", on_click=go_to_page, args=("Inputs",), width="stretch")
        qb2.button("Calculations →", on_click=go_to_page, args=("Calculations",), width="stretch")
        qb3.button("View Graphs →", on_click=go_to_page, args=("Graphs",), width="stretch")
        qb4.button("Scenarios →", on_click=go_to_page, args=("Scenarios",), width="stretch")

    with right_col:
        st.markdown(
            '<div class="section-title" style="margin-top:0;">Verified 10-EV Dataset (`ev_dataset.csv`)</div>',
            unsafe_allow_html=True,
        )
        ds_view = df_vehicles[
            ["manufacturer", "model", "battery_kwh", "curb_mass_kg", "cd", "frontal_area_m2", "area_source"]
        ].rename(
            columns={
                "manufacturer": "Make",
                "model": "Model",
                "battery_kwh": "Battery (kWh)",
                "curb_mass_kg": "Mass (kg)",
                "cd": "Cd",
                "frontal_area_m2": "Area (m²)",
                "area_source": "Area Source",
            }
        )
        st.dataframe(
            ds_view.style.format(
                {
                    "Battery (kWh)": "{:.1f}",
                    "Mass (kg)": "{:.0f}",
                    "Cd": "{:.3f}",
                    "Area (m²)": "{:.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
            height=225,
        )


def render_inputs_page(df_vehicles: pd.DataFrame) -> None:
    """Section A: Clean single-screen vehicle & operating input panel."""
    st.markdown(
        '<div class="section-title">Section A: Vehicle Selection &amp; Operating Inputs</div>',
        unsafe_allow_html=True,
    )

    draft: Dict[str, Any] = st.session_state["draft_params"]
    manufacturers: List[str] = list(df_vehicles["manufacturer"].unique())
    if draft["manufacturer"] not in manufacturers:
        draft["manufacturer"] = manufacturers[0]

    # Ensure widget keys mirror draft_params upon page entry
    st.session_state["input_manufacturer"] = draft["manufacturer"]
    models_for_mfg: List[str] = list(
        df_vehicles[df_vehicles["manufacturer"] == draft["manufacturer"]]["model"]
    )
    if draft["model"] not in models_for_mfg:
        draft["model"] = models_for_mfg[0]
    st.session_state["input_model"] = draft["model"]
    st.session_state["input_mode"] = draft["mode"]
    st.session_state["input_distance_km"] = float(draft["distance_km"])
    st.session_state["input_load_mass_kg"] = float(draft["load_mass_kg"])
    st.session_state["input_max_time_hours"] = float(draft["max_time_hours"])
    st.session_state["input_soc_initial"] = int(draft["soc_initial"])
    st.session_state["input_wind_kmh"] = int(draft["wind_kmh"])
    st.session_state["input_soc_min"] = int(draft["soc_min"])
    st.session_state["input_heating_on"] = bool(draft["heating_on"])

    def on_mfg_change() -> None:
        new_mfg = st.session_state["input_manufacturer"]
        st.session_state["draft_params"]["manufacturer"] = new_mfg
        first_model = str(df_vehicles[df_vehicles["manufacturer"] == new_mfg]["model"].iloc[0])
        st.session_state["draft_params"]["model"] = first_model
        st.session_state["input_model"] = first_model

    with st.container(border=True):
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            selected_mfg = st.selectbox(
                "EV Manufacturer",
                options=manufacturers,
                key="input_manufacturer",
                on_change=on_mfg_change,
                help="Select a manufacturer from the verified 10-vehicle dataset.",
            )
        models_for_mfg = list(
            df_vehicles[df_vehicles["manufacturer"] == selected_mfg]["model"]
        )
        with col_v2:
            selected_model = st.selectbox(
                "EV Model",
                options=models_for_mfg,
                key="input_model",
                on_change=sync_draft_from_widget,
                args=("input_model", "model", str),
                help="Select the electric vehicle model.",
            )

        veh = get_vehicle_record(df_vehicles, selected_mfg, selected_model)
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            render_spec_box("Usable Battery Capacity", f"{veh['battery_kwh']:.1f} kWh")
        with sc2:
            render_spec_box("Curb Mass", f"{veh['curb_mass_kg']:.0f} kg")
        with sc3:
            render_spec_box("Drag Coefficient (Cd)", f"{veh['cd']:.3f}")
        with sc4:
            render_spec_box(f"Frontal Area ({veh['area_source']})", f"{veh['frontal_area_m2']:.2f} m²")

        col_m, col_n1, col_n2, col_n3 = st.columns([1.35, 1.0, 1.0, 1.0])
        with col_m:
            st.radio(
                "Driving Mode (Constant Cruising Speed)",
                options=list(CONFIG["driving_modes"].keys()),
                format_func=lambda m: f"{m} ({CONFIG['driving_modes'][m]:.0f} km/h)",
                horizontal=True,
                key="input_mode",
                on_change=sync_draft_from_widget,
                args=("input_mode", "mode", str),
            )
            st.checkbox(
                "Cabin Heating ON (P_aux: 1000 W vs 210 W)",
                key="input_heating_on",
                on_change=sync_draft_from_widget,
                args=("input_heating_on", "heating_on", bool),
            )
        with col_n1:
            st.number_input(
                "Journey Distance (km)",
                min_value=float(CONFIG["limits"]["distance_min"]),
                max_value=float(CONFIG["limits"]["distance_max"]),
                step=10.0,
                format="%.1f",
                key="input_distance_km",
                on_change=sync_draft_from_widget,
                args=("input_distance_km", "distance_km", float),
            )
        with col_n2:
            st.number_input(
                "Passenger & Luggage Mass (kg)",
                min_value=float(CONFIG["limits"]["load_min"]),
                max_value=float(CONFIG["limits"]["load_max"]),
                step=25.0,
                format="%.0f",
                key="input_load_mass_kg",
                help="150 kg (2 people), 225 kg (3), 300 kg (4), 450 kg (4 + luggage).",
                on_change=sync_draft_from_widget,
                args=("input_load_mass_kg", "load_mass_kg", float),
            )
        with col_n3:
            st.number_input(
                "Maximum Journey Time (hours)",
                min_value=float(CONFIG["limits"]["max_time_min"]),
                max_value=float(CONFIG["limits"]["max_time_max"]),
                step=0.25,
                format="%.2f",
                key="input_max_time_hours",
                on_change=sync_draft_from_widget,
                args=("input_max_time_hours", "max_time_hours", float),
            )

        sl1, sl2, sl3 = st.columns(3)
        with sl1:
            st.slider(
                "Initial Battery SOC (%)",
                min_value=int(CONFIG["limits"]["soc_initial_min"]),
                max_value=int(CONFIG["limits"]["soc_initial_max"]),
                step=1,
                key="input_soc_initial",
                on_change=sync_draft_from_widget,
                args=("input_soc_initial", "soc_initial", float),
            )
        with sl2:
            st.slider(
                "Wind Speed (km/h) [− headwind | + tailwind]",
                min_value=int(CONFIG["limits"]["wind_min"]),
                max_value=int(CONFIG["limits"]["wind_max"]),
                step=1,
                key="input_wind_kmh",
                help="Negative = headwind opposing travel; positive = tailwind.",
                on_change=sync_draft_from_widget,
                args=("input_wind_kmh", "wind_kmh", float),
            )
        with sl3:
            st.slider(
                "Minimum Arrival SOC (%)",
                min_value=int(CONFIG["limits"]["soc_min_low"]),
                max_value=int(CONFIG["limits"]["soc_min_high"]),
                step=1,
                key="input_soc_min",
                on_change=sync_draft_from_widget,
                args=("input_soc_min", "soc_min", float),
            )

        # Action row
        b1, b2, b3, b_sp = st.columns([1.45, 1.15, 1.15, 2.25])
        with b1:
            st.button(
                "⚡ Calculate & View Results",
                type="primary",
                on_click=apply_and_navigate_calc,
                width="stretch",
            )
        with b2:
            calc_only = st.button(
                "✓ Apply Changes",
                width="stretch",
            )
        with b3:
            st.button(
                "↺ Reset Defaults",
                on_click=reset_defaults_callback,
                width="stretch",
            )
        if calc_only:
            st.session_state["active_params"] = dict(st.session_state["draft_params"])
            st.success("Parameters applied! Click Calculations, Graphs, or Scenarios above.")

    # Compact status note comparing draft vs active
    if st.session_state["draft_params"] != st.session_state["active_params"]:
        st.info("You have unsaved input edits. Click **Calculate & View Results** or **Apply Changes** to update all pages.")
    else:
        st.caption(
            f"All pages are synced to: **{veh['vehicle_name']}** | "
            f"**{draft['mode']} ({CONFIG['driving_modes'][draft['mode']]:.0f} km/h)** | "
            f"**{draft['distance_km']:.0f} km** | **{draft['load_mass_kg']:.0f} kg load** | "
            f"**{describe_wind(draft['wind_kmh'])}** | **SOC {draft['soc_initial']:.0f}% → min {draft['soc_min']:.0f}%** | "
            f"**Max {draft['max_time_hours']:.2f} h**"
        )


def render_calculations_page(result: Dict[str, Any], active: Dict[str, Any], wind_desc: str) -> None:
    """Section B: All 8 metric cards, feasibility badge, warnings, and tabbed equation breakdown."""
    st.markdown(
        '<div class="section-title">Section B: Energy Calculation Results</div>',
        unsafe_allow_html=True,
    )
    heat_desc = "Heating ON (1000 W)" if active["heating_on"] else "Basic aux (210 W)"
    st.caption(
        f"**{result['vehicle_name']}** | **{result['mode']} ({result['speed_kmh']:.0f} km/h)** | "
        f"**{result['distance_km']:.1f} km** | Load **{result['load_mass_kg']:.0f} kg** (total {result['total_mass_kg']:.0f} kg) | "
        f"**{wind_desc}** | Initial SOC **{result['soc_initial']:.0f}%** | Min SOC **{result['soc_min']:.0f}%** | "
        f"Max Time **{result['max_time_hours']:.2f} h** | **{heat_desc}**"
    )

    badge_cls = "feasible" if result["feasible"] else "not-feasible"
    badge_icon = "✅" if result["feasible"] else "⛔"
    st.markdown(
        f"""
        <div class="status-badge {badge_cls}">
            <span class="status-pill {badge_cls}">{badge_icon} {result['feasibility_label']}</span>
            <span><strong>Assessment:</strong> {result['reason_text']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["is_depleted"]:
        st.warning(
            f"⚠️ **Battery Depletion Warning:** Trip energy ({result['trip_energy_kwh']:.2f} kWh) "
            f"exceeds available energy ({result['available_energy_kwh']:.2f} kWh) by "
            f"**{result['energy_shortfall_kwh']:.2f} kWh** (0% SOC reached at "
            f"**{result['range_total_km']:.1f} km**). Remaining SOC is clipped to **0.0%**."
        )
    elif not result["feasible"] and result["soc_final_raw"] < result["soc_min"]:
        st.warning(
            f"⚠️ **SOC Reserve Warning:** Trip needs **{result['usable_shortfall_kwh']:.2f} kWh** "
            f"beyond usable energy above {result['soc_min']:.1f}% reserve "
            f"({result['usable_energy_kwh']:.2f} kWh). Usable range: **{result['range_usable_km']:.1f} km**."
        )

    tab_cards, tab_steps = st.tabs(["📊 Metric Cards (8 Key Outputs)", "🔍 Step-by-Step Equation Breakdown (15 Steps)"])

    with tab_cards:
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        with r1c1:
            render_metric_card(
                "Rolling Resistance (Fr)",
                f"{result['f_roll_n']:.2f}",
                "N",
                f"m = {result['total_mass_kg']:.0f} kg, f_r = {CONFIG['fr']}",
            )
        with r1c2:
            render_metric_card(
                "Aerodynamic Resistance (Faero)",
                f"{result['f_aero_n']:.2f}",
                "N",
                f"v_rel = {result['v_rel_ms']:.2f} m/s ({result['v_rel_ms'] * 3.6:.1f} km/h)",
            )
        with r1c3:
            render_metric_card(
                "Required Battery Power (Pbat)",
                f"{result['p_bat_kw']:.2f}",
                "kW",
                f"Tractive {result['p_tractive_kw']:.2f} + Loss {result['p_loss_kw']:.2f} + Aux {result['p_aux_w']/1000:.2f} kW",
            )
        with r1c4:
            render_metric_card(
                "Energy Consumption (E100)",
                f"{result['e100_kwh']:.2f}",
                "kWh/100 km",
                f"η = {CONFIG['eta']:.2f}, ρ = {CONFIG['rho']} kg/m³",
            )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            render_metric_card(
                "Total Journey Energy (Etrip)",
                f"{result['trip_energy_kwh']:.2f}",
                "kWh",
                f"Avail: {result['available_energy_kwh']:.2f} kWh | Usable: {result['usable_energy_kwh']:.2f} kWh",
                warn=result["trip_energy_kwh"] > result["usable_energy_kwh"],
            )
        with r2c2:
            render_metric_card(
                "Estimated Driving Range (R)",
                f"{result['range_total_km']:.1f}",
                "km",
                f"Usable range to {result['soc_min']:.0f}% SOC: {result['range_usable_km']:.1f} km",
                warn=result["range_usable_km"] < result["distance_km"],
            )
        with r2c3:
            render_metric_card(
                "Journey Time (t)",
                f"{result['time_hours']:.2f}",
                "hours",
                f"{format_hours_hm(result['time_hours'])} (limit: {result['max_time_hours']:.2f} h)",
                warn=result["time_hours"] > result["max_time_hours"] + 1e-9,
            )
        with r2c4:
            soc_sub = (
                f"Clipped at 0.0% (deficit {result['energy_shortfall_kwh']:.2f} kWh)"
                if result["is_depleted"]
                else f"Used: {result['soc_used_pct']:.1f}% | Min: {result['soc_min']:.0f}%"
            )
            render_metric_card(
                "Remaining Battery SOC",
                f"{result['soc_final']:.1f}",
                "%",
                soc_sub,
                warn=result["soc_final_raw"] < result["soc_min"] - 1e-9,
            )

    with tab_steps:
        steps_df = pd.DataFrame(
            [
                ("Total mass", "m = m_curb + m_load", f"{result['total_mass_kg']:.2f}", "kg"),
                ("Vehicle speed", "v = V / 3.6", f"{result['speed_ms']:.4f}", "m/s"),
                ("Wind speed", "w = W / 3.6", f"{result['wind_ms']:.4f}", "m/s"),
                ("Relative airspeed", "v_rel = v − w", f"{result['v_rel_ms']:.4f}", "m/s"),
                ("Rolling resistance", "Fr = fr × m × g", f"{result['f_roll_n']:.4f}", "N"),
                ("Aerodynamic resistance", "Faero = 0.5 × ρ × Cd × Af × (v − w)²", f"{result['f_aero_n']:.4f}", "N"),
                ("Auxiliary power", "Paux (210 W base / 1000 W heating)", f"{result['p_aux_w']:.1f}", "W"),
                ("Battery power", "Pbat = [(Fr + Faero) × v] / η + Paux", f"{result['p_bat_w']:.2f} ({result['p_bat_kw']:.4f} kW)", "W"),
                ("Journey time", "t = D / V", f"{result['time_hours']:.4f}", "hours"),
                ("Trip energy", "Etrip = Pbat × t / 1000", f"{result['trip_energy_kwh']:.4f}", "kWh"),
                ("Specific consumption", "E100 = (Etrip / D) × 100", f"{result['e100_kwh']:.4f}", "kWh/100 km"),
                ("Available energy", "Eavail = Cb × SOC_initial / 100", f"{result['available_energy_kwh']:.4f}", "kWh"),
                ("Total range (to 0%)", "R = (Eavail / E100) × 100", f"{result['range_total_km']:.2f}", "km"),
                ("Usable range (to SOC_min)", "R_usable = Cb × (SOC_init − SOC_min) / 100 / E100 × 100", f"{result['range_usable_km']:.2f}", "km"),
                ("Remaining SOC (displayed)", "SOC_final = max(0, SOC_init − (Etrip / Cb) × 100)", f"{result['soc_final']:.2f}", "%"),
            ],
            columns=["Quantity", "Formula", "Calculated Value", "Unit"],
        )
        st.dataframe(steps_df, width="stretch", hide_index=True, height=345)


def render_graphs_page(
    sweep_df: pd.DataFrame,
    modes_df: pd.DataFrame,
    soc_df: pd.DataFrame,
    all_veh_df: pd.DataFrame,
    result: Dict[str, Any],
    wind_desc: str,
) -> None:
    """Section C: Button-switched interactive Plotly graphs fitting on one screen."""
    views = [
        ("Overview (2×2)", "⊞ 4-Graph Overview"),
        ("Energy vs Speed", "📈 Energy vs. Speed"),
        ("Range vs Speed", "🛣️ Range vs. Speed"),
        ("SOC vs Distance", "🔋 SOC vs. Distance"),
        ("Driving Modes", "📊 Modes Comparison"),
        ("All 10 EVs", "🚗 All 10 EVs"),
    ]
    cols = st.columns(len(views))
    for col, (view_id, label) in zip(cols, views):
        col.button(
            label,
            type="primary" if st.session_state["graph_view"] == view_id else "secondary",
            on_click=set_graph_view,
            args=(view_id,),
            key=f"gbtn_{view_id}",
            width="stretch",
        )

    current_view = st.session_state["graph_view"]

    if current_view == "Overview (2×2)":
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(build_energy_vs_speed_fig(sweep_df, modes_df, result, height=235), width="stretch")
        with r1c2:
            st.plotly_chart(build_range_vs_speed_fig(sweep_df, result, height=235), width="stretch")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.plotly_chart(build_soc_vs_distance_fig(soc_df, result, height=235), width="stretch")
        with r2c2:
            st.plotly_chart(build_modes_bar_fig(modes_df, result, height=235), width="stretch")
    elif current_view == "Energy vs Speed":
        st.plotly_chart(build_energy_vs_speed_fig(sweep_df, modes_df, result, height=430), width="stretch")
    elif current_view == "Range vs Speed":
        st.plotly_chart(build_range_vs_speed_fig(sweep_df, result, height=430), width="stretch")
    elif current_view == "SOC vs Distance":
        st.plotly_chart(build_soc_vs_distance_fig(soc_df, result, height=430), width="stretch")
    elif current_view == "Driving Modes":
        st.plotly_chart(build_modes_bar_fig(modes_df, result, height=430), width="stretch")
    else:
        veh_metric = st.radio(
            "Compare all 10 EV models by:",
            options=[
                "Energy Consumption (kWh/100 km)",
                "Total Driving Range (km)",
                "Usable Driving Range (km)",
                "Trip Energy (kWh)",
            ],
            horizontal=True,
            key="veh_compare_metric",
        )
        st.plotly_chart(
            build_all_vehicles_fig(all_veh_df, result, veh_metric, wind_desc, height=390),
            width="stretch",
        )


def render_scenarios_page(
    df_vehicles: pd.DataFrame,
    active_vehicle: Dict[str, Any],
    modes_df: pd.DataFrame,
    result: Dict[str, Any],
    active: Dict[str, Any],
    wind_desc: str,
) -> None:
    """Section D: Recommendation banner + 4 compact tabbed comparison views & CSV export."""
    heat_desc = "Heating ON (1000 W)" if active["heating_on"] else "Basic aux (210 W)"
    rec = generate_recommendation(
        modes_df=modes_df,
        vehicle_name=result["vehicle_name"],
        distance_km=active["distance_km"],
        soc_min=active["soc_min"],
        max_time_hours=active["max_time_hours"],
        heating_on=active["heating_on"],
    )
    rec_cls = "rec-card" if rec["has_feasible"] else "rec-card alert"
    rec_heading = "✅ Engineering Recommendation:" if rec["has_feasible"] else "⚠️ No Feasible Mode Found:"
    st.markdown(
        f'<div class="{rec_cls}"><strong>{rec_heading}</strong> {rec["sentence"]}</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Driving Modes (Eco / Normal / Sport)",
            "2. No Wind vs. Headwind (-10 km/h)",
            "3. Tesla Model 3 RWD vs. BYD Atto 3",
            "4. Full 72-Scenario Matrix & CSV Export",
        ]
    )

    with tab1:
        t1_df = modes_df[
            [
                "mode", "speed_kmh", "f_roll_n", "f_aero_n", "p_bat_kw",
                "e100_kwh", "trip_energy_kwh", "range_total_km", "range_usable_km",
                "time_hours", "soc_final", "feasibility_label", "reason_text",
            ]
        ].rename(
            columns={
                "mode": "Mode", "speed_kmh": "Speed (km/h)", "f_roll_n": "Fr (N)",
                "f_aero_n": "Faero (N)", "p_bat_kw": "Pbat (kW)", "e100_kwh": "E100 (kWh/100 km)",
                "trip_energy_kwh": "Etrip (kWh)", "range_total_km": "Total Range (km)",
                "range_usable_km": "Usable Range (km)", "time_hours": "Time (h)",
                "soc_final": "Final SOC (%)", "feasibility_label": "Feasible", "reason_text": "Notes",
            }
        )
        st.dataframe(
            t1_df.style.format(
                {
                    "Speed (km/h)": "{:.0f}", "Fr (N)": "{:.2f}", "Faero (N)": "{:.2f}",
                    "Pbat (kW)": "{:.2f}", "E100 (kWh/100 km)": "{:.2f}", "Etrip (kWh)": "{:.2f}",
                    "Total Range (km)": "{:.1f}", "Usable Range (km)": "{:.1f}",
                    "Time (h)": "{:.2f}", "Final SOC (%)": "{:.1f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
            height=175,
        )
        st.plotly_chart(build_modes_bar_fig(modes_df, result, height=235), width="stretch")

    with tab2:
        wind_df = compare_wind_conditions(
            vehicle=active_vehicle,
            distance_km=active["distance_km"],
            load_mass_kg=active["load_mass_kg"],
            soc_initial=active["soc_initial"],
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
            wind_values=(0.0, -10.0),
        )
        c_tbl, c_plt = st.columns([1.25, 1.0])
        with c_tbl:
            t2_df = wind_df[
                [
                    "mode", "wind_condition", "f_aero_n", "e100_kwh",
                    "trip_energy_kwh", "range_total_km", "soc_final", "feasibility_label",
                ]
            ].rename(
                columns={
                    "mode": "Mode", "wind_condition": "Wind", "f_aero_n": "Faero (N)",
                    "e100_kwh": "E100", "trip_energy_kwh": "Etrip (kWh)",
                    "range_total_km": "Range (km)", "soc_final": "SOC (%)", "feasibility_label": "Feasible",
                }
            )
            st.dataframe(
                t2_df.style.format(
                    {
                        "Faero (N)": "{:.2f}", "E100": "{:.2f}",
                        "Etrip (kWh)": "{:.2f}", "Range (km)": "{:.1f}", "SOC (%)": "{:.1f}",
                    }
                ).map(style_feasibility_cell, subset=["Feasible"]),
                width="stretch",
                hide_index=True,
                height=265,
            )
        with c_plt:
            fig_wind = px.bar(
                wind_df,
                x="mode",
                y="trip_energy_kwh",
                color="wind_condition",
                barmode="group",
                text_auto=".2f",
                title=f"Wind Penalty — {result['vehicle_name']}",
                labels={"mode": "Mode", "trip_energy_kwh": "Trip Energy (kWh)", "wind_condition": "Wind"},
                color_discrete_map={"No wind (0 km/h)": "#0d9488", "Headwind (-10 km/h)": "#dc2626"},
                template="plotly_white",
            )
            fig_wind.update_layout(height=280, margin=dict(l=40, r=15, t=40, b=35))
            st.plotly_chart(fig_wind, width="stretch")

    with tab3:
        two_df = compare_two_vehicles(
            df_vehicles=df_vehicles,
            distance_km=active["distance_km"],
            load_mass_kg=active["load_mass_kg"],
            wind_kmh=active["wind_kmh"],
            soc_initial=active["soc_initial"],
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
        )
        c_tbl, c_plt = st.columns([1.28, 1.0])
        with c_tbl:
            t3_df = two_df[
                [
                    "vehicle_name", "mode", "battery_kwh", "f_aero_n",
                    "e100_kwh", "trip_energy_kwh", "range_usable_km", "soc_final", "feasibility_label",
                ]
            ].rename(
                columns={
                    "vehicle_name": "Vehicle", "mode": "Mode", "battery_kwh": "Batt (kWh)",
                    "f_aero_n": "Faero (N)", "e100_kwh": "E100", "trip_energy_kwh": "Etrip (kWh)",
                    "range_usable_km": "Usable R (km)", "soc_final": "SOC (%)", "feasibility_label": "Feasible",
                }
            )
            st.dataframe(
                t3_df.style.format(
                    {
                        "Batt (kWh)": "{:.1f}", "Faero (N)": "{:.2f}", "E100": "{:.2f}",
                        "Etrip (kWh)": "{:.2f}", "Usable R (km)": "{:.1f}", "SOC (%)": "{:.1f}",
                    }
                ).map(style_feasibility_cell, subset=["Feasible"]),
                width="stretch",
                hide_index=True,
                height=265,
            )
        with c_plt:
            fig_two = px.bar(
                two_df,
                x="mode",
                y="e100_kwh",
                color="vehicle_name",
                barmode="group",
                text_auto=".2f",
                title="Model 3 RWD vs. Atto 3 (kWh/100 km)",
                labels={"mode": "Mode", "e100_kwh": "kWh/100 km", "vehicle_name": "Vehicle"},
                color_discrete_map={"Tesla Model 3 RWD": "#1d4ed8", "BYD Atto 3": "#0d9488"},
                template="plotly_white",
            )
            fig_two.update_layout(height=280, margin=dict(l=40, r=15, t=40, b=35))
            st.plotly_chart(fig_two, width="stretch")

    with tab4:
        matrix_df = build_full_scenario_matrix(
            df_vehicles=df_vehicles,
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
            distance_km=CONFIG["matrix_distance_km"],
        )
        f1, f2, f3, f4, f5 = st.columns(5)
        with f1:
            flt_veh = st.multiselect("Vehicle", options=sorted(matrix_df["Vehicle"].unique()), default=sorted(matrix_df["Vehicle"].unique()), key="flt_veh")
        with f2:
            flt_mode = st.multiselect("Mode", options=["Eco", "Normal", "Sport"], default=["Eco", "Normal", "Sport"], key="flt_mode")
        with f3:
            flt_wind = st.multiselect("Wind", options=list(matrix_df["Wind"].unique()), default=list(matrix_df["Wind"].unique()), key="flt_wind")
        with f4:
            flt_load = st.multiselect("Load (kg)", options=sorted(matrix_df["Load (kg)"].unique()), default=sorted(matrix_df["Load (kg)"].unique()), key="flt_load")
        with f5:
            flt_feas = st.multiselect("Feasibility", options=["Feasible", "Not Feasible"], default=["Feasible", "Not Feasible"], key="flt_feas")

        filtered_matrix = matrix_df[
            matrix_df["Vehicle"].isin(flt_veh)
            & matrix_df["Mode"].isin(flt_mode)
            & matrix_df["Wind"].isin(flt_wind)
            & matrix_df["Load (kg)"].isin(flt_load)
            & matrix_df["Feasible"].isin(flt_feas)
        ].reset_index(drop=True)

        total_shown = len(filtered_matrix)
        feasible_shown = int((filtered_matrix["Feasible"] == "Feasible").sum())
        csv_bytes = filtered_matrix.to_csv(index=False).encode("utf-8")

        m1, m2, m3, m4 = st.columns([1.0, 1.0, 1.0, 1.6])
        m1.caption(f"**Shown:** {total_shown} / {len(matrix_df)} scenarios")
        m2.caption(f"**Feasible:** {feasible_shown}")
        m3.caption(f"**Not Feasible:** {total_shown - feasible_shown} ({heat_desc})")
        with m4:
            st.download_button(
                label="📥 Download CSV",
                data=csv_bytes,
                file_name="ev_scenario_matrix.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(
            filtered_matrix.style.format(
                {
                    "Speed (km/h)": "{:.0f}", "Wind (km/h)": "{:.0f}", "Load (kg)": "{:.0f}",
                    "Initial SOC (%)": "{:.0f}", "Distance (km)": "{:.0f}", "Fr (N)": "{:.2f}",
                    "Faero (N)": "{:.2f}", "Pbat (kW)": "{:.2f}", "E100 (kWh/100 km)": "{:.2f}",
                    "Etrip (kWh)": "{:.2f}", "Range (km)": "{:.1f}", "Usable Range (km)": "{:.1f}",
                    "Time (h)": "{:.2f}", "Final SOC (%)": "{:.1f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
            height=230,
        )


# ---------------------------------------------------------------------------
# Main Application Shell (Fixed Top Header + Button Nav + Active Page + Footer)
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the button-navigated EV Energy Analysis & Optimization dashboard."""
    df_vehicles = get_dataset()
    init_session_state()

    # Compact Header with Course, Department & Group Members
    st.markdown(
        """
        <div class="app-header">
            <div class="h-left">
                <div class="course-tag">
                    Intro to Computer Programming for Data Science &bull; Session 2025 &bull;
                    3rd Semester &bull; Automotive Engineering Dept, UET Lahore
                </div>
                <h1>⚡ EV Motorway Energy Consumption Analyzer</h1>
            </div>
            <div class="h-right">
                <strong>Group Members</strong><br>
                Muhammad Waleed Ahmed (Roll No 12) &nbsp;|&nbsp;
                Muhammad Sawaiz Ahmed (Roll No 19)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Horizontal Navigation Buttons (always visible on every page)
    active_page = st.session_state["active_page"]
    nav_cols = st.columns(len(NAV_PAGES))
    for col, (page_id, page_label) in zip(nav_cols, NAV_PAGES):
        col.button(
            page_label,
            type="primary" if active_page == page_id else "secondary",
            on_click=go_to_page,
            args=(page_id,),
            key=f"nav_{page_id}",
            width="stretch",
        )

    # Run core physics simulation for active_params (always up to date)
    active: Dict[str, Any] = st.session_state["active_params"]
    wind_desc = describe_wind(active["wind_kmh"])
    try:
        active_vehicle = get_vehicle_record(df_vehicles, active["manufacturer"], active["model"])
        active_speed = CONFIG["driving_modes"][active["mode"]]
        result = simulate_trip(
            vehicle=active_vehicle,
            speed_kmh=active_speed,
            distance_km=active["distance_km"],
            load_mass_kg=active["load_mass_kg"],
            wind_kmh=active["wind_kmh"],
            soc_initial=active["soc_initial"],
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
            mode_name=active["mode"],
        )
    except ValueError as exc:
        st.error(f"Input validation error: {exc}")
        st.stop()

    modes_df = compare_driving_modes(
        vehicle=active_vehicle,
        distance_km=active["distance_km"],
        load_mass_kg=active["load_mass_kg"],
        wind_kmh=active["wind_kmh"],
        soc_initial=active["soc_initial"],
        soc_min=active["soc_min"],
        max_time_hours=active["max_time_hours"],
        heating_on=active["heating_on"],
    )

    # Route to selected page
    if active_page == "Home":
        render_home_page(df_vehicles, result, modes_df, active, wind_desc)
    elif active_page == "Inputs":
        render_inputs_page(df_vehicles)
    elif active_page == "Calculations":
        render_calculations_page(result, active, wind_desc)
    elif active_page == "Graphs":
        sweep_df = generate_speed_sweep(
            vehicle=active_vehicle,
            distance_km=active["distance_km"],
            load_mass_kg=active["load_mass_kg"],
            wind_kmh=active["wind_kmh"],
            soc_initial=active["soc_initial"],
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
        )
        soc_df = generate_soc_profile(result)
        all_veh_df = compare_all_vehicles(
            df_vehicles=df_vehicles,
            speed_kmh=active_speed,
            distance_km=active["distance_km"],
            load_mass_kg=active["load_mass_kg"],
            wind_kmh=active["wind_kmh"],
            soc_initial=active["soc_initial"],
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
            mode_name=active["mode"],
        )
        render_graphs_page(sweep_df, modes_df, soc_df, all_veh_df, result, wind_desc)
    elif active_page == "Scenarios":
        render_scenarios_page(df_vehicles, active_vehicle, modes_df, result, active, wind_desc)

    # Compact Footer (group members visible on every page)
    st.markdown(
        """
        <div class="app-footer">
            <strong>EV Motorway Energy Analyzer</strong> &bull;
            Automotive Engineering Department, UET Lahore (Session 2025, 3rd Semester) &bull;
            <strong>Group Members:</strong> Muhammad Waleed Ahmed (Roll No 12) &amp;
            Muhammad Sawaiz Ahmed (Roll No 19) &bull;
            Ref: Wang, Besselink &amp; Nijmeijer (2018)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
