"""
Interactive Streamlit GUI for EV Motorway Energy Consumption Analysis & Optimization.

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
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Motorway Energy Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    .app-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0d9488 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
    }
    .app-header .course-tag {
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #99f6e4;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .app-header h1 {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.45rem 0;
        color: #ffffff;
        line-height: 1.25;
    }
    .app-header .members {
        font-size: 0.92rem;
        color: #e2e8f0;
        margin: 0;
    }
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        border-left: 5px solid #0d9488;
        padding: 0.25rem 0 0.25rem 0.75rem;
        margin: 1.5rem 0 0.9rem 0;
    }
    .spec-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .spec-box .spec-label {
        font-size: 0.76rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .spec-box .spec-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0d9488;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .metric-card.warn {
        border-top-color: #dc2626;
        background: #fef2f2;
    }
    .metric-card .m-label {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .metric-card .m-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-card .m-unit {
        font-size: 0.85rem;
        font-weight: 500;
        color: #64748b;
        margin-left: 0.2rem;
    }
    .metric-card .m-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.28rem;
    }
    .status-badge {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.6rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.9rem;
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
        font-size: 0.92rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.35rem 0.85rem;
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
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        color: #134e4a;
        font-size: 0.98rem;
        line-height: 1.55;
        margin-bottom: 1rem;
    }
    .rec-card.alert {
        background: #fff7ed;
        border-color: #ea580c;
        color: #7c2d12;
    }
    .app-footer {
        margin-top: 2.2rem;
        padding: 1.1rem 1.4rem;
        border-top: 2px solid #e2e8f0;
        background: #f8fafc;
        border-radius: 10px;
        text-align: center;
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.55;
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


def init_session_state() -> None:
    """Initialize all input widget states and active simulation parameters."""
    defaults = CONFIG["defaults"]
    if "active_params" not in st.session_state:
        st.session_state["active_params"] = dict(defaults)

    widget_defaults = {
        "input_manufacturer": defaults["manufacturer"],
        "input_model": defaults["model"],
        "input_mode": defaults["mode"],
        "input_distance_km": float(defaults["distance_km"]),
        "input_load_mass_kg": float(defaults["load_mass_kg"]),
        "input_max_time_hours": float(defaults["max_time_hours"]),
        "input_soc_initial": int(defaults["soc_initial"]),
        "input_wind_kmh": int(defaults["wind_kmh"]),
        "input_soc_min": int(defaults["soc_min"]),
        "input_heating_on": bool(defaults["heating_on"]),
    }
    for key, val in widget_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_defaults_callback() -> None:
    """Restore every input control and active results to exact default values."""
    defaults = CONFIG["defaults"]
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
    st.session_state["active_params"] = dict(defaults)


def render_metric_card(
    label: str,
    value_str: str,
    unit: str,
    subtext: str = "",
    warn: bool = False,
) -> None:
    """Render a styled metric card HTML block."""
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
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the complete interactive EV Energy Analysis & Optimization app."""
    df_vehicles = get_dataset()
    init_session_state()

    # Header with Course, Department & Group Members
    st.markdown(
        """
        <div class="app-header">
            <div class="course-tag">
                Introduction to Computer Programming for Data Science &bull; Session 2025 &bull;
                3rd Semester &bull; Automotive Engineering Department, UET Lahore
            </div>
            <h1>⚡ EV Motorway Energy Consumption Analysis &amp; Optimization</h1>
            <p class="members">
                <strong>Group Members:</strong>
                Muhammad Waleed Ahmed (Roll No 12) &nbsp;|&nbsp;
                Muhammad Sawaiz Ahmed (Roll No 19)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # SECTION A: Vehicle Selection and Operating Inputs
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Section A: Vehicle Selection and Operating Inputs</div>',
        unsafe_allow_html=True,
    )

    manufacturers: List[str] = list(df_vehicles["manufacturer"].unique())
    if st.session_state["input_manufacturer"] not in manufacturers:
        st.session_state["input_manufacturer"] = manufacturers[0]

    with st.container(border=True):
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            selected_mfg = st.selectbox(
                "EV Manufacturer",
                options=manufacturers,
                key="input_manufacturer",
                help="Select a manufacturer from the verified 10-vehicle dataset.",
            )

        models_for_mfg: List[str] = list(
            df_vehicles[df_vehicles["manufacturer"] == selected_mfg]["model"]
        )
        if st.session_state["input_model"] not in models_for_mfg:
            st.session_state["input_model"] = models_for_mfg[0]

        with col_v2:
            selected_model = st.selectbox(
                "EV Model",
                options=models_for_mfg,
                key="input_model",
                help="Select the electric vehicle model.",
            )

        selected_vehicle_preview = get_vehicle_record(df_vehicles, selected_mfg, selected_model)

        # Automatic vehicle specification display fields
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            render_spec_box(
                "Usable Battery Capacity",
                f"{selected_vehicle_preview['battery_kwh']:.1f} kWh",
            )
        with sc2:
            render_spec_box(
                "Curb Mass",
                f"{selected_vehicle_preview['curb_mass_kg']:.0f} kg",
            )
        with sc3:
            render_spec_box(
                "Drag Coefficient (Cd)",
                f"{selected_vehicle_preview['cd']:.3f}",
            )
        with sc4:
            render_spec_box(
                f"Frontal Area ({selected_vehicle_preview['area_source']})",
                f"{selected_vehicle_preview['frontal_area_m2']:.2f} m²",
            )

        st.divider()

        col_m, col_n1, col_n2, col_n3 = st.columns([1.3, 1.0, 1.0, 1.0])
        mode_options = list(CONFIG["driving_modes"].keys())
        with col_m:
            selected_mode = st.radio(
                "Driving Mode (Constant Cruising Speed)",
                options=mode_options,
                format_func=lambda m: f"{m} ({CONFIG['driving_modes'][m]:.0f} km/h)",
                horizontal=True,
                key="input_mode",
            )
            heating_on = st.checkbox(
                "Cabin Heating System ON (P_aux: 1000 W instead of 210 W)",
                key="input_heating_on",
            )
        with col_n1:
            distance_km = st.number_input(
                "Journey Distance (km)",
                min_value=float(CONFIG["limits"]["distance_min"]),
                max_value=float(CONFIG["limits"]["distance_max"]),
                step=10.0,
                format="%.1f",
                key="input_distance_km",
            )
        with col_n2:
            load_mass_kg = st.number_input(
                "Passenger & Luggage Mass (kg)",
                min_value=float(CONFIG["limits"]["load_min"]),
                max_value=float(CONFIG["limits"]["load_max"]),
                step=25.0,
                format="%.0f",
                key="input_load_mass_kg",
                help="Examples: 150 kg (2 people), 225 kg (3), 300 kg (4), 450 kg (4 + luggage).",
            )
        with col_n3:
            max_time_hours = st.number_input(
                "Maximum Journey Time (hours)",
                min_value=float(CONFIG["limits"]["max_time_min"]),
                max_value=float(CONFIG["limits"]["max_time_max"]),
                step=0.25,
                format="%.2f",
                key="input_max_time_hours",
            )

        sl1, sl2, sl3 = st.columns(3)
        with sl1:
            soc_initial = st.slider(
                "Initial Battery SOC (%)",
                min_value=int(CONFIG["limits"]["soc_initial_min"]),
                max_value=int(CONFIG["limits"]["soc_initial_max"]),
                step=1,
                key="input_soc_initial",
            )
        with sl2:
            wind_kmh = st.slider(
                "Wind Speed (km/h) [− headwind | + tailwind]",
                min_value=int(CONFIG["limits"]["wind_min"]),
                max_value=int(CONFIG["limits"]["wind_max"]),
                step=1,
                key="input_wind_kmh",
                help="Negative values = headwind opposing motion; positive values = tailwind.",
            )
        with sl3:
            soc_min = st.slider(
                "Minimum Arrival SOC (%)",
                min_value=int(CONFIG["limits"]["soc_min_low"]),
                max_value=int(CONFIG["limits"]["soc_min_high"]),
                step=1,
                key="input_soc_min",
            )

        # Action Buttons
        btn_col1, btn_col2, btn_spacer = st.columns([1.0, 1.0, 4.0])
        with btn_col1:
            calc_clicked = st.button(
                "⚡ Calculate",
                type="primary",
                width="stretch",
            )
        with btn_col2:
            st.button(
                "↺ Reset Defaults",
                on_click=reset_defaults_callback,
                width="stretch",
            )

    current_inputs: Dict[str, Any] = {
        "manufacturer": selected_mfg,
        "model": selected_model,
        "mode": selected_mode,
        "distance_km": float(distance_km),
        "load_mass_kg": float(load_mass_kg),
        "max_time_hours": float(max_time_hours),
        "soc_initial": float(soc_initial),
        "wind_kmh": float(wind_kmh),
        "soc_min": float(soc_min),
        "heating_on": bool(heating_on),
    }

    if calc_clicked:
        st.session_state["active_params"] = dict(current_inputs)

    active: Dict[str, Any] = st.session_state["active_params"]
    if current_inputs != active:
        st.info(
            "Inputs have been modified. Click **Calculate** above to update the results, "
            "charts, and recommendations below."
        )

    # Execute physics model for active parameters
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

    # -----------------------------------------------------------------------
    # SECTION B: Energy Calculation Results
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Section B: Energy Calculation Results</div>',
        unsafe_allow_html=True,
    )

    wind_desc = (
        "No wind (0 km/h)"
        if active["wind_kmh"] == 0
        else (
            f"Headwind ({active['wind_kmh']:.0f} km/h)"
            if active["wind_kmh"] < 0
            else f"Tailwind (+{active['wind_kmh']:.0f} km/h)"
        )
    )
    heat_desc = "Heating ON (1000 W)" if active["heating_on"] else "Basic aux (210 W)"
    st.caption(
        f"Active Scenario: **{result['vehicle_name']}** | **{result['mode']} "
        f"({result['speed_kmh']:.0f} km/h)** | **{result['distance_km']:.1f} km** | "
        f"Load **{result['load_mass_kg']:.0f} kg** (total {result['total_mass_kg']:.0f} kg) | "
        f"**{wind_desc}** | Initial SOC **{result['soc_initial']:.0f}%** | "
        f"Min SOC **{result['soc_min']:.0f}%** | Max Time **{result['max_time_hours']:.2f} h** | "
        f"**{heat_desc}**"
    )

    # Feasibility Status Badge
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

    # Explicit warning when battery depletes before destination (never show negative SOC!)
    if result["is_depleted"]:
        st.warning(
            f"⚠️ **Battery Depletion Warning:** Required trip energy "
            f"({result['trip_energy_kwh']:.2f} kWh) exceeds available battery energy "
            f"({result['available_energy_kwh']:.2f} kWh) by "
            f"**{result['energy_shortfall_kwh']:.2f} kWh**. The vehicle would reach 0% SOC "
            f"after **{result['range_total_km']:.1f} km**. Negative SOC is not physically "
            f"possible, so displayed remaining SOC is clipped to **0.0%**."
        )
    elif not result["feasible"] and result["soc_final_raw"] < result["soc_min"]:
        st.warning(
            f"⚠️ **SOC Reserve Warning:** Trip requires **{result['usable_shortfall_kwh']:.2f} kWh** "
            f"more than the usable energy above the {result['soc_min']:.1f}% reserve "
            f"({result['usable_energy_kwh']:.2f} kWh). Usable range is "
            f"**{result['range_usable_km']:.1f} km**."
        )

    # 8 Metric Cards (2 rows × 4 columns)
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
            f"Tractive {result['p_tractive_kw']:.2f} kW + Loss {result['p_loss_kw']:.2f} kW "
            f"+ Aux {result['p_aux_w'] / 1000:.2f} kW",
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
            f"Available: {result['available_energy_kwh']:.2f} kWh "
            f"(usable: {result['usable_energy_kwh']:.2f} kWh)",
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

    # Expandable step-by-step physics verification table
    with st.expander("🔍 View Step-by-Step Equation Breakdown (Exact Verification Values)"):
        steps_df = pd.DataFrame(
            [
                ("Total mass", "m = m_curb + m_load", f"{result['total_mass_kg']:.2f}", "kg"),
                ("Vehicle speed", "v = V / 3.6", f"{result['speed_ms']:.4f}", "m/s"),
                ("Wind speed", "w = W / 3.6", f"{result['wind_ms']:.4f}", "m/s"),
                ("Relative airspeed", "v_rel = v − w", f"{result['v_rel_ms']:.4f}", "m/s"),
                ("Rolling resistance", "Fr = fr × m × g", f"{result['f_roll_n']:.4f}", "N"),
                (
                    "Aerodynamic resistance",
                    "Faero = 0.5 × ρ × Cd × Af × (v − w)²",
                    f"{result['f_aero_n']:.4f}",
                    "N",
                ),
                ("Auxiliary power", "Paux (210 W base / 1000 W heating)", f"{result['p_aux_w']:.1f}", "W"),
                (
                    "Battery power",
                    "Pbat = [(Fr + Faero) × v] / η + Paux",
                    f"{result['p_bat_w']:.2f} ({result['p_bat_kw']:.4f} kW)",
                    "W",
                ),
                ("Journey time", "t = D / V", f"{result['time_hours']:.4f}", "hours"),
                ("Trip energy", "Etrip = Pbat × t / 1000", f"{result['trip_energy_kwh']:.4f}", "kWh"),
                (
                    "Specific consumption",
                    "E100 = (Etrip / D) × 100",
                    f"{result['e100_kwh']:.4f}",
                    "kWh/100 km",
                ),
                (
                    "Available energy",
                    "Eavail = Cb × SOC_initial / 100",
                    f"{result['available_energy_kwh']:.4f}",
                    "kWh",
                ),
                ("Total range (to 0%)", "R = (Eavail / E100) × 100", f"{result['range_total_km']:.2f}", "km"),
                (
                    "Usable range (to SOC_min)",
                    "R_usable = Cb × (SOC_init − SOC_min) / 100 / E100 × 100",
                    f"{result['range_usable_km']:.2f}",
                    "km",
                ),
                (
                    "Remaining SOC (displayed)",
                    "SOC_final = max(0, SOC_init − (Etrip / Cb) × 100)",
                    f"{result['soc_final']:.2f}",
                    "%",
                ),
            ],
            columns=["Quantity", "Formula", "Calculated Value", "Unit"],
        )
        st.dataframe(steps_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # SECTION C: Interactive Data Visualizations (Plotly)
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Section C: Interactive Data Visualizations</div>',
        unsafe_allow_html=True,
    )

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

    # Row 1: Energy vs Speed & Range vs Speed
    ch1, ch2 = st.columns(2)

    with ch1:
        fig_e_spd = go.Figure()
        fig_e_spd.add_trace(
            go.Scatter(
                x=sweep_df["speed_kmh"],
                y=sweep_df["e100_kwh"],
                mode="lines",
                name="Energy Consumption",
                line=dict(color="#0d9488", width=3),
                hovertemplate="Speed: %{x:.0f} km/h<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
            )
        )
        fig_e_spd.add_trace(
            go.Scatter(
                x=modes_df["speed_kmh"],
                y=modes_df["e100_kwh"],
                mode="markers+text",
                name="Driving Modes",
                text=modes_df["mode"],
                textposition="top center",
                marker=dict(size=10, color="#1e3a5f", symbol="circle"),
                hovertemplate="%{text} (%{x:.0f} km/h)<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
            )
        )
        fig_e_spd.add_trace(
            go.Scatter(
                x=[result["speed_kmh"]],
                y=[result["e100_kwh"]],
                mode="markers",
                name=f"Selected ({result['mode']})",
                marker=dict(size=14, color="#ea580c", symbol="diamond"),
                hovertemplate="Selected: %{x:.0f} km/h<br>E100: %{y:.2f} kWh/100 km<extra></extra>",
            )
        )
        fig_e_spd.update_layout(
            title=f"Energy Consumption vs. Speed ({result['vehicle_name']})",
            xaxis_title="Cruising Speed (km/h)",
            yaxis_title="Energy Consumption (kWh/100 km)",
            template="plotly_white",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_e_spd, width="stretch")

    with ch2:
        fig_r_spd = go.Figure()
        fig_r_spd.add_trace(
            go.Scatter(
                x=sweep_df["speed_kmh"],
                y=sweep_df["range_total_km"],
                mode="lines",
                name="Total Range (to 0% SOC)",
                line=dict(color="#1d4ed8", width=3),
                hovertemplate="Speed: %{x:.0f} km/h<br>Total Range: %{y:.1f} km<extra></extra>",
            )
        )
        fig_r_spd.add_trace(
            go.Scatter(
                x=sweep_df["speed_kmh"],
                y=sweep_df["range_usable_km"],
                mode="lines",
                name=f"Usable Range (to {result['soc_min']:.0f}% SOC)",
                line=dict(color="#0d9488", width=2.5, dash="dash"),
                hovertemplate="Speed: %{x:.0f} km/h<br>Usable Range: %{y:.1f} km<extra></extra>",
            )
        )
        fig_r_spd.add_hline(
            y=result["distance_km"],
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"Trip: {result['distance_km']:.0f} km",
            annotation_position="top right",
        )
        fig_r_spd.add_trace(
            go.Scatter(
                x=[result["speed_kmh"]],
                y=[result["range_usable_km"]],
                mode="markers",
                name=f"Selected ({result['mode']})",
                marker=dict(size=13, color="#ea580c", symbol="diamond"),
                hovertemplate="Selected Usable Range: %{y:.1f} km<extra></extra>",
            )
        )
        fig_r_spd.update_layout(
            title=f"Driving Range vs. Speed ({result['vehicle_name']})",
            xaxis_title="Cruising Speed (km/h)",
            yaxis_title="Estimated Driving Range (km)",
            template="plotly_white",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_r_spd, width="stretch")

    # Row 2: SOC vs Distance & Grouped Bar Chart for Eco / Normal / Sport
    ch3, ch4 = st.columns(2)

    with ch3:
        fig_soc = go.Figure()
        fig_soc.add_trace(
            go.Scatter(
                x=soc_df["distance_km"],
                y=soc_df["soc_pct"],
                mode="lines",
                name=f"{result['mode']} SOC Profile",
                line=dict(color="#0d9488", width=3.2),
                fill="tozeroy",
                fillcolor="rgba(13, 148, 136, 0.12)",
                hovertemplate="Distance: %{x:.1f} km<br>SOC: %{y:.1f}%<extra></extra>",
            )
        )
        fig_soc.add_hline(
            y=result["soc_min"],
            line_dash="dash",
            line_color="#dc2626",
            line_width=2,
            annotation_text=f"Minimum Arrival SOC ({result['soc_min']:.0f}%)",
            annotation_position="bottom left",
        )
        if 0 < result["range_usable_km"] < result["distance_km"]:
            fig_soc.add_trace(
                go.Scatter(
                    x=[result["range_usable_km"]],
                    y=[result["soc_min"]],
                    mode="markers+text",
                    name="Hits Min SOC",
                    text=[f"Min SOC @ {result['range_usable_km']:.1f} km"],
                    textposition="top right",
                    marker=dict(size=10, color="#dc2626", symbol="x"),
                )
            )
        if result["is_depleted"] and 0 < result["range_total_km"] < result["distance_km"]:
            fig_soc.add_trace(
                go.Scatter(
                    x=[result["range_total_km"]],
                    y=[0.0],
                    mode="markers+text",
                    name="Battery Empty (0%)",
                    text=[f"0% @ {result['range_total_km']:.1f} km"],
                    textposition="top center",
                    marker=dict(size=11, color="#7f1d1d", symbol="x"),
                )
            )
        fig_soc.update_layout(
            title=f"Battery SOC vs. Distance ({result['mode']} Mode)",
            xaxis_title="Distance Travelled (km)",
            yaxis_title="Battery State of Charge (%)",
            yaxis=dict(range=[0, 105]),
            template="plotly_white",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_soc, width="stretch")

    with ch4:
        fig_modes = make_subplots(specs=[[{"secondary_y": True}]])
        fig_modes.add_trace(
            go.Bar(
                name="Trip Energy (kWh)",
                x=modes_df["mode"],
                y=modes_df["trip_energy_kwh"],
                marker_color="#0d9488",
                text=[f"{v:.2f}" for v in modes_df["trip_energy_kwh"]],
                textposition="outside",
                hovertemplate="%{x}<br>Trip Energy: %{y:.2f} kWh<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_modes.add_trace(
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
        fig_modes.add_trace(
            go.Bar(
                name="Journey Time (h)",
                x=modes_df["mode"],
                y=modes_df["time_hours"],
                marker_color="#f59e0b",
                text=[f"{v:.2f} h" for v in modes_df["time_hours"]],
                textposition="outside",
                hovertemplate="%{x}<br>Journey Time: %{y:.2f} h<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_modes.update_layout(
            barmode="group",
            title=f"Driving Mode Comparison: Energy, Final SOC & Time ({result['vehicle_name']})",
            xaxis_title="Driving Mode",
            template="plotly_white",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_modes.update_yaxes(title_text="Energy (kWh) / Final SOC (%)", secondary_y=False)
        fig_modes.update_yaxes(title_text="Journey Time (hours)", secondary_y=True)
        st.plotly_chart(fig_modes, width="stretch")

    # Row 3: All 10 Vehicles Comparison Bar Chart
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

    fig_veh = go.Figure(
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
    fig_veh.update_layout(
        title=(
            f"All 10 EV Models — {veh_metric} "
            f"({result['mode']} {result['speed_kmh']:.0f} km/h, {wind_desc}, "
            f"{result['load_mass_kg']:.0f} kg load)"
        ),
        xaxis_title="Electric Vehicle Model (orange = selected vehicle, gray = not feasible)",
        yaxis_title=veh_metric,
        xaxis_tickangle=-25,
        template="plotly_white",
        height=440,
    )
    st.plotly_chart(fig_veh, width="stretch")

    # -----------------------------------------------------------------------
    # SECTION D: Scenario Analysis and Engineering Recommendation
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Section D: Scenario Analysis and Engineering Recommendation</div>',
        unsafe_allow_html=True,
    )

    rec = generate_recommendation(
        modes_df=modes_df,
        vehicle_name=result["vehicle_name"],
        distance_km=active["distance_km"],
        soc_min=active["soc_min"],
        max_time_hours=active["max_time_hours"],
        heating_on=active["heating_on"],
    )
    rec_cls = "rec-card" if rec["has_feasible"] else "rec-card alert"
    rec_heading = "✅ Engineering Recommendation" if rec["has_feasible"] else "⚠️ No Feasible Mode Found"
    st.markdown(
        f'<div class="{rec_cls}"><strong>{rec_heading}:</strong> {rec["sentence"]}</div>',
        unsafe_allow_html=True,
    )
    if not rec["has_feasible"] and rec.get("failures"):
        with st.expander("Why each driving mode failed"):
            for item in rec["failures"]:
                st.write(f"- {item}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Driving Modes (Eco / Normal / Sport)",
            "2. No Wind vs. Headwind (-10 km/h)",
            "3. Two Vehicles (Model 3 RWD vs. Atto 3)",
            "4. Full 72-Scenario Matrix & CSV Export",
        ]
    )

    # Tab 1: Three modes comparison table
    with tab1:
        st.caption(
            f"Comparison for **{result['vehicle_name']}** on a **{result['distance_km']:.0f} km** "
            f"trip ({wind_desc}, {result['load_mass_kg']:.0f} kg load, "
            f"{result['soc_initial']:.0f}% initial SOC, {result['soc_min']:.0f}% min SOC, "
            f"{result['max_time_hours']:.2f} h max time, {heat_desc})."
        )
        t1_df = modes_df[
            [
                "mode",
                "speed_kmh",
                "f_roll_n",
                "f_aero_n",
                "p_bat_kw",
                "e100_kwh",
                "trip_energy_kwh",
                "range_total_km",
                "range_usable_km",
                "time_hours",
                "soc_final",
                "feasibility_label",
                "reason_text",
            ]
        ].rename(
            columns={
                "mode": "Mode",
                "speed_kmh": "Speed (km/h)",
                "f_roll_n": "Fr (N)",
                "f_aero_n": "Faero (N)",
                "p_bat_kw": "Pbat (kW)",
                "e100_kwh": "E100 (kWh/100 km)",
                "trip_energy_kwh": "Etrip (kWh)",
                "range_total_km": "Total Range (km)",
                "range_usable_km": "Usable Range (km)",
                "time_hours": "Time (h)",
                "soc_final": "Final SOC (%)",
                "feasibility_label": "Feasible",
                "reason_text": "Notes",
            }
        )
        st.dataframe(
            t1_df.style.format(
                {
                    "Speed (km/h)": "{:.0f}",
                    "Fr (N)": "{:.2f}",
                    "Faero (N)": "{:.2f}",
                    "Pbat (kW)": "{:.2f}",
                    "E100 (kWh/100 km)": "{:.2f}",
                    "Etrip (kWh)": "{:.2f}",
                    "Total Range (km)": "{:.1f}",
                    "Usable Range (km)": "{:.1f}",
                    "Time (h)": "{:.2f}",
                    "Final SOC (%)": "{:.1f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
        )

    # Tab 2: No wind vs headwind -10 km/h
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
        t2_df = wind_df[
            [
                "mode",
                "speed_kmh",
                "wind_condition",
                "f_aero_n",
                "p_bat_kw",
                "e100_kwh",
                "trip_energy_kwh",
                "range_total_km",
                "soc_final",
                "time_hours",
                "feasibility_label",
            ]
        ].rename(
            columns={
                "mode": "Mode",
                "speed_kmh": "Speed (km/h)",
                "wind_condition": "Wind Condition",
                "f_aero_n": "Faero (N)",
                "p_bat_kw": "Pbat (kW)",
                "e100_kwh": "E100 (kWh/100 km)",
                "trip_energy_kwh": "Etrip (kWh)",
                "range_total_km": "Total Range (km)",
                "soc_final": "Final SOC (%)",
                "time_hours": "Time (h)",
                "feasibility_label": "Feasible",
            }
        )
        st.dataframe(
            t2_df.style.format(
                {
                    "Speed (km/h)": "{:.0f}",
                    "Faero (N)": "{:.2f}",
                    "Pbat (kW)": "{:.2f}",
                    "E100 (kWh/100 km)": "{:.2f}",
                    "Etrip (kWh)": "{:.2f}",
                    "Total Range (km)": "{:.1f}",
                    "Final SOC (%)": "{:.1f}",
                    "Time (h)": "{:.2f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
        )

        # Quick headwind penalty plot
        fig_wind = px.bar(
            wind_df,
            x="mode",
            y="trip_energy_kwh",
            color="wind_condition",
            barmode="group",
            text_auto=".2f",
            title=f"No Wind vs. Headwind (-10 km/h) Energy Penalty — {result['vehicle_name']}",
            labels={
                "mode": "Driving Mode",
                "trip_energy_kwh": "Total Trip Energy (kWh)",
                "wind_condition": "Wind Condition",
            },
            color_discrete_map={
                "No wind (0 km/h)": "#0d9488",
                "Headwind (-10 km/h)": "#dc2626",
            },
            template="plotly_white",
        )
        fig_wind.update_layout(height=350)
        st.plotly_chart(fig_wind, width="stretch")

    # Tab 3: Side-by-side comparison of Tesla Model 3 RWD and BYD Atto 3
    with tab3:
        st.caption(
            f"Mandatory two-vehicle comparison (**Tesla Model 3 RWD** vs **BYD Atto 3**) under "
            f"current conditions: **{result['distance_km']:.0f} km**, **{wind_desc}**, "
            f"**{result['load_mass_kg']:.0f} kg** load, **{result['soc_initial']:.0f}%** initial SOC, "
            f"**{result['soc_min']:.0f}%** min SOC, **{result['max_time_hours']:.2f} h** max time, "
            f"**{heat_desc}**."
        )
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
        t3_df = two_df[
            [
                "vehicle_name",
                "mode",
                "speed_kmh",
                "battery_kwh",
                "total_mass_kg",
                "f_roll_n",
                "f_aero_n",
                "e100_kwh",
                "trip_energy_kwh",
                "range_usable_km",
                "time_hours",
                "soc_final",
                "feasibility_label",
            ]
        ].rename(
            columns={
                "vehicle_name": "Vehicle",
                "mode": "Mode",
                "speed_kmh": "Speed (km/h)",
                "battery_kwh": "Battery (kWh)",
                "total_mass_kg": "Total Mass (kg)",
                "f_roll_n": "Fr (N)",
                "f_aero_n": "Faero (N)",
                "e100_kwh": "E100 (kWh/100 km)",
                "trip_energy_kwh": "Etrip (kWh)",
                "range_usable_km": "Usable Range (km)",
                "time_hours": "Time (h)",
                "soc_final": "Final SOC (%)",
                "feasibility_label": "Feasible",
            }
        )
        st.dataframe(
            t3_df.style.format(
                {
                    "Speed (km/h)": "{:.0f}",
                    "Battery (kWh)": "{:.1f}",
                    "Total Mass (kg)": "{:.0f}",
                    "Fr (N)": "{:.2f}",
                    "Faero (N)": "{:.2f}",
                    "E100 (kWh/100 km)": "{:.2f}",
                    "Etrip (kWh)": "{:.2f}",
                    "Usable Range (km)": "{:.1f}",
                    "Time (h)": "{:.2f}",
                    "Final SOC (%)": "{:.1f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
        )

        fig_two = px.bar(
            two_df,
            x="mode",
            y="e100_kwh",
            color="vehicle_name",
            barmode="group",
            text_auto=".2f",
            title="Tesla Model 3 RWD vs. BYD Atto 3 — Energy Consumption (kWh/100 km)",
            labels={
                "mode": "Driving Mode",
                "e100_kwh": "Energy Consumption (kWh/100 km)",
                "vehicle_name": "Vehicle",
            },
            color_discrete_map={
                "Tesla Model 3 RWD": "#1d4ed8",
                "BYD Atto 3": "#0d9488",
            },
            template="plotly_white",
        )
        fig_two.update_layout(height=350)
        st.plotly_chart(fig_two, width="stretch")

    # Tab 4: Full 72-scenario matrix with interactive filters & CSV download
    with tab4:
        st.caption(
            f"Full mandatory matrix: **2 vehicles** (Tesla Model 3 RWD, BYD Atto 3) × "
            f"**3 modes** (Eco, Normal, Sport) × **2 winds** (0, −10 km/h) × "
            f"**3 loads** (150, 300, 450 kg) × **2 initial SOCs** (80%, 50%) = **72 scenarios** "
            f"on a **250 km** trip (evaluated with current min SOC **{active['soc_min']:.0f}%**, "
            f"max time **{active['max_time_hours']:.2f} h**, and **{heat_desc}**)."
        )
        matrix_df = build_full_scenario_matrix(
            df_vehicles=df_vehicles,
            soc_min=active["soc_min"],
            max_time_hours=active["max_time_hours"],
            heating_on=active["heating_on"],
            distance_km=CONFIG["matrix_distance_km"],
        )

        f1, f2, f3, f4, f5 = st.columns(5)
        with f1:
            flt_veh = st.multiselect(
                "Vehicle",
                options=sorted(matrix_df["Vehicle"].unique()),
                default=sorted(matrix_df["Vehicle"].unique()),
                key="flt_veh",
            )
        with f2:
            flt_mode = st.multiselect(
                "Mode",
                options=["Eco", "Normal", "Sport"],
                default=["Eco", "Normal", "Sport"],
                key="flt_mode",
            )
        with f3:
            flt_wind = st.multiselect(
                "Wind",
                options=list(matrix_df["Wind"].unique()),
                default=list(matrix_df["Wind"].unique()),
                key="flt_wind",
            )
        with f4:
            flt_load = st.multiselect(
                "Load (kg)",
                options=sorted(matrix_df["Load (kg)"].unique()),
                default=sorted(matrix_df["Load (kg)"].unique()),
                key="flt_load",
            )
        with f5:
            flt_feas = st.multiselect(
                "Feasibility",
                options=["Feasible", "Not Feasible"],
                default=["Feasible", "Not Feasible"],
                key="flt_feas",
            )

        filtered_matrix = matrix_df[
            matrix_df["Vehicle"].isin(flt_veh)
            & matrix_df["Mode"].isin(flt_mode)
            & matrix_df["Wind"].isin(flt_wind)
            & matrix_df["Load (kg)"].isin(flt_load)
            & matrix_df["Feasible"].isin(flt_feas)
        ].reset_index(drop=True)

        total_shown = len(filtered_matrix)
        feasible_shown = int((filtered_matrix["Feasible"] == "Feasible").sum())
        not_feas_shown = total_shown - feasible_shown

        sm1, sm2, sm3 = st.columns(3)
        sm1.metric("Scenarios Shown", f"{total_shown} / {len(matrix_df)}")
        sm2.metric("Feasible", f"{feasible_shown}")
        sm3.metric("Not Feasible", f"{not_feas_shown}")

        st.dataframe(
            filtered_matrix.style.format(
                {
                    "Speed (km/h)": "{:.0f}",
                    "Wind (km/h)": "{:.0f}",
                    "Load (kg)": "{:.0f}",
                    "Initial SOC (%)": "{:.0f}",
                    "Distance (km)": "{:.0f}",
                    "Fr (N)": "{:.2f}",
                    "Faero (N)": "{:.2f}",
                    "Pbat (kW)": "{:.2f}",
                    "E100 (kWh/100 km)": "{:.2f}",
                    "Etrip (kWh)": "{:.2f}",
                    "Range (km)": "{:.1f}",
                    "Usable Range (km)": "{:.1f}",
                    "Time (h)": "{:.2f}",
                    "Final SOC (%)": "{:.1f}",
                }
            ).map(style_feasibility_cell, subset=["Feasible"]),
            width="stretch",
            hide_index=True,
            height=420,
        )

        csv_bytes = filtered_matrix.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Scenario Matrix (CSV)",
            data=csv_bytes,
            file_name="ev_scenario_matrix.csv",
            mime="text/csv",
        )

    # Assumptions & Limitations note
    with st.expander("📘 Modeling Assumptions, Dataset Notes & Reference"):
        st.markdown(
            """
            - **Reference:** Wang, J., Besselink, I., & Nijmeijer, H. (2018). *Battery electric vehicle energy consumption prediction for a trip based on route information.* Proceedings of the Institution of Mechanical Engineers, Part D: Journal of Automobile Engineering, 232(11), 1528–1542.
            - **Assumptions:** Flat road (α = 0, F_g = 0), constant cruising speed per mode (F_m = 0), acceleration/deceleration and regenerative braking neglected, constant drivetrain efficiency (η = 0.95), constant rolling resistance (f_r = 0.012), air density (ρ = 1.2 kg/m³), gravitational acceleration (g = 9.81 m/s²), and auxiliary power of 210 W (1000 W when heating is ON).
            - **Physical SOC Constraint:** Any calculated final SOC below 0% is **clipped at 0.0%** and flagged as **Not Feasible**.
            - **Dataset Provenance:** All 10 vehicles come strictly from `ev_dataset.csv`. Where official frontal area was unavailable (*Nissan Leaf 75 kWh, BYD Atto 3, MG ZS EV, Kia EV6 Long Range, Hyundai Ioniq 6 Long Range RWD*), it is estimated using the standard `0.85 × height × width` approximation.
            """
        )

    # Footer with Group Members
    st.markdown(
        """
        <div class="app-footer">
            <strong>Interactive EV Motorway Energy Consumption Analyzer</strong><br>
            Introduction to Computer Programming for Data Science (Session 2025, 3rd Semester) &bull;
            Automotive Engineering Department, UET Lahore<br>
            <strong>Group Members:</strong> Muhammad Waleed Ahmed (Roll No 12) &amp;
            Muhammad Sawaiz Ahmed (Roll No 19)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
