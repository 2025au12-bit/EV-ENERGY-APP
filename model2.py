"""
Physics model and scenario-analysis engine for EV motorway energy consumption.

Course: Introduction to Computer Programming for Data Science (Session 2025, 3rd Semester)
Department: Automotive Engineering Department, UET Lahore
Group Members: Muhammad Waleed Ahmed (Roll No 12), Muhammad Sawaiz Ahmed (Roll No 19)

Reference:
    Wang, J., Besselink, I., & Nijmeijer, H. (2018). Battery electric vehicle energy
    consumption prediction for a trip based on route information. Proceedings of the
    Institution of Mechanical Engineers, Part D: Journal of Automobile Engineering,
    232(11), 1528-1542. https://doi.org/10.1177/0954407017729938
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration Dictionary: Constants, Driving Modes, Defaults & Limits
# ---------------------------------------------------------------------------
CONFIG: Dict[str, Any] = {
    # Physical constants (from assignment PDF)
    "g": 9.81,                # Gravitational acceleration (m/s^2)
    "fr": 0.012,              # Rolling resistance coefficient (-)
    "rho": 1.2,               # Air density (kg/m^3)
    "eta": 0.95,              # Constant drivetrain efficiency (-)
    "p_aux_base": 210.0,      # Basic auxiliary power without heating (W)
    "p_aux_heat": 1000.0,     # Auxiliary power with heating enabled (W)

    # Fixed motorway driving modes: mode name -> speed (km/h)
    "driving_modes": {
        "Eco": 60.0,
        "Normal": 80.0,
        "Sport": 100.0,
    },

    # Permitted motorway speed range for sweep plots (km/h)
    "speed_sweep_min": 40.0,
    "speed_sweep_max": 130.0,
    "speed_sweep_step": 1.0,

    # Default GUI inputs (Section A)
    "defaults": {
        "manufacturer": "Tesla",
        "model": "Model 3 RWD",
        "mode": "Normal",
        "distance_km": 250.0,
        "load_mass_kg": 150.0,
        "max_time_hours": 4.5,
        "soc_initial": 80.0,
        "wind_kmh": 0.0,
        "soc_min": 10.0,
        "heating_on": False,
    },

    # Input validation bounds
    "limits": {
        "distance_min": 1.0,
        "distance_max": 2000.0,
        "load_min": 0.0,
        "load_max": 1000.0,
        "max_time_min": 0.1,
        "max_time_max": 48.0,
        "soc_initial_min": 10.0,
        "soc_initial_max": 100.0,
        "wind_min": -20.0,
        "wind_max": 20.0,
        "soc_min_low": 0.0,
        "soc_min_high": 50.0,
    },

    # Mandatory comparison settings (Section D)
    "comparison_vehicles": [
        ("Tesla", "Model 3 RWD"),
        ("BYD", "Atto 3"),
    ],
    "matrix_winds_kmh": [0.0, -10.0],
    "matrix_loads_kg": [150.0, 300.0, 450.0],
    "matrix_socs_pct": [80.0, 50.0],
    "matrix_distance_km": 250.0,

    # Expected CSV schema
    "dataset_columns": [
        "manufacturer",
        "model",
        "battery_kwh",
        "curb_mass_kg",
        "cd",
        "frontal_area_m2",
    ],
}

# Floating-point tolerance for boundary comparisons
_EPS = 1e-9

# Metadata note documenting frontal-area data provenance from the assignment notes
ESTIMATED_AREA_MODELS = {
    "Leaf 75 kWh",
    "Atto 3",
    "ZS EV",
    "EV6 Long Range",
    "Ioniq 6 Long Range RWD",
}


# ---------------------------------------------------------------------------
# Dataset Loading & Validation
# ---------------------------------------------------------------------------
def load_vehicle_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the EV specifications dataset from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Vehicle dataset not found at: {path}")

    df = pd.read_csv(path)
    required_cols: List[str] = CONFIG["dataset_columns"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    numeric_cols = ["battery_kwh", "curb_mass_kg", "cd", "frontal_area_m2"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (df[col] <= 0).any():
            raise ValueError(f"Dataset column '{col}' must contain strictly positive values.")

    df["manufacturer"] = df["manufacturer"].astype(str).str.strip()
    df["model"] = df["model"].astype(str).str.strip()
    df["vehicle_name"] = df["manufacturer"] + " " + df["model"]
    df["area_source"] = df["model"].apply(
        lambda m: "Estimated (0.85×H×W)" if m in ESTIMATED_AREA_MODELS else "Published"
    )
    return df


def get_vehicle_record(df: pd.DataFrame, manufacturer: str, model: str) -> Dict[str, Any]:
    """Return a single vehicle specification dictionary matching manufacturer and model."""
    match = df[(df["manufacturer"] == manufacturer) & (df["model"] == model)]
    if match.empty:
        raise ValueError(f"Vehicle not found in dataset: {manufacturer} {model}")
    return match.iloc[0].to_dict()


def validate_inputs(
    distance_km: float,
    load_mass_kg: float,
    max_time_hours: float,
    soc_initial: float,
    wind_kmh: float,
    soc_min: float,
    speed_kmh: float,
    battery_kwh: float,
    curb_mass_kg: float,
    cd: float,
    frontal_area_m2: float,
) -> None:
    """Validate all trip and vehicle inputs before running calculations."""
    limits = CONFIG["limits"]

    if battery_kwh <= 0 or curb_mass_kg <= 0 or cd <= 0 or frontal_area_m2 <= 0:
        raise ValueError("Vehicle parameters (battery, mass, Cd, frontal area) must be > 0.")
    if speed_kmh <= 0:
        raise ValueError("Vehicle speed must be strictly positive (km/h).")
    if not (limits["distance_min"] <= distance_km <= limits["distance_max"]):
        raise ValueError(
            f"Journey distance must be between {limits['distance_min']:.0f} and "
            f"{limits['distance_max']:.0f} km."
        )
    if not (limits["load_min"] <= load_mass_kg <= limits["load_max"]):
        raise ValueError(
            f"Passenger/luggage load mass must be between {limits['load_min']:.0f} and "
            f"{limits['load_max']:.0f} kg."
        )
    if not (limits["max_time_min"] <= max_time_hours <= limits["max_time_max"]):
        raise ValueError(
            f"Maximum journey time must be between {limits['max_time_min']:.1f} and "
            f"{limits['max_time_max']:.1f} hours."
        )
    if not (limits["soc_initial_min"] <= soc_initial <= limits["soc_initial_max"]):
        raise ValueError(
            f"Initial SOC must be between {limits['soc_initial_min']:.0f}% and "
            f"{limits['soc_initial_max']:.0f}%."
        )
    if not (limits["wind_min"] <= wind_kmh <= limits["wind_max"]):
        raise ValueError(
            f"Wind speed must be between {limits['wind_min']:.0f} and "
            f"{limits['wind_max']:.0f} km/h."
        )
    if not (limits["soc_min_low"] <= soc_min <= limits["soc_min_high"]):
        raise ValueError(
            f"Minimum arrival SOC must be between {limits['soc_min_low']:.0f}% and "
            f"{limits['soc_min_high']:.0f}%."
        )

    # Check relative airflow assumption (v - w >= 0)
    if kmh_to_ms(speed_kmh) < kmh_to_ms(wind_kmh):
        raise ValueError(
            "Model assumes relative airflow opposes travel (tailwind cannot exceed vehicle speed)."
        )


# ---------------------------------------------------------------------------
# Core Physics Equations (matching assignment PDF exactly)
# ---------------------------------------------------------------------------
def kmh_to_ms(speed_kmh: float) -> float:
    """Convert speed from km/h to m/s by dividing by 3.6."""
    return float(speed_kmh) / 3.6


def calculate_total_mass(curb_mass_kg: float, load_mass_kg: float) -> float:
    """Total vehicle mass: m = m_curb + m_load (kg)."""
    return float(curb_mass_kg) + float(load_mass_kg)


def calculate_rolling_resistance(
    total_mass_kg: float,
    fr: Optional[float] = None,
    g: Optional[float] = None,
) -> float:
    """Rolling resistance on a flat road (alpha = 0): Fr = fr * m * g (N)."""
    fr_val = CONFIG["fr"] if fr is None else float(fr)
    g_val = CONFIG["g"] if g is None else float(g)
    return fr_val * float(total_mass_kg) * g_val


def calculate_aero_resistance(
    speed_kmh: float,
    wind_kmh: float,
    cd: float,
    frontal_area_m2: float,
    rho: Optional[float] = None,
) -> float:
    """
    Aerodynamic resistance: Faero = 0.5 * rho * Cd * Af * (v - W)^2 (N).

    Both speed_kmh and wind_kmh are converted to m/s via division by 3.6.
    Tailwind has W > 0 (reduces relative airspeed); headwind has W < 0 (increases drag).
    """
    rho_val = CONFIG["rho"] if rho is None else float(rho)
    v_ms = kmh_to_ms(speed_kmh)
    w_ms = kmh_to_ms(wind_kmh)
    v_rel = v_ms - w_ms
    return 0.5 * rho_val * float(cd) * float(frontal_area_m2) * (v_rel ** 2)


def calculate_auxiliary_power(
    heating_on: bool,
    p_aux_base: Optional[float] = None,
    p_aux_heat: Optional[float] = None,
) -> float:
    """Auxiliary electrical power: 210 W base, 1000 W when heating is on."""
    base = CONFIG["p_aux_base"] if p_aux_base is None else float(p_aux_base)
    heat = CONFIG["p_aux_heat"] if p_aux_heat is None else float(p_aux_heat)
    return heat if heating_on else base


def calculate_battery_power(
    f_roll_n: float,
    f_aero_n: float,
    speed_kmh: float,
    p_aux_w: float,
    eta: Optional[float] = None,
) -> float:
    """
    Required battery power (W), teaching adaptation (Eq. 5):
        Pbat = ((Fr + Faero) * v) / eta + Paux
    """
    eta_val = CONFIG["eta"] if eta is None else float(eta)
    v_ms = kmh_to_ms(speed_kmh)
    return ((float(f_roll_n) + float(f_aero_n)) * v_ms) / eta_val + float(p_aux_w)


def calculate_trip_time(distance_km: float, speed_kmh: float) -> float:
    """Journey time (hours): t = D / V."""
    return float(distance_km) / float(speed_kmh)


def calculate_trip_energy(p_bat_w: float, time_hours: float) -> float:
    """Total journey energy (kWh): Etrip = Pbat * t / 1000."""
    return float(p_bat_w) * float(time_hours) / 1000.0


def calculate_energy_per_100km(trip_energy_kwh: float, distance_km: float) -> float:
    """Specific energy consumption (kWh/100 km): E100 = (Etrip / D) * 100."""
    return (float(trip_energy_kwh) / float(distance_km)) * 100.0


def calculate_available_energy(battery_kwh: float, soc_initial: float) -> float:
    """Available battery energy from initial SOC (kWh): Eavail = Cb * SOC_initial / 100."""
    return float(battery_kwh) * float(soc_initial) / 100.0


def calculate_range(available_energy_kwh: float, e100_kwh: float) -> float:
    """Total estimated driving range to 0% SOC (km): R = (Eavail / E100) * 100."""
    return (float(available_energy_kwh) / float(e100_kwh)) * 100.0


def calculate_usable_range(
    battery_kwh: float,
    soc_initial: float,
    soc_min: float,
    e100_kwh: float,
) -> float:
    """
    Usable driving range down to minimum arrival SOC (km):
        R_usable = Cb * (SOC_initial - SOC_min) / 100 / E100 * 100
    Returns 0.0 if initial SOC is at or below minimum SOC.
    """
    usable_soc_pct = max(float(soc_initial) - float(soc_min), 0.0)
    return (float(battery_kwh) * (usable_soc_pct / 100.0) / float(e100_kwh)) * 100.0


def calculate_final_soc(
    soc_initial: float,
    trip_energy_kwh: float,
    battery_kwh: float,
) -> Tuple[float, float]:
    """
    Calculate arrival SOC (%).

    Formula: SOC_final = SOC_initial - (Etrip / Cb) * 100
    Returns:
        (soc_final_clipped, soc_final_raw)
        soc_final_clipped is strictly >= 0.0 (never displays negative SOC as physically possible).
    """
    soc_raw = float(soc_initial) - (float(trip_energy_kwh) / float(battery_kwh)) * 100.0
    soc_clipped = max(soc_raw, 0.0)
    return soc_clipped, soc_raw


def evaluate_feasibility(
    soc_initial: float,
    soc_final_raw: float,
    soc_min: float,
    time_hours: float,
    max_time_hours: float,
    speed_kmh: float,
) -> Tuple[bool, List[str]]:
    """
    Evaluate trip feasibility against battery SOC, journey time, and speed constraints.

    Returns:
        (is_feasible, list_of_human_readable_reasons)
    """
    reasons: List[str] = []

    soc_ok = soc_final_raw >= (soc_min - _EPS)
    time_ok = time_hours <= (max_time_hours + _EPS)
    speed_ok = speed_kmh > 0
    initial_ok = soc_initial >= (soc_min - _EPS)

    if not initial_ok:
        reasons.append(
            f"Initial SOC ({soc_initial:.1f}%) is already below minimum arrival SOC "
            f"({soc_min:.1f}%)."
        )
    elif not soc_ok:
        if soc_final_raw < 0.0:
            reasons.append(
                f"Battery depletes completely before arrival (displayed SOC clipped to 0.0%, "
                f"below required minimum {soc_min:.1f}%)."
            )
        else:
            reasons.append(
                f"Final SOC ({soc_final_raw:.1f}%) is below minimum required SOC "
                f"({soc_min:.1f}%)."
            )

    if not time_ok:
        reasons.append(
            f"Journey time ({time_hours:.2f} h) exceeds maximum allowed time "
            f"({max_time_hours:.2f} h)."
        )

    if not speed_ok:
        reasons.append("Vehicle speed must be positive.")

    is_feasible = initial_ok and soc_ok and time_ok and speed_ok
    if is_feasible:
        reasons.append(
            f"Meets both minimum SOC ({soc_final_raw:.1f}% ≥ {soc_min:.1f}%) and "
            f"maximum journey time ({time_hours:.2f} h ≤ {max_time_hours:.2f} h)."
        )

    return is_feasible, reasons


# ---------------------------------------------------------------------------
# Full Single-Trip Simulation
# ---------------------------------------------------------------------------
def simulate_trip(
    vehicle: Dict[str, Any],
    speed_kmh: float,
    distance_km: float,
    load_mass_kg: float,
    wind_kmh: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
    mode_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the complete EV motorway energy model for one operating scenario."""
    battery_kwh = float(vehicle["battery_kwh"])
    curb_mass_kg = float(vehicle["curb_mass_kg"])
    cd = float(vehicle["cd"])
    frontal_area_m2 = float(vehicle["frontal_area_m2"])

    validate_inputs(
        distance_km=distance_km,
        load_mass_kg=load_mass_kg,
        max_time_hours=max_time_hours,
        soc_initial=soc_initial,
        wind_kmh=wind_kmh,
        soc_min=soc_min,
        speed_kmh=speed_kmh,
        battery_kwh=battery_kwh,
        curb_mass_kg=curb_mass_kg,
        cd=cd,
        frontal_area_m2=frontal_area_m2,
    )

    total_mass_kg = calculate_total_mass(curb_mass_kg, load_mass_kg)
    v_ms = kmh_to_ms(speed_kmh)
    w_ms = kmh_to_ms(wind_kmh)
    v_rel_ms = v_ms - w_ms

    f_roll_n = calculate_rolling_resistance(total_mass_kg)
    f_aero_n = calculate_aero_resistance(speed_kmh, wind_kmh, cd, frontal_area_m2)
    f_total_n = f_roll_n + f_aero_n
    p_aux_w = calculate_auxiliary_power(heating_on)
    p_bat_w = calculate_battery_power(f_roll_n, f_aero_n, speed_kmh, p_aux_w)
    p_bat_kw = p_bat_w / 1000.0

    time_hours = calculate_trip_time(distance_km, speed_kmh)
    trip_energy_kwh = calculate_trip_energy(p_bat_w, time_hours)
    e100_kwh = calculate_energy_per_100km(trip_energy_kwh, distance_km)
    available_energy_kwh = calculate_available_energy(battery_kwh, soc_initial)
    range_total_km = calculate_range(available_energy_kwh, e100_kwh)
    range_usable_km = calculate_usable_range(battery_kwh, soc_initial, soc_min, e100_kwh)

    soc_final_clipped, soc_final_raw = calculate_final_soc(
        soc_initial, trip_energy_kwh, battery_kwh
    )
    soc_used_pct = (trip_energy_kwh / battery_kwh) * 100.0
    is_depleted = soc_final_raw < -_EPS
    energy_shortfall_kwh = max(trip_energy_kwh - available_energy_kwh, 0.0)
    usable_energy_kwh = max(battery_kwh * (soc_initial - soc_min) / 100.0, 0.0)
    usable_shortfall_kwh = max(trip_energy_kwh - usable_energy_kwh, 0.0)

    is_feasible, reasons = evaluate_feasibility(
        soc_initial=soc_initial,
        soc_final_raw=soc_final_raw,
        soc_min=soc_min,
        time_hours=time_hours,
        max_time_hours=max_time_hours,
        speed_kmh=speed_kmh,
    )

    return {
        "manufacturer": vehicle["manufacturer"],
        "model": vehicle["model"],
        "vehicle_name": f"{vehicle['manufacturer']} {vehicle['model']}",
        "mode": mode_name if mode_name else f"{speed_kmh:.0f} km/h",
        "speed_kmh": float(speed_kmh),
        "speed_ms": v_ms,
        "wind_kmh": float(wind_kmh),
        "wind_ms": w_ms,
        "v_rel_ms": v_rel_ms,
        "distance_km": float(distance_km),
        "curb_mass_kg": curb_mass_kg,
        "load_mass_kg": float(load_mass_kg),
        "total_mass_kg": total_mass_kg,
        "cd": cd,
        "frontal_area_m2": frontal_area_m2,
        "battery_kwh": battery_kwh,
        "heating_on": bool(heating_on),
        "p_aux_w": p_aux_w,
        "f_roll_n": f_roll_n,
        "f_aero_n": f_aero_n,
        "f_total_n": f_total_n,
        "p_tractive_kw": (f_total_n * v_ms) / 1000.0,
        "p_loss_kw": ((f_total_n * v_ms) / CONFIG["eta"] - (f_total_n * v_ms)) / 1000.0,
        "p_bat_w": p_bat_w,
        "p_bat_kw": p_bat_kw,
        "time_hours": time_hours,
        "trip_energy_kwh": trip_energy_kwh,
        "e100_kwh": e100_kwh,
        "available_energy_kwh": available_energy_kwh,
        "usable_energy_kwh": usable_energy_kwh,
        "range_total_km": range_total_km,
        "range_usable_km": range_usable_km,
        "soc_initial": float(soc_initial),
        "soc_min": float(soc_min),
        "soc_used_pct": soc_used_pct,
        "soc_final": soc_final_clipped,
        "soc_final_raw": soc_final_raw,
        "is_depleted": is_depleted,
        "energy_shortfall_kwh": energy_shortfall_kwh,
        "usable_shortfall_kwh": usable_shortfall_kwh,
        "max_time_hours": float(max_time_hours),
        "feasible": is_feasible,
        "feasibility_label": "Feasible" if is_feasible else "Not Feasible",
        "reasons": reasons,
        "reason_text": " ".join(reasons),
    }


# ---------------------------------------------------------------------------
# Analysis & Visualization Data Generators
# ---------------------------------------------------------------------------
def generate_speed_sweep(
    vehicle: Dict[str, Any],
    distance_km: float,
    load_mass_kg: float,
    wind_kmh: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
    speed_min: Optional[float] = None,
    speed_max: Optional[float] = None,
    step: Optional[float] = None,
) -> pd.DataFrame:
    """Compute energy consumption, power, time, range, and SOC across a speed range."""
    s_min = CONFIG["speed_sweep_min"] if speed_min is None else float(speed_min)
    s_max = CONFIG["speed_sweep_max"] if speed_max is None else float(speed_max)
    s_step = CONFIG["speed_sweep_step"] if step is None else float(step)

    speeds = np.arange(s_min, s_max + s_step * 0.5, s_step)
    rows = []
    for spd in speeds:
        res = simulate_trip(
            vehicle=vehicle,
            speed_kmh=float(spd),
            distance_km=distance_km,
            load_mass_kg=load_mass_kg,
            wind_kmh=wind_kmh,
            soc_initial=soc_initial,
            soc_min=soc_min,
            max_time_hours=max_time_hours,
            heating_on=heating_on,
        )
        rows.append(
            {
                "speed_kmh": res["speed_kmh"],
                "f_roll_n": res["f_roll_n"],
                "f_aero_n": res["f_aero_n"],
                "p_bat_kw": res["p_bat_kw"],
                "e100_kwh": res["e100_kwh"],
                "trip_energy_kwh": res["trip_energy_kwh"],
                "range_total_km": res["range_total_km"],
                "range_usable_km": res["range_usable_km"],
                "time_hours": res["time_hours"],
                "soc_final": res["soc_final"],
                "feasible": res["feasible"],
            }
        )
    return pd.DataFrame(rows)


def generate_soc_profile(result: Dict[str, Any], num_points: int = 200) -> pd.DataFrame:
    """
    Generate SOC (%) vs. distance (km) along the journey.

    Displayed SOC is clipped at 0.0% so negative SOC is never plotted as physically possible.
    """
    distance_km = result["distance_km"]
    battery_kwh = result["battery_kwh"]
    soc_initial = result["soc_initial"]
    e100_kwh = result["e100_kwh"]

    distances = np.linspace(0.0, distance_km, num_points)
    energy_used = (e100_kwh / 100.0) * distances
    soc_raw = soc_initial - (energy_used / battery_kwh) * 100.0
    soc_clipped = np.maximum(soc_raw, 0.0)

    return pd.DataFrame(
        {
            "distance_km": distances,
            "energy_used_kwh": energy_used,
            "soc_pct": soc_clipped,
            "soc_min_pct": np.full_like(distances, result["soc_min"]),
            "is_zero": soc_raw < 0.0,
        }
    )


def compare_driving_modes(
    vehicle: Dict[str, Any],
    distance_km: float,
    load_mass_kg: float,
    wind_kmh: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
) -> pd.DataFrame:
    """Compare Eco (60 km/h), Normal (80 km/h), and Sport (100 km/h) for one vehicle."""
    rows = []
    for mode_name, speed_kmh in CONFIG["driving_modes"].items():
        res = simulate_trip(
            vehicle=vehicle,
            speed_kmh=speed_kmh,
            distance_km=distance_km,
            load_mass_kg=load_mass_kg,
            wind_kmh=wind_kmh,
            soc_initial=soc_initial,
            soc_min=soc_min,
            max_time_hours=max_time_hours,
            heating_on=heating_on,
            mode_name=mode_name,
        )
        rows.append(res)
    return pd.DataFrame(rows)


def compare_wind_conditions(
    vehicle: Dict[str, Any],
    distance_km: float,
    load_mass_kg: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
    wind_values: Sequence[float] = (0.0, -10.0),
) -> pd.DataFrame:
    """Compare No Wind (0 km/h) vs Headwind (-10 km/h) across all driving modes."""
    rows = []
    for mode_name, speed_kmh in CONFIG["driving_modes"].items():
        for wind_kmh in wind_values:
            wind_label = (
                "No wind (0 km/h)"
                if abs(wind_kmh) < _EPS
                else (
                    f"Headwind ({wind_kmh:.0f} km/h)"
                    if wind_kmh < 0
                    else f"Tailwind (+{wind_kmh:.0f} km/h)"
                )
            )
            res = simulate_trip(
                vehicle=vehicle,
                speed_kmh=speed_kmh,
                distance_km=distance_km,
                load_mass_kg=load_mass_kg,
                wind_kmh=wind_kmh,
                soc_initial=soc_initial,
                soc_min=soc_min,
                max_time_hours=max_time_hours,
                heating_on=heating_on,
                mode_name=mode_name,
            )
            res["wind_condition"] = wind_label
            rows.append(res)
    return pd.DataFrame(rows)


def compare_all_vehicles(
    df_vehicles: pd.DataFrame,
    speed_kmh: float,
    distance_km: float,
    load_mass_kg: float,
    wind_kmh: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
    mode_name: Optional[str] = None,
) -> pd.DataFrame:
    """Simulate and compare all 10 EV models in the dataset under identical trip conditions."""
    rows = []
    for _, row in df_vehicles.iterrows():
        vehicle = row.to_dict()
        res = simulate_trip(
            vehicle=vehicle,
            speed_kmh=speed_kmh,
            distance_km=distance_km,
            load_mass_kg=load_mass_kg,
            wind_kmh=wind_kmh,
            soc_initial=soc_initial,
            soc_min=soc_min,
            max_time_hours=max_time_hours,
            heating_on=heating_on,
            mode_name=mode_name,
        )
        rows.append(res)
    out = pd.DataFrame(rows)
    return out.sort_values("e100_kwh", ascending=True).reset_index(drop=True)


def compare_two_vehicles(
    df_vehicles: pd.DataFrame,
    distance_km: float,
    load_mass_kg: float,
    wind_kmh: float,
    soc_initial: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
    vehicle_pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Compare Tesla Model 3 RWD and BYD Atto 3 side by side across all driving modes."""
    pairs = CONFIG["comparison_vehicles"] if vehicle_pairs is None else vehicle_pairs
    rows = []
    for mfg, mdl in pairs:
        vehicle = get_vehicle_record(df_vehicles, mfg, mdl)
        for mode_name, speed_kmh in CONFIG["driving_modes"].items():
            res = simulate_trip(
                vehicle=vehicle,
                speed_kmh=speed_kmh,
                distance_km=distance_km,
                load_mass_kg=load_mass_kg,
                wind_kmh=wind_kmh,
                soc_initial=soc_initial,
                soc_min=soc_min,
                max_time_hours=max_time_hours,
                heating_on=heating_on,
                mode_name=mode_name,
            )
            rows.append(res)
    return pd.DataFrame(rows)


def build_full_scenario_matrix(
    df_vehicles: pd.DataFrame,
    soc_min: float = 10.0,
    max_time_hours: float = 4.5,
    heating_on: bool = False,
    distance_km: Optional[float] = None,
) -> pd.DataFrame:
    """
    Build the full mandatory scenario matrix:
        2 vehicles (Tesla Model 3 RWD, BYD Atto 3)
        × 3 driving modes (Eco, Normal, Sport)
        × 2 wind speeds (0 km/h, -10 km/h)
        × 3 loads (150, 300, 450 kg)
        × 2 initial SOC levels (80%, 50%)
        = 72 scenarios on a common 250 km motorway journey.
    """
    trip_dist = CONFIG["matrix_distance_km"] if distance_km is None else float(distance_km)
    rows = []
    for mfg, mdl in CONFIG["comparison_vehicles"]:
        vehicle = get_vehicle_record(df_vehicles, mfg, mdl)
        for soc_init in CONFIG["matrix_socs_pct"]:
            for load_kg in CONFIG["matrix_loads_kg"]:
                for wind_kmh in CONFIG["matrix_winds_kmh"]:
                    wind_label = (
                        "No wind (0 km/h)"
                        if abs(wind_kmh) < _EPS
                        else f"Headwind ({wind_kmh:.0f} km/h)"
                    )
                    for mode_name, speed_kmh in CONFIG["driving_modes"].items():
                        res = simulate_trip(
                            vehicle=vehicle,
                            speed_kmh=speed_kmh,
                            distance_km=trip_dist,
                            load_mass_kg=load_kg,
                            wind_kmh=wind_kmh,
                            soc_initial=soc_init,
                            soc_min=soc_min,
                            max_time_hours=max_time_hours,
                            heating_on=heating_on,
                            mode_name=mode_name,
                        )
                        rows.append(
                            {
                                "Vehicle": res["vehicle_name"],
                                "Mode": res["mode"],
                                "Speed (km/h)": res["speed_kmh"],
                                "Wind": wind_label,
                                "Wind (km/h)": res["wind_kmh"],
                                "Load (kg)": res["load_mass_kg"],
                                "Initial SOC (%)": res["soc_initial"],
                                "Distance (km)": res["distance_km"],
                                "Fr (N)": round(res["f_roll_n"], 2),
                                "Faero (N)": round(res["f_aero_n"], 2),
                                "Pbat (kW)": round(res["p_bat_kw"], 2),
                                "E100 (kWh/100 km)": round(res["e100_kwh"], 2),
                                "Etrip (kWh)": round(res["trip_energy_kwh"], 2),
                                "Range (km)": round(res["range_total_km"], 1),
                                "Usable Range (km)": round(res["range_usable_km"], 1),
                                "Time (h)": round(res["time_hours"], 2),
                                "Final SOC (%)": round(res["soc_final"], 1),
                                "Feasible": res["feasibility_label"],
                                "Reason": res["reason_text"],
                            }
                        )
    return pd.DataFrame(rows)


def generate_recommendation(
    modes_df: pd.DataFrame,
    vehicle_name: str,
    distance_km: float,
    soc_min: float,
    max_time_hours: float,
    heating_on: bool = False,
) -> Dict[str, Any]:
    """
    Recommend the feasible driving mode with the lowest trip energy consumption.

    If no mode satisfies both SOC and journey-time constraints, return a clear
    explanation and practical mitigation suggestions.
    """
    feasible_df = modes_df[modes_df["feasible"]].sort_values("trip_energy_kwh", ascending=True)

    if not feasible_df.empty:
        best = feasible_df.iloc[0]
        alt_names = [
            f"{row['mode']} ({row['trip_energy_kwh']:.2f} kWh, {row['time_hours']:.2f} h)"
            for _, row in feasible_df.iloc[1:].iterrows()
        ]
        soc_margin = best["soc_final"] - soc_min
        time_margin = max_time_hours - best["time_hours"]

        sentence = (
            f"Recommended strategy: drive the {vehicle_name} in {best['mode']} mode "
            f"({best['speed_kmh']:.0f} km/h) for the {distance_km:.0f} km journey. "
            f"It is the most energy-efficient feasible option, consuming "
            f"{best['trip_energy_kwh']:.2f} kWh ({best['e100_kwh']:.2f} kWh/100 km) in "
            f"{best['time_hours']:.2f} hours ({time_margin:.2f} h below the "
            f"{max_time_hours:.2f} h limit) and arriving with {best['soc_final']:.1f}% SOC "
            f"({soc_margin:.1f} percentage points above the {soc_min:.1f}% minimum)."
        )
        if alt_names:
            sentence += f" Other feasible options: {', '.join(alt_names)}."

        return {
            "has_feasible": True,
            "best_mode": str(best["mode"]),
            "sentence": sentence,
            "suggestions": [],
        }

    # No feasible mode found
    failure_parts = [
        f"{row['mode']} ({row['speed_kmh']:.0f} km/h): {row['reason_text']}"
        for _, row in modes_df.iterrows()
    ]
    suggestions = [
        "lower the cruising speed (e.g., Eco 60 km/h if within your time limit)",
        "reduce passenger/luggage load mass",
        "start with a higher initial battery SOC",
        "plan an en-route charging stop",
    ]
    if heating_on:
        suggestions.append("turn off the cabin heating system to save 790 W of auxiliary power")

    sentence = (
        f"No driving mode (Eco, Normal, or Sport) is feasible for the {vehicle_name} "
        f"on this {distance_km:.0f} km trip under the current constraints "
        f"(minimum arrival SOC {soc_min:.1f}%, maximum time {max_time_hours:.2f} h). "
        f"To make the trip feasible, consider: {', '.join(suggestions[:-1])}, "
        f"or {suggestions[-1]}."
    )
    return {
        "has_feasible": False,
        "best_mode": None,
        "sentence": sentence,
        "suggestions": suggestions,
        "failures": failure_parts,
    }
