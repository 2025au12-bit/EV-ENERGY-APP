# EV Motorway Energy Consumption Analysis & Optimization

Interactive Python application built with **Streamlit** and **Plotly** to analyze and optimize electric vehicle (EV) motorway energy consumption, driving range, journey time, and remaining battery state of charge (SOC).

- **Course:** Introduction to Computer Programming for Data Science (Session 2025, 3rd Semester)
- **Department:** Automotive Engineering Department, UET Lahore
- **Group Members:**
  - Muhammad Waleed Ahmed (Roll No 12)
  - Muhammad Sawaiz Ahmed (Roll No 19)

---

## Project Files

| File | Description |
| --- | --- |
| `app.py` | Interactive Streamlit GUI organized into Sections A, B, C, and D |
| `model.py` | Physics equations, configuration constants (`CONFIG`), input validation, and scenario analysis engine |
| `ev_dataset.csv` | Verified 10-vehicle EV dataset (no invented values) |
| `requirements.txt` | Python dependencies (`streamlit`, `pandas`, `numpy`, `plotly`) |
| `README.md` | Setup and usage instructions |

---

## How to Run

1. Open a terminal inside the project directory (`ev_energy_app`):
   ```bash
   cd ev_energy_app
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the application:
   ```bash
   streamlit run app.py
   ```

---

## Mathematical Model

Based on Wang, Besselink, & Nijmeijer (2018), simplified for constant-speed flat-road motorway driving (`alpha = 0`, `F_g = F_m = 0`):

- **Total mass:** `m = m_curb + m_load` (kg), with `g = 9.81 m/s²`
- **Rolling resistance:** `Fr = fr * m * g` (N), with `fr = 0.012`
- **Aerodynamic resistance:** `Faero = 0.5 * rho * Cd * Af * (v - W)^2` (N), with `rho = 1.2 kg/m³`, `v = V / 3.6`, `W = W_kmh / 3.6` (tailwind `W > 0`, headwind `W < 0`)
- **Auxiliary power:** `Paux = 210 W` (basic) or `1000 W` (cabin heating ON)
- **Battery power:** `Pbat = ((Fr + Faero) * v) / eta + Paux` (W), with `eta = 0.95`
- **Journey time:** `t = D / V` (hours)
- **Trip energy:** `Etrip = Pbat * t / 1000` (kWh)
- **Energy per 100 km:** `E100 = (Etrip / D) * 100` (kWh/100 km)
- **Available energy:** `Eavail = Cb * SOC_initial / 100` (kWh)
- **Total driving range (to 0%):** `R = (Eavail / E100) * 100` (km)
- **Usable driving range (to SOC_min):** `R_usable = Cb * (SOC_initial - SOC_min) / 100 / E100 * 100` (km)
- **Remaining SOC:** `SOC_final = SOC_initial - (Etrip / Cb) * 100` (%) — clipped at `0.0%` if depleted, never displayed as negative.

---

## Dataset Notes

- All 10 vehicles are stored verbatim in `ev_dataset.csv`.
- Official/published frontal areas: Tesla Model 3 RWD, Tesla Model 3 Long Range AWD, Tesla Model Y Long Range, Hyundai Ioniq 5 Standard Range RWD, Hyundai Ioniq 5 Long Range AWD.
- Estimated frontal areas (`0.85 × height × width`): Nissan Leaf 75 kWh, BYD Atto 3, MG ZS EV, Kia EV6 Long Range, Hyundai Ioniq 6 Long Range RWD.
