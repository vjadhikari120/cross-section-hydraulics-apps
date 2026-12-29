# Cross-section hydraulics apps

Streamlit tools for the fixed channel cross-section at the Devghat station, built from drone DEM banks and ADCP bed elevations (`master_profile.csv`).

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `apr_calculator_app.py` | Area, wetted perimeter and hydraulic radius for any water surface elevation, one value or a batch CSV, with a cross-section plot. | `daily_APR_results.csv` (download) |
| `slope_feasibility_app.py` | For each date, shows which combinations of Manning n and slope can reproduce the gauge discharge, with required-slope matrices and n versus R fits. | `daily_n_slope_feasibility.csv` (download) |

## Data

`master_profile.csv` with columns `chainage` (m) and `elevation` (m), placed next to the scripts. A small example for the Devghat cross-section is in the `manning-discharge-seasonal-n` project (`data/master_profile.csv`).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
streamlit run apr_calculator_app.py
streamlit run slope_feasibility_app.py
```

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
