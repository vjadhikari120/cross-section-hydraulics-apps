"""Cross-Section Hydraulics Calculator — Streamlit App

Loads the FIXED channel geometry (master_profile.csv — built once
from drone DEM banks + ADCP bed elevation), and lets you compute
Area (A), Wetted Perimeter (P), and Hydraulic Radius (R) for ANY
water surface elevation (WSE) you type in — single value or a
batch CSV of many dates at once.

Run with:
  streamlit run apr_calculator_app.py
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Cross-Section A / P / R Calculator", layout="wide")

# LOAD THE FIXED MASTER PROFILE
PROFILE_PATH = os.path.join(os.path.dirname(__file__), "master_profile.csv")


@st.cache_data
def load_profile(path):
    df = pd.read_csv(path)
    df = df.sort_values("chainage").reset_index(drop=True)
    return df


if not os.path.exists(PROFILE_PATH):
    st.error(f"master_profile.csv not found next to this script. Expected at: {PROFILE_PATH}")
    st.stop()

profile = load_profile(PROFILE_PATH)


# CORE HYDRAULIC GEOMETRY FUNCTION
def compute_APR(profile_df, wse):
    """
    Slices the fixed station-vs-elevation profile at a given WSE.
    Returns Area (m2), Wetted Perimeter (m), Hydraulic Radius (m),
    and wetted Top Width (m).
    """
    x = profile_df["chainage"].values
    z = profile_df["elevation"].values
    n = len(x)

    area = 0.0
    perimeter = 0.0
    top_width = 0.0

    for i in range(n - 1):
        x1, z1 = x[i], z[i]
        x2, z2 = x[i + 1], z[i + 1]
        d1 = wse - z1  # positive = underwater
        d2 = wse - z2

        if d1 <= 0 and d2 <= 0:
            continue  # segment fully dry

        elif d1 > 0 and d2 > 0:
            # segment fully wet
            seg_dx = x2 - x1
            area += (d1 + d2) / 2 * seg_dx
            perimeter += np.sqrt(seg_dx**2 + (z2 - z1) ** 2)
            top_width += seg_dx

        else:
            # segment crosses the water line -> find the crossing point
            t = d1 / (d1 - d2)
            x_cross = x1 + t * (x2 - x1)

            if d1 > 0:
                seg_dx = x_cross - x1
                area += (d1 + 0) / 2 * seg_dx
                perimeter += np.sqrt(seg_dx**2 + (wse - z1) ** 2)
            else:
                seg_dx = x2 - x_cross
                area += (0 + d2) / 2 * seg_dx
                perimeter += np.sqrt(seg_dx**2 + (z2 - wse) ** 2)

            top_width += seg_dx

    R = area / perimeter if perimeter > 0 else np.nan
    return {
        "wse": wse,
        "area_m2": round(area, 3),
        "wetted_perimeter_m": round(perimeter, 3),
        "hydraulic_radius_m": round(R, 4) if not np.isnan(R) else np.nan,
        "top_width_m": round(top_width, 3),
    }


def plot_cross_section(profile_df, wse, result):
    x = profile_df["chainage"].values
    z = profile_df["elevation"].values
    z_capped = np.minimum(z, wse)  # elevation, but never above the water line

    fig = go.Figure()

    # 1) invisible baseline at the WSE level, across the full chainage range —
    #    this is what the next trace fills DOWN to, giving the wetted-area shading
    fig.add_trace(
        go.Scatter(
            x=x,
            y=np.full_like(x, wse, dtype=float),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # 2) the profile capped at WSE, filled against trace 1 above -> shaded wetted area
    fig.add_trace(
        go.Scatter(
            x=x,
            y=z_capped,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(70,130,180,0.35)",
            name="Wetted area",
            hoverinfo="skip",
        )
    )

    # 3) the real bed/bank profile on top, for reference
    fig.add_trace(
        go.Scatter(
            x=x,
            y=z,
            mode="lines",
            name="Channel bed/bank profile",
            line=dict(color="saddlebrown", width=2),
        )
    )

    fig.add_hline(
        y=wse,
        line_dash="dash",
        line_color="royalblue",
        annotation_text=f"WSE = {wse:.3f} m",
        annotation_position="top left",
    )

    fig.update_layout(
        xaxis_title="Chainage / distance along transect (m)",
        yaxis_title="Elevation (m)",
        height=500,
        margin=dict(t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# SIDEBAR — mode selection
st.sidebar.title("Mode")
mode = st.sidebar.radio("Choose input mode", ["Single value", "Batch CSV (many dates)"])

st.title("Cross-Section Hydraulics Calculator")
st.caption(
    "Fixed channel geometry (drone DEM banks + ADCP bed), sliced at any water "
    "surface elevation to compute Area, Wetted Perimeter, and Hydraulic Radius."
)

profile_min_elev = profile["elevation"].min()
profile_max_elev = profile["elevation"].max()
st.sidebar.markdown(
    f"**Profile elevation range:** {profile_min_elev:.2f} – {profile_max_elev:.2f} m  \n"
    f"**Profile chainage range:** {profile['chainage'].min():.2f} – {profile['chainage'].max():.2f} m"
)

# MODE 1 — SINGLE VALUE
if mode == "Single value":
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Input")
        wse_input = st.number_input(
            "Water Surface Elevation (WSE, m)",
            min_value=float(profile_min_elev - 5),
            max_value=float(profile_max_elev + 5),
            value=float(round((profile_min_elev + profile_max_elev) / 2, 2)),
            step=0.01,
            format="%.3f",
        )
        swot_width_check = st.number_input(
            "Optional: SWOT-reported width (m) — for comparison only, not used in calculation",
            min_value=0.0,
            value=0.0,
            step=0.1,
        )

        if wse_input <= profile_min_elev:
            st.warning(
                "WSE is at or below the lowest point in the profile — channel would be fully dry (A, P, R = 0)."
            )
        if wse_input >= profile_max_elev:
            st.warning(
                "WSE is at or above the highest bank point — water would overtop both banks. Results may be unrealistic / extrapolated."
            )

        result = compute_APR(profile, wse_input)

        st.subheader("Results")
        st.metric("Area (A)", f"{result['area_m2']:.2f} m²")
        st.metric("Wetted Perimeter (P)", f"{result['wetted_perimeter_m']:.2f} m")
        st.metric("Hydraulic Radius (R = A/P)", f"{result['hydraulic_radius_m']:.3f} m")
        st.metric("Computed Top Width", f"{result['top_width_m']:.2f} m")

        if swot_width_check > 0:
            diff = result["top_width_m"] - swot_width_check
            pct = (diff / swot_width_check) * 100
            st.caption(f"Difference vs SWOT-reported width: {diff:+.2f} m ({pct:+.1f}%)")

    with col2:
        st.subheader("Cross-Section Plot")
        fig = plot_cross_section(profile, wse_input, result)
        st.plotly_chart(fig, use_container_width=True)

# MODE 2 — BATCH CSV
else:
    st.subheader("Batch mode")
    st.write(
        "Upload a CSV with at least a **date** column and a **wse** column "
        "(water surface elevation in meters, same datum as the drone DEM profile). "
        "An optional **swot_width** column can be included for comparison."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.write("Preview of uploaded file:")
        st.dataframe(batch_df.head())

        date_col = st.selectbox("Which column is the date?", batch_df.columns, index=0)
        wse_col = st.selectbox(
            "Which column is the WSE?", batch_df.columns, index=min(1, len(batch_df.columns) - 1)
        )
        width_col_options = ["(none)"] + list(batch_df.columns)
        width_col = st.selectbox(
            "Optional: which column is SWOT-reported width?", width_col_options
        )

        if st.button("Compute A / P / R for all rows"):
            results = []
            for _, row in batch_df.iterrows():
                wse_val = row[wse_col]
                if pd.isna(wse_val):
                    results.append({"date": row[date_col], "status": "missing_wse"})
                    continue
                r = compute_APR(profile, float(wse_val))
                r["date"] = row[date_col]
                r["status"] = "ok"
                if width_col != "(none)" and not pd.isna(row[width_col]):
                    r["swot_width_m"] = row[width_col]
                    r["width_diff_m"] = round(r["top_width_m"] - row[width_col], 3)
                results.append(r)

            out_df = pd.DataFrame(results)
            cols_order = [
                "date",
                "wse",
                "area_m2",
                "wetted_perimeter_m",
                "hydraulic_radius_m",
                "top_width_m",
            ]
            if "swot_width_m" in out_df.columns:
                cols_order += ["swot_width_m", "width_diff_m"]
            cols_order += ["status"]
            cols_order = [c for c in cols_order if c in out_df.columns]
            out_df = out_df[cols_order]

            st.subheader("Results")
            st.dataframe(out_df, use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results as CSV",
                data=csv_bytes,
                file_name="daily_APR_results.csv",
                mime="text/csv",
            )
