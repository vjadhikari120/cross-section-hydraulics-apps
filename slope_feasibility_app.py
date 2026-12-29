"""Streamlit app: which Manning n and water-surface slope pairs can reproduce the gauge discharge on each date.

Uses master_profile.csv (next to this file) for the cross-section. Run: streamlit run slope_feasibility_app.py
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Daily n–slope feasibility (Manning)", layout="wide")

BLUE, ORANGE, AQUA, VIOLET, MAGENTA, YELLOW, GREY = (
    "#2A78D6",
    "#EB6834",
    "#1BAF7A",
    "#6250D6",
    "#E87BA4",
    "#EDA100",
    "#8A8F98",
)
LINE_COLORS = [BLUE, AQUA, YELLOW, ORANGE, VIOLET, MAGENTA]

PROFILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "master_profile.csv")


@st.cache_data
def load_profile(path):
    return pd.read_csv(path).sort_values("chainage").reset_index(drop=True)


if not os.path.exists(PROFILE_PATH):
    st.error(f"master_profile.csv not found at: {PROFILE_PATH}")
    st.stop()
profile = load_profile(PROFILE_PATH)


# HELPERS
def safe_parse_dates(series):
    s = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    m8 = s.str.fullmatch(r"\d{8}")
    if m8.any():
        out.loc[m8] = pd.to_datetime(s[m8], format="%Y%m%d", errors="coerce")
    rest = out.isna()
    if rest.any():
        out.loc[rest] = pd.to_datetime(s[rest], format="%m/%d/%Y", errors="coerce")
    rest = out.isna()
    if rest.any():
        out.loc[rest] = pd.to_datetime(s[rest], errors="coerce", format="mixed")
    return out.dt.normalize()


def compute_APR(profile_df, wse):
    x, z = profile_df["chainage"].values, profile_df["elevation"].values
    area = perimeter = top = 0.0
    for i in range(len(x) - 1):
        x1, z1, x2, z2 = x[i], z[i], x[i + 1], z[i + 1]
        d1, d2 = wse - z1, wse - z2
        if d1 <= 0 and d2 <= 0:
            continue
        if d1 > 0 and d2 > 0:
            dx = x2 - x1
            area += (d1 + d2) / 2 * dx
            perimeter += np.hypot(dx, z2 - z1)
            top += dx
        else:
            t = d1 / (d1 - d2)
            xc = x1 + t * (x2 - x1)
            if d1 > 0:
                dx = xc - x1
                area += d1 / 2 * dx
                perimeter += np.hypot(dx, wse - z1)
            else:
                dx = x2 - xc
                area += d2 / 2 * dx
                perimeter += np.hypot(dx, z2 - wse)
            top += dx
    R = area / perimeter if perimeter > 0 else np.nan
    return area, perimeter, R, top


def gof(y_obs, y_sim):
    y_obs, y_sim = np.asarray(y_obs, float), np.asarray(y_sim, float)
    ok = ~np.isnan(y_obs) & ~np.isnan(y_sim)
    o, s = y_obs[ok], y_sim[ok]
    if len(o) < 3:
        return {
            "RMSE": np.nan,
            "MAE": np.nan,
            "NSE": np.nan,
            "PBIAS": np.nan,
            "R2": np.nan,
            "N": int(ok.sum()),
        }
    den = np.sum((o - o.mean()) ** 2)
    return {
        "RMSE": round(float(np.sqrt(np.mean((o - s) ** 2))), 2),
        "MAE": round(float(np.mean(np.abs(o - s))), 2),
        "NSE": round(float(1 - np.sum((o - s) ** 2) / den), 4) if den > 0 else np.nan,
        "PBIAS": round(float(100 * np.sum(o - s) / np.sum(o)), 2),
        "R2": round(float(np.corrcoef(o, s)[0, 1] ** 2), 4) if np.std(s) > 0 else np.nan,
        "N": int(ok.sum()),
    }


def season_of(dates):
    m = dates.dt.month
    return np.where((m >= 6) & (m <= 9), "Monsoon (Jun–Sep)", "Non-monsoon")


def build_daily_table(merged, n_lo, n_hi, s_lo, s_hi, s_ref_fallback, per_date_only):
    """
    One row per date. u = A * R^(2/3).  Manning: Q = u * sqrt(S) / n.
      - required slope for a given n:   S = (Q * n / u)^2
      - feasible n band for slope bounds [s_lo, s_hi]:  n = u * sqrt(S) / Q
      - implied n for a reference slope (SWOT per-date slope, else fallback)
    """
    d = merged.dropna(subset=["Q_gauge", "area_m2", "hydraulic_radius_m"]).copy()
    d = d[(d["area_m2"] > 0) & (d["hydraulic_radius_m"] > 0) & (d["Q_gauge"] > 0)].copy()
    d["u"] = d["area_m2"] * d["hydraulic_radius_m"] ** (2 / 3)
    d["n_feasible_min"] = d["u"] * np.sqrt(s_lo) / d["Q_gauge"]
    d["n_feasible_max"] = d["u"] * np.sqrt(s_hi) / d["Q_gauge"]
    d["band_overlaps_n_range"] = (d["n_feasible_max"] >= n_lo) & (d["n_feasible_min"] <= n_hi)
    d["slope_ref"] = d["slope"].where(d["slope"] > 0)
    d["ref_source"] = np.where(d["slope_ref"].notna(), "per-date", "fallback")
    if per_date_only:
        d["slope_ref"] = d["slope_ref"]
    else:
        d["slope_ref"] = d["slope_ref"].fillna(s_ref_fallback)
    d["n_implied"] = d["u"] * np.sqrt(d["slope_ref"]) / d["Q_gauge"]
    d["season"] = season_of(d["date"])
    return d.sort_values("date").reset_index(drop=True)


def required_slope_matrix(d, n_grid):
    Q = d["Q_gauge"].values[None, :]
    u = d["u"].values[None, :]
    n = np.asarray(n_grid)[:, None]
    return (Q * n / u) ** 2


def fit_n_vs_R(d):
    v = d.dropna(subset=["n_implied", "hydraulic_radius_m"])
    v = v[(v["n_implied"] > 0) & (v["n_implied"] < 0.3)]
    if len(v) < 5:
        return None
    x, y = np.log(v["hydraulic_radius_m"].values), np.log(v["n_implied"].values)
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rho = v["n_implied"].corr(v["hydraulic_radius_m"], method="spearman")
    return {"a": a, "b": b, "r2_log": float(r2), "spearman": float(rho), "N": len(v)}


# FIGURES
def fig_slope_heatmap(d, n_grid, s_lo, s_hi):
    S = required_slope_matrix(d, n_grid)
    z = np.log10(np.clip(S, 1e-5, 1e-1))
    dates = d["date"].dt.strftime("%Y-%m-%d")
    ticks = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=dates,
            y=[f"{n:.4f}" for n in n_grid],
            colorscale="Blues",
            reversescale=False,
            zmin=-4,
            zmax=-1.5,
            colorbar=dict(
                title="Required<br>slope",
                tickvals=[np.log10(t) for t in ticks],
                ticktext=[f"{t:g}" for t in ticks],
            ),
            customdata=S,
            hovertemplate="%{x}<br>n = %{y}<br>required slope = %{customdata:.5f}<extra></extra>",
        )
    )
    feas = np.where((S >= s_lo) & (S <= s_hi), 1.0, np.nan)
    fig.add_trace(
        go.Heatmap(
            z=feas,
            x=dates,
            y=[f"{n:.4f}" for n in n_grid],
            showscale=False,
            hoverinfo="skip",
            colorscale=[[0, "rgba(235,104,52,0.75)"], [1, "rgba(235,104,52,0.75)"]],
        )
    )
    fig.update_yaxes(type="category")
    fig.update_layout(
        title=f"Slope required to match the gauge for each n (orange = within {s_lo:g}–{s_hi:g} m/m)",
        xaxis_title="Date",
        yaxis_title="Manning's n",
        height=560,
    )
    return fig


def fig_band(d, n_lo, n_hi):
    fig = go.Figure()
    fig.add_hrect(
        y0=0.040,
        y1=0.070,
        fillcolor="rgba(237,161,0,0.14)",
        line_width=0,
        annotation_text="Chow (1959): cobbles with large boulders, 0.040–0.070",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=d["date"],
            y=d["n_feasible_min"],
            mode="lines",
            line=dict(color=AQUA, width=1.5),
            name="n at lower slope bound",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["date"],
            y=d["n_feasible_max"],
            mode="lines",
            line=dict(color=AQUA, width=1.5),
            fill="tonexty",
            fillcolor="rgba(27,175,122,0.25)",
            name="Feasible n band",
        )
    )
    v = d.dropna(subset=["n_implied"])
    fig.add_trace(
        go.Scatter(
            x=v["date"],
            y=v["n_implied"],
            mode="markers",
            name="n implied by reference slope",
            marker=dict(size=10, color=ORANGE, symbol="diamond", line=dict(color="white", width=1)),
        )
    )
    fig.add_hline(y=n_lo, line_dash="dot", line_color=GREY)
    fig.add_hline(y=n_hi, line_dash="dot", line_color=GREY)
    fig.update_layout(
        title="Daily feasible n band (from the slope bounds) and implied n (from the reference slope)",
        xaxis_title="Date",
        yaxis_title="Manning's n",
        height=500,
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_n_vs_R(d, fit):
    v = d.dropna(subset=["n_implied"])
    v = v[(v["n_implied"] > 0) & (v["n_implied"] < 0.3)]
    fig = go.Figure()
    styles = {"Monsoon (Jun–Sep)": (ORANGE, "diamond"), "Non-monsoon": (BLUE, "circle")}
    for name, (col, sym) in styles.items():
        s = v[v["season"] == name]
        fig.add_trace(
            go.Scatter(
                x=s["hydraulic_radius_m"],
                y=s["n_implied"],
                mode="markers",
                name=name,
                marker=dict(size=11, color=col, symbol=sym, line=dict(color="white", width=1)),
                customdata=s["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="%{customdata}<br>R = %{x:.2f} m<br>n = %{y:.4f}<extra></extra>",
            )
        )
    if fit is not None:
        xs = np.linspace(v["hydraulic_radius_m"].min(), v["hydraulic_radius_m"].max(), 60)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=np.exp(fit["a"]) * xs ** fit["b"],
                mode="lines",
                name=f"n = {np.exp(fit['a']):.4f}·R^{fit['b']:.2f}  (R²log = {fit['r2_log']:.2f})",
                line=dict(color=VIOLET, width=3),
            )
        )
    fig.update_layout(
        title="Implied n against hydraulic radius",
        xaxis_title="Hydraulic radius R (m)",
        yaxis_title="Implied n",
        height=500,
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_required_slope(d, n_list, s_lo, s_hi):
    fig = go.Figure()
    fig.add_hrect(
        y0=s_lo,
        y1=s_hi,
        fillcolor="rgba(27,175,122,0.15)",
        line_width=0,
        annotation_text="Physical slope bounds",
        annotation_position="top left",
    )
    for k, n in enumerate(n_list):
        S = (d["Q_gauge"] * n / d["u"]) ** 2
        fig.add_trace(
            go.Scatter(
                x=d["date"],
                y=S,
                mode="lines+markers",
                name=f"n = {n:.3f}",
                line=dict(color=LINE_COLORS[k % len(LINE_COLORS)], width=2.5),
                marker=dict(size=6),
            )
        )
    v = d.dropna(subset=["slope_ref"])
    v = v[v["ref_source"] == "per-date"]
    if len(v):
        fig.add_trace(
            go.Scatter(
                x=v["date"],
                y=v["slope_ref"],
                mode="markers",
                name="SWOT reach slope",
                marker=dict(
                    size=10, color=MAGENTA, symbol="diamond", line=dict(color="white", width=1)
                ),
            )
        )
    fig.update_yaxes(type="log")
    fig.update_layout(
        title="Slope required for each n, compared with the SWOT reach slope",
        xaxis_title="Date",
        yaxis_title="Slope (m/m, log scale)",
        height=520,
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def fig_scatter(obs, sim, wse, dates, label, stats):
    obs, sim, wse = np.asarray(obs), np.asarray(sim), np.asarray(wse)
    lim = float(max(obs.max(), sim.max()) * 1.05)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=obs,
            y=sim,
            mode="markers",
            name="Dates",
            customdata=np.column_stack([dates, wse]),
            marker=dict(
                size=11,
                color=wse,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="WSE (m)"),
                line=dict(color="white", width=1.2),
            ),
            hovertemplate="%{customdata[0]}<br>Gauge %{x:.0f}<br>Predicted %{y:.0f}<br>WSE %{customdata[1]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, lim],
            y=[0, lim],
            mode="lines",
            name="1:1 line",
            line=dict(color=GREY, dash="dash", width=2),
        )
    )
    txt = (
        f"<b>R² = {stats['R2']}</b><br>NSE = {stats['NSE']}<br>RMSE = {stats['RMSE']} m³/s<br>"
        f"PBIAS = {stats['PBIAS']} %<br>N = {stats['N']}"
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        text=txt,
        showarrow=False,
        align="left",
        xanchor="left",
        yanchor="top",
        bordercolor=BLUE,
        borderwidth=2,
        borderpad=8,
        bgcolor="rgba(255,255,255,0.85)",
        font=dict(color="#16222E", size=15),
    )
    fig.update_layout(
        title=f"Hold-out validation: {label}",
        xaxis_title="Gauge discharge (m³/s)",
        yaxis_title="Predicted discharge (m³/s)",
        height=560,
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(range=[0, lim])
    fig.update_yaxes(range=[0, lim], scaleanchor="x", scaleratio=1)
    return fig


# UI
st.title("Daily n–slope feasibility for the Gandaki virtual station")

with st.expander("What this app can and cannot show", expanded=True):
    st.markdown(
        "Manning gives **Q = A · R^(2/3) · √S / n**. On any one day the gauge discharge, A and R are known, so "
        "n and S are linked by **S = (Q·n / (A·R^(2/3)))²**. Every n has a matching slope, which means n and S "
        "cannot be separated from one day's discharge.\n\n"
        "- If the slope is fitted to the gauge on each day, the discharge matches **by construction**, so closeness to the "
        "gauge is not a test.\n"
        "- This app therefore shows (1) the slope each n would need, (2) the **feasible n band** for slope bounds you "
        "set, (3) the n implied by the SWOT slope, and (4) a **hold-out test**: calibrate n on part of the record and "
        "predict discharge on the rest.\n"
        "- After November 2024 the gauge discharge is rating-curve based. Calibrate on measured dates only if you can."
    )

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 1. Stage CSV")
    st.caption("Columns: `date`, `wse`, and optionally `slope` (m/m, SWOT reach slope).")
    stage_file = st.file_uploader("Upload stage CSV", type=["csv"], key="stage")
with c2:
    st.markdown("#### 2. Gauge discharge CSV")
    st.caption("A date column and a discharge column (`q_dis` or similar).")
    gauge_file = st.file_uploader("Upload gauge CSV", type=["csv"], key="gauge")

p1, p2, p3, p4 = st.columns(4)
with p1:
    n_lo = st.number_input("n range: minimum", value=0.030, step=0.005, format="%.3f")
with p2:
    n_hi = st.number_input("n range: maximum", value=0.075, step=0.005, format="%.3f")
with p3:
    n_step = st.number_input("n step", value=0.0025, min_value=0.0005, step=0.0005, format="%.4f")
with p4:
    tol_days = st.number_input("Max date offset to gauge (days)", min_value=0, max_value=5, value=0)

q1, q2, q3 = st.columns(3)
with q1:
    s_lo = st.number_input(
        "Physical slope lower bound (m/m)", value=0.0006, format="%.5f", step=0.0001
    )
with q2:
    s_hi = st.number_input(
        "Physical slope upper bound (m/m)", value=0.0012, format="%.5f", step=0.0001
    )
with q3:
    s_fallback = st.number_input(
        "Reference slope where SWOT slope is blank", value=0.00079, format="%.5f", step=0.0001
    )
per_date_only = st.checkbox(
    "Use only dates with a per-date SWOT slope for implied n and the hold-out test", value=True
)

if stage_file is None or gauge_file is None:
    st.info("Upload both files to begin.")
    st.stop()

df_stage = pd.read_csv(stage_file)
df_stage.columns = [str(c).strip() for c in df_stage.columns]
lc = {c.lower(): c for c in df_stage.columns}
date_c = next((lc[k] for k in lc if "date" in k or "day" in k), df_stage.columns[0])
wse_c = next((lc[k] for k in lc if "wse" in k or "stage" in k), df_stage.columns[1])
date_col = st.selectbox(
    "Date column (stage file)", df_stage.columns, index=list(df_stage.columns).index(date_c)
)
wse_col = st.selectbox("WSE column", df_stage.columns, index=list(df_stage.columns).index(wse_c))
slope_col = lc.get("slope")

rows = []
for _, r in df_stage.iterrows():
    w = pd.to_numeric(r[wse_col], errors="coerce")
    if pd.isna(w):
        continue
    A, P, R, T = compute_APR(profile, float(w))
    s = pd.to_numeric(r[slope_col], errors="coerce") if slope_col else np.nan
    rows.append(
        {
            "date_raw": r[date_col],
            "wse_m": float(w),
            "slope": s,
            "area_m2": A,
            "wetted_perimeter_m": P,
            "hydraulic_radius_m": R,
            "top_width_m": T,
        }
    )
stage = pd.DataFrame(rows)
stage["date"] = safe_parse_dates(stage["date_raw"])
stage = stage.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

df_gauge = pd.read_csv(gauge_file)
df_gauge.columns = [str(c).strip() for c in df_gauge.columns]
glc = {c.lower(): c for c in df_gauge.columns}
g_date_c = next((glc[k] for k in glc if "date" in k or "day" in k), df_gauge.columns[0])
g_q_c = next(
    (glc[k] for k in glc if "q_dis" in k or "q_obs" in k or "discharge" in k or k == "q"),
    df_gauge.columns[1],
)
g_date_col = st.selectbox(
    "Gauge date column", df_gauge.columns, index=list(df_gauge.columns).index(g_date_c)
)
g_q_col = st.selectbox(
    "Gauge discharge column", df_gauge.columns, index=list(df_gauge.columns).index(g_q_c)
)
df_gauge["date"] = safe_parse_dates(df_gauge[g_date_col])
df_gauge["Q_gauge"] = pd.to_numeric(df_gauge[g_q_col], errors="coerce")
df_gauge = df_gauge.dropna(subset=["date", "Q_gauge"]).drop_duplicates("date").sort_values("date")

merged = pd.merge_asof(
    stage,
    df_gauge[["date", "Q_gauge"]],
    on="date",
    direction="nearest",
    tolerance=pd.Timedelta(days=int(tol_days)),
)
daily = build_daily_table(merged, n_lo, n_hi, s_lo, s_hi, s_fallback, per_date_only)
if len(daily) < 5:
    st.error(
        f"Only {len(daily)} usable dates after matching to the gauge. Check the date columns or raise the offset."
    )
    st.stop()

n_grid = np.round(np.arange(n_lo, n_hi + 1e-9, n_step), 5)
v_n = daily["n_implied"].dropna()
v_n = v_n[(v_n > 0) & (v_n < 0.3)]
n_overlap = int(daily["band_overlaps_n_range"].sum())

st.markdown("---")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Usable dates", len(daily))
k2.metric("Median implied n", f"{v_n.median():.4f}" if len(v_n) else "n/a")
k3.metric(
    "Implied n IQR", f"{v_n.quantile(0.25):.4f}–{v_n.quantile(0.75):.4f}" if len(v_n) else "n/a"
)
k4.metric("Dates whose feasible band meets the n range", f"{n_overlap} / {len(daily)}")
k5.metric("Dates with per-date slope", int((daily["ref_source"] == "per-date").sum()))
st.caption(
    f"Feasible band = n values that keep the required slope within {s_lo:g}–{s_hi:g} m/m on that date."
)

fit = fit_n_vs_R(daily)

tabs = st.tabs(
    [
        "Required slope heatmap",
        "Feasible n band",
        "Required slope by n",
        "n vs stage",
        "Hold-out validation",
        "Daily table",
    ]
)

with tabs[0]:
    st.plotly_chart(fig_slope_heatmap(daily, n_grid, s_lo, s_hi), width="stretch")
    st.caption(
        "Each cell is the slope that would make Manning match the gauge for that date and n. "
        "Orange cells are physically plausible; where a date has no orange cell in the n range, the combination "
        "of gauge discharge, geometry and slope bounds is inconsistent."
    )

with tabs[1]:
    st.plotly_chart(fig_band(daily, n_lo, n_hi), width="stretch")

with tabs[2]:
    n_pick = st.multiselect(
        "n values to compare",
        [float(n) for n in n_grid],
        default=[float(x) for x in n_grid if round(x, 4) in (0.035, 0.04, 0.05, 0.06)][:4],
        format_func=lambda x: f"{x:.4f}",
    )
    if n_pick:
        st.plotly_chart(fig_required_slope(daily, n_pick, s_lo, s_hi), width="stretch")
    else:
        st.info("Select at least one n.")

with tabs[3]:
    st.plotly_chart(fig_n_vs_R(daily, fit), width="stretch")
    if fit is None:
        st.info("Not enough dates with a slope for a fit.")
    else:
        st.caption(
            f"Spearman correlation between n and R = {fit['spearman']:.2f} (N = {fit['N']}). "
            "A strong negative value means n falls as the flow deepens, so a stage-dependent n is justified."
        )

with tabs[4]:
    cal_frac = st.slider(
        "Fraction of dates used to calibrate n (earliest dates first)", 0.3, 0.9, 0.7, 0.05
    )
    val_pool = daily.dropna(subset=["n_implied", "slope_ref"]).reset_index(drop=True)
    val_pool = val_pool[(val_pool["n_implied"] > 0) & (val_pool["n_implied"] < 0.3)].reset_index(
        drop=True
    )
    if len(val_pool) < 10:
        st.info("Not enough dates with a slope for a hold-out test (need about 10).")
    else:
        k = int(len(val_pool) * cal_frac)
        cal, val = val_pool.iloc[:k], val_pool.iloc[k:]
        st.caption(
            f"Calibration: {len(cal)} dates ({cal['date'].min():%Y-%m-%d} to {cal['date'].max():%Y-%m-%d}). "
            f"Validation: {len(val)} dates ({val['date'].min():%Y-%m-%d} to {val['date'].max():%Y-%m-%d})."
        )
        n_med = float(cal["n_implied"].median())
        sim_const = val["u"] * np.sqrt(val["slope_ref"]) / n_med
        results = {f"Constant median n = {n_med:.4f}": sim_const}
        fit_cal = fit_n_vs_R(cal)
        if fit_cal is not None:
            n_R = np.exp(fit_cal["a"]) * val["hydraulic_radius_m"] ** fit_cal["b"]
            results[f"n = {np.exp(fit_cal['a']):.4f}·R^{fit_cal['b']:.2f}"] = (
                val["u"] * np.sqrt(val["slope_ref"]) / n_R
            )
        table = pd.DataFrame([dict(gof(val["Q_gauge"], s), Method=m) for m, s in results.items()])
        st.dataframe(table[["Method", "RMSE", "MAE", "NSE", "PBIAS", "R2", "N"]], width="stretch")
        pick = st.radio("Show scatter for", list(results.keys()), horizontal=True)
        st.plotly_chart(
            fig_scatter(
                val["Q_gauge"],
                results[pick],
                val["wse_m"],
                val["date"].dt.strftime("%Y-%m-%d"),
                pick,
                gof(val["Q_gauge"], results[pick]),
            ),
            width="stretch",
        )
        ts = go.Figure()
        ts.add_trace(
            go.Scatter(
                x=val["date"], y=val["Q_gauge"], name="Gauge", line=dict(color=BLUE, width=3)
            )
        )
        ts.add_trace(
            go.Scatter(
                x=val["date"],
                y=results[pick],
                name="Predicted",
                line=dict(color=ORANGE, width=2.5, dash="dash"),
                fill="tonexty",
                fillcolor="rgba(235,104,52,0.15)",
            )
        )
        ts.update_layout(
            title="Validation period: gauge vs predicted discharge",
            xaxis_title="Date",
            yaxis_title="Discharge (m³/s)",
            height=440,
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(ts, width="stretch")

with tabs[5]:
    show = daily[
        [
            "date",
            "wse_m",
            "Q_gauge",
            "area_m2",
            "hydraulic_radius_m",
            "slope_ref",
            "ref_source",
            "n_implied",
            "n_feasible_min",
            "n_feasible_max",
            "band_overlaps_n_range",
            "season",
        ]
    ].copy()
    S = required_slope_matrix(daily, n_grid)
    for i, n in enumerate(n_grid):
        show[f"S_req_n_{n:.4f}"] = S[i]
    st.dataframe(show, width="stretch")
    st.download_button(
        "Download daily table (CSV)",
        show.to_csv(index=False).encode("utf-8"),
        file_name="daily_n_slope_feasibility.csv",
        mime="text/csv",
    )
