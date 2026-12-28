from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Crude Oil & India Impact Dashboard", layout="wide")

BASE_DIR = Path(__file__).parent
LITRES_PER_BARREL = 158.987


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(BASE_DIR / filename)


# --- Load project files ---
for required in ("forecast.csv", "news_scored.csv"):
    if not (BASE_DIR / required).exists():
        st.error(f"Missing `{required}` in `{BASE_DIR}`. Please check the file name and location.")
        st.stop()

fc = load_csv("forecast.csv").copy()
news = load_csv("news_scored.csv").copy()
news["date"] = pd.to_datetime(news["date"])
news = news.sort_values("date", ascending=False).reset_index(drop=True)

# --- Sidebar Controls ---
st.sidebar.header("Scenario Controls")

scenarios = {
    "Base Case (Model Forecast)": 0.0,
    "Strait of Hormuz / War Shock (+$15)": 15.0,
    "OPEC+ Supply Cut (+$8)": 8.0,
    "US–Iran Talks / Supply Rebuild (-$10)": -10.0,
    "Custom Shock": None,
}
choice = st.sidebar.selectbox("Geopolitical Scenario", list(scenarios.keys()))
if scenarios[choice] is None:
    shock = float(st.sidebar.slider("Custom Brent Shock ($/bbl)", -25.0, 35.0, 0.0, 0.5))
else:
    shock = float(scenarios[choice])

usdinr = st.sidebar.number_input("USD/INR Rate", min_value=70.0, max_value=120.0, value=93.41, step=0.10)
basket_discount = st.sidebar.slider(
    "Indian Basket Discount vs Brent ($/bbl)", 0.0, 6.0, 1.0, 0.25,
    help="Reflects the Sweet (Brent Dated) + Sour (Oman/Dubai) blend discount."
)

st.sidebar.divider()
selected_tones = st.sidebar.multiselect(
    "Filter News Tone",
    options=["Bullish", "Bearish", "Neutral"],
    default=["Bullish", "Bearish", "Neutral"],
)

# --- Scenario-adjusted forecast ---
fc_adj = fc.copy()
fc_adj["scenario_forecast"] = (fc_adj["forecast"] + shock).clip(lower=0.0)
fc_adj["scenario_low"] = (fc_adj["low"] + shock).clip(lower=0.0)
fc_adj["scenario_high"] = (fc_adj["high"] + shock).clip(lower=0.0)

wk1 = fc_adj.iloc[0]
wk4 = fc_adj.iloc[-1]
avg_score = news["score"].mean()
indian_basket_usd = max(0.0, wk4["scenario_forecast"] - basket_discount)
indian_basket_inr = indian_basket_usd * usdinr
indian_basket_inr_l = indian_basket_inr / LITRES_PER_BARREL

# --- Header & KPIs ---
st.title("Crude Oil Forecast & Geopolitical Sentiment Dashboard")
st.caption("Brent Ridge forecast with 80% historical range • Geopolitical news sentiment • India macro & NSE sensitivity")

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "1-Week Brent Forecast",
    f"${wk1['scenario_forecast']:.2f}/bbl",
    delta=f"{shock:+.2f} shock" if shock != 0 else None,
)
c2.metric(
    "4-Week Brent Forecast",
    f"${wk4['scenario_forecast']:.2f}/bbl",
    delta=f"80% range: ${wk4['scenario_low']:.2f}–${wk4['scenario_high']:.2f}",
    delta_color="off",
)
tone_label = "Bullish" if avg_score > 0.1 else ("Bearish" if avg_score < -0.1 else "Neutral")
c3.metric("Avg News Sentiment", f"{avg_score:+.2f}", delta=tone_label, delta_color="off")
c4.metric(
    "Est. Indian Basket (4-Wk)",
    f"₹{indian_basket_inr:,.0f}/bbl",
    delta=f"~₹{indian_basket_inr_l:.2f}/litre raw crude",
    delta_color="off",
)

# --- Tabs ---
tab1, tab2, tab3 = st.tabs([
    "Forecast & Scenarios",
    "Geopolitical News Sentiment",
    "India Economy & NSE Impact",
])

with tab1:
    st.subheader(f"1–4 Week Brent Forecast ({choice})")

    x_vals = fc_adj["weeks_ahead"].tolist()
    fig = go.Figure()

    # 80% range band (scenario-adjusted)
    fig.add_trace(go.Scatter(
        x=x_vals + x_vals[::-1],
        y=fc_adj["scenario_high"].tolist() + fc_adj["scenario_low"].tolist()[::-1],
        fill="toself",
        fillcolor="rgba(31, 119, 180, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="80% Historical Range",
    ))

    if shock != 0:
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=fc_adj["forecast"],
            mode="lines+markers",
            line=dict(color="gray", dash="dash", width=2),
            name="Base Model Forecast",
        ))

    fig.add_trace(go.Scatter(
        x=x_vals,
        y=fc_adj["scenario_forecast"],
        mode="lines+markers",
        line=dict(color="#1f77b4", width=3),
        marker=dict(size=8),
        name="Scenario Forecast" if shock != 0 else "Model Forecast",
    ))

    fig.update_layout(
        xaxis=dict(title="Weeks Ahead", tickmode="array", tickvals=x_vals),
        yaxis=dict(title="Brent Crude ($/bbl)"),
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, width="stretch")

    st.info(
        "Model validation note: Across walk-forward splits, Ridge regression with lags, volatility, "
        "and USD/INR matched the naive random-walk baseline (`model_error` vs `naive_error`: "
        f"{fc['model_error'].iloc[0]:.2f} vs {fc['naive_error'].iloc[0]:.2f} at 1 wk; "
        f"{fc['model_error'].iloc[-1]:.2f} vs {fc['naive_error'].iloc[-1]:.2f} at 4 wk). "
        "The 80% price band is therefore the key risk-planning takeaway."
    )

    display_fc = fc_adj[[
        "weeks_ahead", "forecast", "scenario_forecast",
        "scenario_low", "scenario_high", "model_error", "naive_error",
    ]].rename(columns={
        "weeks_ahead": "Weeks Ahead",
        "forecast": "Base ($)",
        "scenario_forecast": "Scenario ($)",
        "scenario_low": "80% Low ($)",
        "scenario_high": "80% High ($)",
        "model_error": "Model MAE ($)",
        "naive_error": "Naive MAE ($)",
    })
    st.dataframe(display_fc, width="stretch", hide_index=True)

    hist_path = BASE_DIR / "brent_clean.csv"
    if hist_path.exists():
        try:
            hist = pd.read_csv(hist_path, parse_dates=["Date"]).sort_values("Date")
            if {"Date", "Price"}.issubset(hist.columns):
                with st.expander("View Historical Brent Spot Trend (from brent_clean.csv)"):
                    recent = hist.tail(520)  # ~2 years of trading days
                    fig_h = go.Figure(go.Scatter(
                        x=recent["Date"], y=recent["Price"],
                        mode="lines", line=dict(color="#2ca02c", width=2), name="Brent"
                    ))
                    fig_h.update_layout(
                        yaxis_title="Price ($/bbl)", height=300,
                        margin=dict(l=20, r=20, t=20, b=20),
                    )
                    st.plotly_chart(fig_h, width="stretch")
        except Exception as exc:
            st.caption(f"Could not render historical chart: {exc}")

with tab2:
    st.subheader("Geopolitical Headline Impact (-1 Bearish to +1 Bullish)")
    filtered = news[news["tone"].isin(selected_tones)].copy()

    if filtered.empty:
        st.warning("No headlines match the selected tone filter. Choose at least one tone in the sidebar.")
    else:
        colors = filtered["tone"].map({
            "Bullish": "#d62728",
            "Bearish": "#2ca02c",
            "Neutral": "#7f7f7f",
        }).fillna("#7f7f7f")

        short_labels = filtered["date"].dt.strftime("%d %b") + " — " + filtered["headline"].str.slice(0, 42) + "..."
        fig_s = go.Figure(go.Bar(
            x=filtered["score"],
            y=short_labels,
            orientation="h",
            marker_color=colors,
            hovertext=filtered["headline"] + "<br>" + filtered["reason"],
            hoverinfo="text+x",
        ))
        fig_s.update_layout(
            xaxis=dict(title="Impact Score (-1 = Bearish / Down, +1 = Bullish / Up)", range=[-1.05, 1.05]),
            yaxis=dict(autorange="reversed"),
            height=max(320, len(filtered) * 34),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_s, width="stretch")

        st.dataframe(
            filtered.assign(date=filtered["date"].dt.strftime("%Y-%m-%d"))[
                ["date", "tone", "score", "headline", "reason", "source"]
            ],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Note: Current 12 rows are curated baseline scores. Red bars = bullish for crude price (higher import cost risk); "
            "Green bars = bearish for crude price (relief for India)."
        )

with tab3:
    st.subheader("India Crude Basket Conversion & Macro Sensitivity")

    st.markdown(
        f"At **${wk4['scenario_forecast']:.2f}/bbl** Brent (4-week scenario) with a "
        f"**${basket_discount:.2f}/bbl** blend discount and **USD/INR = ₹{usdinr:.2f}**, "
        f"the estimated Indian Crude Basket costs **${indian_basket_usd:.2f}/bbl** (**₹{indian_basket_inr:,.0f}/bbl** "
        f"or **~₹{indian_basket_inr_l:.2f}/litre** before refining, freight, and taxes)."
    )

    m1, m2, m3 = st.columns(3)
    cad_bn = (shock / 10.0) * 12.5
    cad_gdp = (shock / 10.0) * 0.43
    infl_ref = (shock / 10.0) * 0.49
    fiscal_gdp = (shock / 10.0) * 0.43

    m1.metric("Est. CAD Impact (Annualised)", f"{cad_bn:+.1f} $ bn", delta=f"{cad_gdp:+.2f}% of GDP", delta_color="inverse")
    m2.metric("Headline Inflation (Ref. Scale)", f"{infl_ref:+.2f} pp", delta="Smaller effect above $65 base", delta_color="off")
    m3.metric("Fiscal Risk (If Unpassed)", f"{fiscal_gdp:+.2f}% GDP", delta="Excise cut / OMC burden", delta_color="inverse")

    st.caption(
        "Macro sensitivity rules of thumb based on RBI Mint Street Memo benchmarks per $10/bbl crude move "
        "(~$12.5 bn / 0.43% of GDP on CAD; ~0.49 pp headline inflation at a $65 base, tapering at higher prices; "
        "~0.43% of GDP fiscal deficit if not passed on). Reference Delhi retail prices (Dec 2026): "
        "Petrol ₹102.12/L, Diesel ₹95.20/L."
    )

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("**FY 2026–27 Indian Crude Basket Monthly Avg (PPAC, $/bbl)**")
        ppac_df = pd.DataFrame({
            "Month": ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec*"],
            "Price ($/bbl)": [114.48, 106.23, 83.22, 82.04, 90.19, 116.09, 119.91, 93.28, 91.73],
        })
        fig_p = go.Figure(go.Bar(
            x=ppac_df["Month"], y=ppac_df["Price ($/bbl)"],
            marker_color="#ff7f0e", text=ppac_df["Price ($/bbl)"].round(1), textposition="outside"
        ))
        fig_p.update_layout(
            yaxis=dict(title="$/bbl", range=[0, 140]),
            height=330,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_p, width="stretch")
        st.caption("*Dec 2026 average till 23/24 Dec (spot on 23 Dec 2026: $90.00/bbl). Source: PPAC.")

    with right:
        st.markdown(f"**NSE Sector Sensitivity (Current Shock: {shock:+.1f} $/bbl)**")
        if shock > 0:
            user_effect, prod_effect = "Pressure (higher input cost)", "Tailwind (higher realisation)"
        elif shock < 0:
            user_effect, prod_effect = "Tailwind (lower input cost)", "Pressure (lower realisation)"
        else:
            user_effect, prod_effect = "Neutral (watch 80% band)", "Neutral (watch 80% band)"

        sectors = pd.DataFrame([
            {"Sector": "Aviation", "Key Stocks": "IndiGo", "Sensitivity to Rising Crude": "Negative (ATF fuel cost)", "Scenario Effect": user_effect},
            {"Sector": "Paints & Coatings", "Key Stocks": "Asian Paints, Berger, Kansai Nerolac", "Sensitivity to Rising Crude": "Negative (solvents/resins)", "Scenario Effect": user_effect},
            {"Sector": "OMCs (Fuel Marketing)", "Key Stocks": "HPCL, BPCL, IOC", "Sensitivity to Rising Crude": "Negative (marketing margin)", "Scenario Effect": user_effect},
            {"Sector": "Tyres", "Key Stocks": "Crude-linked rubber/inputs", "Sensitivity to Rising Crude": "Negative (raw material cost)", "Scenario Effect": user_effect},
            {"Sector": "Upstream Oil & Gas", "Key Stocks": "ONGC, Oil India", "Sensitivity to Rising Crude": "Positive (per-barrel revenue)", "Scenario Effect": prod_effect},
        ])
        st.dataframe(sectors, width="stretch", hide_index=True)