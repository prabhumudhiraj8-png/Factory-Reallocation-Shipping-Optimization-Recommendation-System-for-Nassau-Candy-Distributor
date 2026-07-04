"""
Nassau Candy Distributor — Factory Reallocation & Shipping Optimization
Streamlit Dashboard

Run with:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

BASE = Path(__file__).parent

st.set_page_config(page_title="Nassau Candy | Factory Optimization", layout="wide", page_icon="🍬")

# ---------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "data" / "nassau_processed.csv")
    factories = pd.read_csv(BASE / "data" / "factories.csv")
    sim = pd.read_csv(BASE / "data" / "simulation_results.csv")
    top_rec = pd.read_csv(BASE / "data" / "top_recommendations.csv")
    routes = pd.read_csv(BASE / "data" / "route_clusters.csv")
    model_comp = pd.read_csv(BASE / "data" / "model_comparison.csv")
    return df, factories, sim, top_rec, routes, model_comp

@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "lead_time_model.joblib")

df, factories, sim, top_rec, routes, model_comp = load_data()
model = load_model()

FACTORY_COLORS = {
    "Lot's O' Nuts": "#8B4513", "Wicked Choccy's": "#D2691E", "Sugar Shack": "#4682B4",
    "Secret Factory": "#6A5ACD", "The Other Factory": "#2E8B57",
}

# ---------------------------------------------------------------
# Sidebar — global controls
# ---------------------------------------------------------------
st.sidebar.title("🍬 Nassau Candy")
st.sidebar.caption("Factory Reallocation & Shipping Optimization")

page = st.sidebar.radio(
    "Dashboard Module",
    ["📊 Overview", "🏭 Factory Optimization Simulator", "🔀 What-If Scenario Analysis",
     "✅ Recommendation Dashboard", "⚠️ Risk & Impact Panel"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Filters")
all_products = sorted(df["Product Name"].unique())
sel_product = st.sidebar.selectbox("Product", all_products)
sel_region = st.sidebar.multiselect("Region", sorted(df["Region"].unique()), default=list(df["Region"].unique()))
sel_shipmode = st.sidebar.multiselect("Ship Mode", sorted(df["Ship Mode"].unique()), default=list(df["Ship Mode"].unique()))
speed_weight = st.sidebar.slider("Optimization priority: Speed \u2194 Profit", 0.0, 1.0, 0.6,
                                  help="0 = optimize purely for profit, 1 = optimize purely for speed")

st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ Data note: raw Order/Ship Date columns in the source file are not usable "
    "for lead time (see report). Lead time shown here is an engineered proxy from "
    "carrier SLA + distance."
)

filtered = df[df["Region"].isin(sel_region) & df["Ship Mode"].isin(sel_shipmode)]

# =================================================================
# PAGE: Overview
# =================================================================
if page == "📊 Overview":
    st.title("📊 Executive Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{len(filtered):,}")
    c2.metric("Avg Estimated Lead Time", f"{filtered['Estimated Lead Time'].mean():.2f} days")
    c3.metric("Avg Profit Margin", f"{filtered['Profit Margin'].mean()*100:.1f}%")
    c4.metric("Best Model", model_comp.sort_values('RMSE').iloc[0]['Model'],
              f"R² {model_comp.sort_values('RMSE').iloc[0]['R2']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        fac_avg = filtered.groupby("Current Factory")["Estimated Lead Time"].mean().reset_index()
        fig = px.bar(fac_avg.sort_values("Estimated Lead Time"), x="Current Factory", y="Estimated Lead Time",
                     title="Avg Lead Time by Factory", color="Current Factory",
                     color_discrete_map=FACTORY_COLORS)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        reg_avg = filtered.groupby("Region")["Estimated Lead Time"].mean().reset_index()
        fig2 = px.bar(reg_avg.sort_values("Estimated Lead Time"), x="Region", y="Estimated Lead Time",
                      title="Avg Lead Time by Region", color="Region")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Factory Locations")
    fig_map = px.scatter_geo(factories, lat="Factory Lat", lon="Factory Lon", text="Factory",
                              scope="usa", title="Nassau Candy Factory Network")
    fig_map.update_traces(marker=dict(size=14, color="firebrick"))
    st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("Model Comparison (Lead Time Prediction)")
    st.dataframe(model_comp.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}"}), use_container_width=True)

# =================================================================
# PAGE: Factory Optimization Simulator
# =================================================================
elif page == "🏭 Factory Optimization Simulator":
    st.title("🏭 Factory Optimization Simulator")
    st.caption(f"Selected product: **{sel_product}**")

    prod_sim = sim[sim["Product Name"] == sel_product].sort_values("Predicted Lead Time")
    current_fac = prod_sim[prod_sim["Is Current Factory"]]["Candidate Factory"].iloc[0]
    st.info(f"Currently assigned factory: **{current_fac}**")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(prod_sim, x="Candidate Factory", y="Predicted Lead Time",
                     color="Is Current Factory", text="Predicted Lead Time",
                     title="Predicted Lead Time by Candidate Factory",
                     color_discrete_map={True: "#D2691E", False: "#4682B4"})
        fig.update_traces(texttemplate="%{text:.2f}d", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.bar(prod_sim, x="Candidate Factory", y="Est Total Profit",
                      color="Is Current Factory", text="Est Total Profit",
                      title="Estimated Total Profit by Candidate Factory",
                      color_discrete_map={True: "#D2691E", False: "#4682B4"})
        fig2.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Full Simulation Table")
    show_cols = ["Candidate Factory", "Is Current Factory", "Avg Distance KM", "Predicted Lead Time",
                 "Lead Time Reduction %", "Profit Impact %", "Scenario Confidence Score"]
    st.dataframe(prod_sim[show_cols].sort_values("Predicted Lead Time"), use_container_width=True)

# =================================================================
# PAGE: What-If Scenario Analysis
# =================================================================
elif page == "🔀 What-If Scenario Analysis":
    st.title("🔀 What-If Scenario Analysis")
    st.caption("Compare the current factory assignment against the recommended alternative.")

    prod_sim = sim[sim["Product Name"] == sel_product]
    current_row = prod_sim[prod_sim["Is Current Factory"]].iloc[0]
    alt_rows = prod_sim[~prod_sim["Is Current Factory"]].copy()
    alt_rows["Composite"] = (
        speed_weight * alt_rows["Lead Time Reduction %"] + (1 - speed_weight) * alt_rows["Profit Impact %"]
    ) * alt_rows["Scenario Confidence Score"]
    best_alt = alt_rows.sort_values("Composite", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Factory", current_row["Candidate Factory"])
    c2.metric("Recommended Factory", best_alt["Candidate Factory"],
              delta=f"{best_alt['Lead Time Reduction %']:.1f}% faster")
    c3.metric("Profit Impact of Switch", f"{best_alt['Profit Impact %']:.1f}%")

    comp_df = pd.DataFrame({
        "Scenario": ["Current", "Recommended"],
        "Lead Time": [current_row["Predicted Lead Time"], best_alt["Predicted Lead Time"]],
        "Est. Profit": [current_row["Est Total Profit"], best_alt["Est Total Profit"]],
    })
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(comp_df, x="Scenario", y="Lead Time", color="Scenario", text="Lead Time",
                     title=f"Lead Time: {current_row['Candidate Factory']} vs {best_alt['Candidate Factory']}")
        fig.update_traces(texttemplate="%{text:.2f}d", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.bar(comp_df, x="Scenario", y="Est. Profit", color="Scenario", text="Est. Profit",
                      title="Estimated Profit Comparison")
        fig2.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Alternative Factories Ranked (by your priority slider)")
    st.dataframe(
        alt_rows[["Candidate Factory", "Predicted Lead Time", "Lead Time Reduction %",
                  "Profit Impact %", "Scenario Confidence Score", "Composite"]]
        .sort_values("Composite", ascending=False),
        use_container_width=True,
    )

# =================================================================
# PAGE: Recommendation Dashboard
# =================================================================
elif page == "✅ Recommendation Dashboard":
    st.title("✅ Recommendation Dashboard")
    st.caption("Top reassignment recommendation per product, ranked by composite score.")

    rec = top_rec.copy()
    rec["Composite Score (custom)"] = (
        speed_weight * rec["Lead Time Reduction %"] + (1 - speed_weight) * rec["Profit Impact %"]
    ) * rec["Scenario Confidence Score"]
    rec = rec.sort_values("Composite Score (custom)", ascending=False)

    n_improve = (rec["Composite Score (custom)"] > 0).sum()
    st.success(f"{n_improve} of {len(rec)} products have a better-scoring alternative factory "
               f"under the current speed/profit weighting.")

    fig = px.bar(rec, x="Product Name", y="Composite Score (custom)", color="Division",
                 title="Reassignment Opportunity Score by Product (higher = stronger case to move)")
    fig.update_layout(xaxis_tickangle=-40)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        rec[["Product Name", "Division", "Current Factory", "Candidate Factory",
             "Baseline Lead Time", "Predicted Lead Time", "Lead Time Reduction %",
             "Profit Impact %", "Composite Score (custom)"]],
        use_container_width=True,
    )
    st.download_button("⬇️ Download recommendations as CSV", rec.to_csv(index=False),
                        file_name="factory_reassignment_recommendations.csv")

# =================================================================
# PAGE: Risk & Impact Panel
# =================================================================
elif page == "⚠️ Risk & Impact Panel":
    st.title("⚠️ Risk & Impact Panel")

    st.subheader("Low-Confidence Scenarios (extrapolation risk)")
    low_conf = sim[(~sim["Is Current Factory"]) & (sim["Scenario Confidence Score"] < 0.5)]
    st.warning(f"{low_conf['Product Name'].nunique()} products have at least one candidate-factory "
               "scenario with low confidence (limited historical volume and/or unfamiliar distance range). "
               "Treat these recommendations as directional, not final.")
    st.dataframe(
        low_conf[["Product Name", "Candidate Factory", "Avg Distance KM",
                  "Scenario Confidence Score", "Total Historical Orders"]].sort_values("Scenario Confidence Score"),
        use_container_width=True,
    )

    st.subheader("Profit-Negative Recommendations")
    profit_risk = sim[(~sim["Is Current Factory"]) & (sim["Profit Impact %"] < 0)]
    st.dataframe(
        profit_risk[["Product Name", "Candidate Factory", "Lead Time Reduction %",
                     "Profit Impact %"]].sort_values("Profit Impact %"),
        use_container_width=True,
    )

    st.subheader("Consistently Slow Routes (Region × Factory × Product)")
    slow = routes[routes["Route Health"] == "Slow"].sort_values("avg_lead_time", ascending=False)
    st.dataframe(
        slow[["Region", "Current Factory", "Product Name", "avg_lead_time", "avg_distance", "orders"]].head(20),
        use_container_width=True,
    )

st.markdown("---")
st.caption("Nassau Candy Distributor · Factory Reallocation & Shipping Optimization Recommendation System")
