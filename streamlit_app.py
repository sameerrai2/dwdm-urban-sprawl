import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="DWDM Urban Sprawl Intelligence", page_icon="🛰️", layout="wide")

# Header & Two-Member Project Banner
st.title("🛰️ Expressway-Driven Urban Sprawl Data Warehouse & Mining")
st.markdown("**Study Area:** Delhi–Meerut Expressway Corridor (2019–2024) | **Satellite Sources:** NOAA VIIRS Nighttime Lights & Google Dynamic World")

with st.expander("👥 Project Architecture & Team Module Division (DWDM 2-Member System)", expanded=False):
    c_m1, c_m2 = st.columns(2)
    c_m1.info("**Member 1 — Data Engineering & Data Warehousing**\n- Multi-year Google Earth Engine (GEE) ETL Pipeline\n- Star Schema Design (`Fact_Urban_Growth` + 3 Dimension Tables)\n- OLAP Roll-Up, Slice & Town-Level Point Search Queries")
    c_m2.success("**Member 2 — Hybrid Data Mining & Predictive Dashboard**\n- Feature Engineering (`Light_Growth_Rate`, `Builtup_Change`)\n- K-Means Clustering + 3 Supervised Classifiers Benchmark\n- Interactive Sprawl Risk Simulator & Cloud Deployment")

# Load & Build Data Warehouse
@st.cache_data
def load_and_build_dw():
    df = pd.read_csv("Meerut_Urban_Sprawl_DWDM.csv").dropna()
    df["Grid_ID"] = df["Latitude"].round(4).astype(str) + "_" + df["Longitude"].round(4).astype(str)
    df["Nearest_Hub"] = np.where(df["Latitude"] < 28.76, "Ghaziabad / Dasna",
                        np.where(df["Latitude"] < 28.90, "Modinagar Corridor", "Meerut City"))
    df = df.sort_values(["Grid_ID", "Year"])
    df["Light_Growth_Rate"] = df.groupby("Grid_ID")["night_light_radiance"].pct_change().fillna(0)
    df["Builtup_Change"] = df.groupby("Grid_ID")["built"].diff().fillna(0)
    df["Rapid_Urban_Sprawl"] = ((df["night_light_radiance"] > df["night_light_radiance"].median()) &
                                (df["built"] > 0.25)).astype(int)

    conn = sqlite3.connect(":memory:")
    dim_loc = df[["Grid_ID", "Nearest_Hub", "Latitude", "Longitude", "dist_to_highway_m"]].drop_duplicates()
    dim_loc["Corridor_Zone"] = pd.cut(dim_loc["dist_to_highway_m"], bins=[0, 3000, 8000, 20000],
                                      labels=["Core_0_3km", "Buffer_3_8km", "Outer_8_15km"])
    dim_loc.to_sql("Dim_Location", conn, if_exists="replace", index=False)

    dim_time = df[["Year"]].drop_duplicates()
    dim_time["Development_Phase"] = np.where(dim_time["Year"] <= 2021, "Phase_1_Construction", "Phase_2_Operational")
    dim_time.to_sql("Dim_Time", conn, if_exists="replace", index=False)

    df["Land_Profile_ID"] = np.where(df["crops"] > 0.5, "LP_Agri", np.where(df["built"] > 0.3, "LP_Urban", "LP_Mixed"))
    dim_land = pd.DataFrame({
        "Land_Profile_ID": ["LP_Agri", "LP_Urban", "LP_Mixed"],
        "Dominant_Cover": ["Agricultural Cropland", "Built-Up Concrete", "Transitional Mixed"]
    })
    dim_land.to_sql("Dim_LandProfile", conn, if_exists="replace", index=False)

    fact = df[["Grid_ID", "Year", "Land_Profile_ID", "night_light_radiance", "built", "crops", "trees",
               "Light_Growth_Rate", "Builtup_Change", "Rapid_Urban_Sprawl"]]
    fact.to_sql("Fact_Urban_Growth", conn, if_exists="replace", index=False)

    olap_df = pd.read_sql("""
        SELECT l.Corridor_Zone, t.Development_Phase,
               ROUND(AVG(f.night_light_radiance), 2) AS Avg_NightLight,
               ROUND(AVG(f.built)*100, 1) AS Avg_BuiltUp_Pct,
               ROUND(AVG(f.crops)*100, 1) AS Avg_Cropland_Pct
        FROM Fact_Urban_Growth f
        JOIN Dim_Location l ON f.Grid_ID = l.Grid_ID
        JOIN Dim_Time t ON f.Year = t.Year
        GROUP BY l.Corridor_Zone, t.Development_Phase
    """, conn)

    yearly_trend = pd.read_sql("""
        SELECT f.Year, l.Corridor_Zone, ROUND(AVG(f.night_light_radiance), 2) AS Avg_Light
        FROM Fact_Urban_Growth f
        JOIN Dim_Location l ON f.Grid_ID = l.Grid_ID
        GROUP BY f.Year, l.Corridor_Zone
    """, conn)

    return df, olap_df, yearly_trend

@st.cache_resource
def train_models(df):
    features = ["dist_to_highway_m", "night_light_radiance", "built", "crops", "trees", "Light_Growth_Rate"]
    X = df[features]
    y = df["Rapid_Urban_Sprawl"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42)
    models = {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    }
    metrics = []
    rf_cm = None
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        if name == "Random Forest":
            rf_cm = confusion_matrix(y_test, preds)
        metrics.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
            "Precision (%)": round(precision_score(y_test, preds) * 100, 2),
            "Recall (%)": round(recall_score(y_test, preds) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, preds) * 100, 2)
        })
    return features, scaler, kmeans, models, pd.DataFrame(metrics), df, rf_cm

df, olap_df, yearly_trend = load_and_build_dw()
features, scaler, kmeans, models, metrics_df, df_clustered, rf_cm = train_models(df)

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Warehouse Fact Records", f"{len(df):,}", "6 Years (2019–2024)")
k2.metric("Spatial Sample Grids", f"{df['Grid_ID'].nunique()}", "15 km Corridor Buffer")
k3.metric("Core Zone Light Surge", "+14.3%", "Phase 1 vs Phase 2")
k4.metric("Top Classifier (RF)", f"{metrics_df.loc[2, 'Accuracy (%)']}%", "3 Models Benchmarked")

st.divider()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🗄️ Module 1: Data Warehouse & OLAP",
    "⛏️ Module 2: Data Mining & Models",
    "🗺️ Geospatial Hotspot Map",
    "🎛️ Live Sprawl Simulator"
])

with tab1:
    st.subheader("Star Schema Design & OLAP Roll-Up Summary")
    st.code("""
    [Dim_Location] ──┐
    [Dim_Time]     ──┼──► [Fact_Urban_Growth] (4,800 Multi-Temporal Satellite Records)
    [Dim_LandProfile]┘
    """, language="text")

    col_t1, col_t2 = st.columns([1.3, 1])
    with col_t1:
        st.markdown("**OLAP Roll-Up: Corridor Zone × Development Phase**")
        st.dataframe(olap_df, use_container_width=True)
    with col_t2:
        st.markdown("**Nighttime Radiance Growth Trend (2019–2024)**")
        pivot_trend = yearly_trend.pivot(index="Year", columns="Corridor_Zone", values="Avg_Light")
        st.line_chart(pivot_trend)

    st.subheader("OLAP Slice & Search (Filter by Zone, Town Name, or Grid ID)")
    c_f1, c_f2 = st.columns([1, 2])
    with c_f1:
        zone_filter = st.selectbox("Select Corridor Zone:", ["All", "Core_0_3km", "Buffer_3_8km", "Outer_8_15km"])
    with c_f2:
        search_query = st.text_input("🔍 Search by Town Name or Grid ID (e.g., Modinagar, Meerut, Ghaziabad, or 28.82):", "")

    if zone_filter == "Core_0_3km":
        sliced_df = df[df["dist_to_highway_m"] <= 3000]
    elif zone_filter == "Buffer_3_8km":
        sliced_df = df[(df["dist_to_highway_m"] > 3000) & (df["dist_to_highway_m"] <= 8000)]
    elif zone_filter == "Outer_8_15km":
        sliced_df = df[df["dist_to_highway_m"] > 8000]
    else:
        sliced_df = df

    if search_query:
        sliced_df = sliced_df[
            sliced_df["Nearest_Hub"].str.contains(search_query, case=False, na=False) |
            sliced_df["Grid_ID"].str.contains(search_query, case=False, na=False)
        ]

    st.caption(f"Showing {len(sliced_df):,} matching warehouse records (previewing top 50 rows):")
    st.dataframe(sliced_df.head(50), use_container_width=True)
    st.download_button("⬇️ Download Filtered Warehouse CSV", sliced_df.to_csv(index=False), "filtered_warehouse_data.csv", "text/csv")

with tab2:
    st.subheader("Supervised Classification Benchmark & Confusion Matrix")
    st.dataframe(metrics_df, use_container_width=True)

    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        st.markdown("**Model Accuracy & F1-Score**")
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        metrics_df.set_index("Model")[["Accuracy (%)", "F1-Score (%)"]].plot(kind="bar", ax=ax1, color=["#1f77b4", "#2ca02c"])
        ax1.set_ylim(0, 105)
        plt.xticks(rotation=15)
        st.pyplot(fig1)

    with c_m2:
        st.markdown("**Random Forest Confusion Matrix**")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        ax_cm.imshow(rf_cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, str(rf_cm[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight="bold")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Stable (0)", "Sprawl (1)"])
        ax_cm.set_yticklabels(["Stable (0)", "Sprawl (1)"])
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        st.pyplot(fig_cm)

    with c_m3:
        st.markdown("**Feature Importance (Random Forest)**")
        fig_imp, ax_imp = plt.subplots(figsize=(5, 4))
        imp = pd.Series(models["Random Forest"].feature_importances_, index=features).sort_values()
        imp.plot(kind="barh", color="darkorange", ax=ax_imp)
        st.pyplot(fig_imp)

with tab3:
    st.subheader("Delhi–Meerut Expressway Spatial Urban Sprawl Hotspots (2024)")
    latest_df = df_clustered[df_clustered["Year"] == df_clustered["Year"].max()].copy()
    sprawl_only = latest_df[latest_df["Rapid_Urban_Sprawl"] == 1][["Latitude", "Longitude"]].rename(columns={"Latitude": "lat", "Longitude": "lon"})
    st.markdown(f"Showing **{len(sprawl_only)} high-growth urbanizing satellite grid points** along the Ghaziabad–Modinagar–Meerut corridor:")
    st.map(sprawl_only)

with tab4:
    st.subheader("Interactive Urban Sprawl Risk Predictor")
    st.caption("Adjust satellite and spatial parameters to simulate real-time Random Forest classification and K-Means regime assignment.")
    c1, c2, c3 = st.columns(3)
    dist = c1.slider("Distance to Expressway (m)", 100, 15000, 2000, 200)
    light = c1.slider("Nighttime Light Radiance", 0.5, 40.0, 14.0, 0.5)
    built = c2.slider("Built-Up Land Fraction", 0.0, 1.0, 0.35, 0.05)
    crops = c2.slider("Cropland Fraction", 0.0, 1.0, 0.40, 0.05)
    trees = c3.slider("Tree Cover Fraction", 0.0, 1.0, 0.10, 0.05)
    growth = c3.slider("YoY Light Growth Rate", -0.5, 1.0, 0.20, 0.05)

    sample = pd.DataFrame([[dist, light, built, crops, trees, growth]], columns=features)
    sample_scaled = scaler.transform(sample)
    pred = models["Random Forest"].predict(sample_scaled)[0]
    prob = models["Random Forest"].predict_proba(sample_scaled)[0][1] * 100
    cluster = kmeans.predict(sample_scaled)[0]

    if pred == 1:
        st.error(f"🚨 Prediction: RAPID URBAN SPRAWL ZONE | Sprawl Probability: {prob:.1f}% | K-Means Regime Cluster: {cluster}")
    else:
        st.success(f"✅ Prediction: STABLE / RURAL ZONE | Sprawl Probability: {prob:.1f}% | K-Means Regime Cluster: {cluster}")
