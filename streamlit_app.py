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
from sklearn.metrics import accuracy_score, f1_score

st.set_page_config(page_title="DWDM Urban Sprawl Intelligence", layout="wide")
st.title("Expressway-Driven Urban Sprawl Data Warehouse & Mining")
st.caption("Delhi–Meerut Expressway Corridor (2019–2024) | NOAA VIIRS Nighttime Lights & Google Dynamic World")

@st.cache_data
def load_and_build_dw():
    df = pd.read_csv("Meerut_Urban_Sprawl_DWDM.csv").dropna()
    df["Grid_ID"] = df["Latitude"].round(4).astype(str) + "_" + df["Longitude"].round(4).astype(str)
    df = df.sort_values(["Grid_ID", "Year"])
    df["Light_Growth_Rate"] = df.groupby("Grid_ID")["night_light_radiance"].pct_change().fillna(0)
    df["Builtup_Change"] = df.groupby("Grid_ID")["built"].diff().fillna(0)
    df["Rapid_Urban_Sprawl"] = ((df["night_light_radiance"] > df["night_light_radiance"].median()) &
                                (df["built"] > 0.25)).astype(int)

    conn = sqlite3.connect(":memory:")
    dim_loc = df[["Grid_ID", "Latitude", "Longitude", "dist_to_highway_m"]].drop_duplicates()
    dim_loc["Corridor_Zone"] = pd.cut(dim_loc["dist_to_highway_m"], bins=[0, 3000, 8000, 20000],
                                      labels=["Core_0_3km", "Buffer_3_8km", "Outer_8_15km"])
    dim_loc.to_sql("Dim_Location", conn, if_exists="replace", index=False)

    dim_time = df[["Year"]].drop_duplicates()
    dim_time["Development_Phase"] = np.where(dim_time["Year"] <= 2021, "Phase_1_Construction", "Phase_2_Operational")
    dim_time.to_sql("Dim_Time", conn, if_exists="replace", index=False)

    fact = df[["Grid_ID", "Year", "night_light_radiance", "built", "crops", "trees",
               "Light_Growth_Rate", "Builtup_Change", "Rapid_Urban_Sprawl"]]
    fact.to_sql("Fact_Urban_Growth", conn, if_exists="replace", index=False)

    olap_df = pd.read_sql("""
        SELECT l.Corridor_Zone, t.Development_Phase,
               ROUND(AVG(f.night_light_radiance), 2) AS Avg_NightLight,
               ROUND(AVG(f.built)*100, 1) AS Avg_BuiltUp_Pct
        FROM Fact_Urban_Growth f
        JOIN Dim_Location l ON f.Grid_ID = l.Grid_ID
        JOIN Dim_Time t ON f.Year = t.Year
        GROUP BY l.Corridor_Zone, t.Development_Phase
    """, conn)

    return df, olap_df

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
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        metrics.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, preds) * 100, 2)
        })
    return features, scaler, kmeans, models, pd.DataFrame(metrics), df

df, olap_df = load_and_build_dw()
features, scaler, kmeans, models, metrics_df, df_clustered = train_models(df)

tab1, tab2, tab3 = st.tabs(["Module 1: Data Warehouse & OLAP", "Module 2: Data Mining & Models", "Live Sprawl Simulator"])

with tab1:
    st.subheader("Star Schema OLAP Roll-Up Summary")
    st.dataframe(olap_df, use_container_width=True)
    zone_filter = st.selectbox("Filter Raw Warehouse Records by Corridor Zone:", ["All", "Core_0_3km", "Buffer_3_8km", "Outer_8_15km"])
    if zone_filter == "Core_0_3km":
        st.dataframe(df[df["dist_to_highway_m"] <= 3000].head(50), use_container_width=True)
    elif zone_filter == "Buffer_3_8km":
        st.dataframe(df[(df["dist_to_highway_m"] > 3000) & (df["dist_to_highway_m"] <= 8000)].head(50), use_container_width=True)
    elif zone_filter == "Outer_8_15km":
        st.dataframe(df[df["dist_to_highway_m"] > 8000].head(50), use_container_width=True)
    else:
        st.dataframe(df.head(50), use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Classifier Benchmark")
        st.dataframe(metrics_df, use_container_width=True)
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        metrics_df.set_index("Model")[["Accuracy (%)", "F1-Score (%)"]].plot(kind="bar", ax=ax1)
        ax1.set_ylim(0, 105)
        plt.xticks(rotation=15)
        st.pyplot(fig1)
    with col2:
        st.subheader("Spatial K-Means Urban Regimes")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sc = ax2.scatter(df_clustered["Longitude"], df_clustered["Latitude"], c=df_clustered["Cluster"], cmap="viridis", alpha=0.6, s=20)
        ax2.set_xlabel("Longitude")
        ax2.set_ylabel("Latitude")
        plt.colorbar(sc, ax=ax2, label="Cluster ID")
        st.pyplot(fig2)

with tab3:
    st.subheader("Interactive Urban Sprawl Risk Predictor")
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
        st.error(f"Prediction: RAPID URBAN SPRAWL ZONE (Probability: {prob:.1f}% | K-Means Cluster: {cluster})")
    else:
        st.success(f"Prediction: STABLE / RURAL ZONE (Sprawl Probability: {prob:.1f}% | K-Means Cluster: {cluster})")