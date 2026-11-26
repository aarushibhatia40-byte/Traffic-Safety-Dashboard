import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Dashboard settings
st.set_page_config(
    page_title="Traffic Safety Dashboard",
    layout="wide"
)
# ---------------- PREMIUM DARK THEME ----------------

st.markdown("""
<style>


/* Prediction Page - Number Input Labels */
div[data-testid="stNumberInput"] label,
div[data-testid="stNumberInput"] label *,
div[data-testid="stNumberInput"] [data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Prediction Button - Black Text */
div.stButton > button,
div.stButton > button *,
div[data-testid="stButton"] button,
div[data-testid="stButton"] button * {
    color: #000000 !important;
    opacity: 1 !important;
}

/* Prediction Button - Hover Effect */
div.stButton > button:hover,
div[data-testid="stButton"] button:hover {
    color: #000000 !important;
    background-color: #22D3EE !important;
    border-color: #22D3EE !important;
}

/* Selectbox label - WHITE */
div[data-testid="stSelectbox"] label,
div[data-testid="stSelectbox"] label *,
div[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}


/* Download button text - BLACK */
div[data-testid="stDownloadButton"] button,
div[data-testid="stDownloadButton"] button * {
    color: #000000 !important;
}

/* Main dashboard background */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Sidebar navigation text - WHITE */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] [data-testid="stRadio"] *,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
}

/* Sidebar information box */
section[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #FFFFFF !important;
}

/* Main headings */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px;
}

/* Metric labels - WHITE */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Metric numbers - CYAN */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #22D3EE !important;
}

</style>
""", unsafe_allow_html=True)

# Dashboard heading
st.title("🚦 Traffic Safety and Accident Analysis")
st.subheader("Smart Cities Using Data Science")
# Project Description
st.markdown("""
<div style="
    background-color: #1E293B;
    padding: 18px 22px;
    border-radius: 12px;
    border-left: 4px solid #22D3EE;
    margin-top: 15px;
    margin-bottom: 25px;
">
    <p style="
        color: #E2E8F0;
        font-size: 16px;
        line-height: 1.7;
        margin: 0;
    ">
        🚦 <b>About This Project:</b>
        This interactive Traffic Safety Dashboard uses Data Science
        and Machine Learning to analyze road accident patterns across
        53 Indian cities. It helps identify high-risk cities, explore
        accident trends, study correlations, perform clustering, and
        predict road accident fatalities to support smarter and safer
        urban transportation.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("🚦 Traffic Safety Dashboard")

page = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Overview",
        "🏙️ City Analysis",
        "📊 Top Cities",
        "🔗 Correlation",
        "🎯 Clustering",
        "🤖 Prediction",
        "📈 Model Comparison"
    ]
)

st.sidebar.divider()
st.sidebar.info("Traffic Safety and Accident Analysis for Smart Cities")

# Load dataset
df = pd.read_csv("ADSI_Table_1A.2_2_cleaned.csv")

# Select 53 cities
cities_df = df.iloc[39:92].copy()

# Convert columns to numeric
for col in ["Road_Cases", "Road_Injured", "Road_Died"]:
    cities_df[col] = pd.to_numeric(
        cities_df[col], errors="coerce"
    )

# Calculate totals
total_cases = cities_df["Road_Cases"].sum()
total_injured = cities_df["Road_Injured"].sum()
total_deaths = cities_df["Road_Died"].sum()


# ---------------- OVERVIEW PAGE ----------------

if page == "🏠 Overview":

    st.header("🏠 Traffic Safety Overview")

    st.success("Dataset loaded successfully! 🎉")

    st.write("Total Cities:", len(cities_df))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🚗 Total Road Accidents", f"{total_cases:,.0f}")

    with col2:
        st.metric("🏥 Total Injured", f"{total_injured:,.0f}")

    with col3:
        st.metric("💔 Total Deaths", f"{total_deaths:,.0f}")

    st.subheader("📊 City-wise Accident Dataset")
    st.dataframe(cities_df, use_container_width=True)


    # Download Cleaned Dataset
    st.divider()

    st.subheader("📥 Download Dataset")

    st.write(
        "Download the cleaned traffic accident dataset "
        "used in this project for further analysis."
    )

    csv = cities_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Cleaned Dataset",
        data=csv,
        file_name="Traffic_Safety_Cleaned_Dataset.csv",
        mime="text/csv"
    )

# ---------------- CITY ANALYSIS PAGE ----------------

elif page == "🏙️ City Analysis":

    st.header("🏙️ City-wise Accident Analysis")

    selected_city = st.selectbox(
        "Select a City",
        sorted(cities_df["Location"].dropna().unique())
    )

    city_data = cities_df[
        cities_df["Location"] == selected_city
    ].iloc[0]

    st.subheader(f"📍 Accident Statistics for {selected_city}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🚗 Road Accident Cases",
                  f"{city_data['Road_Cases']:,.0f}")

    with col2:
        st.metric("🏥 Road Injured",
                  f"{city_data['Road_Injured']:,.0f}")

    with col3:
        st.metric("💔 Road Deaths",
                  f"{city_data['Road_Died']:,.0f}")

    # City comparison graph
    comparison_data = pd.DataFrame({
        "Category": [
            "Road Accidents",
            "Road Injured",
            "Road Deaths"
        ],
        "Count": [
            city_data["Road_Cases"],
            city_data["Road_Injured"],
            city_data["Road_Died"]
        ]
    })

       # Premium Dark City Analysis Graph
    city_fig = px.bar(
        comparison_data,
        x="Category",
        y="Count",
        color="Category",
        text="Count",
        color_discrete_map={
            "Road Accidents": "#22D3EE",
            "Road Injured": "#A78BFA",
            "Road Deaths": "#FB7185"
        },
        labels={
            "Category": "Accident Category",
            "Count": "Number of People / Cases"
        }
    )

    city_fig.update_layout(
        template="plotly_dark",
        height=380,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0", size=12),
        margin=dict(l=30, r=20, t=30, b=30),
        showlegend=False,
        xaxis=dict(
            showgrid=False,
            title=None
        ),
        yaxis=dict(
            gridcolor="#334155",
            title="Count"
        )
    )

    city_fig.update_traces(
        textposition="outside",
        texttemplate="%{y:,.0f}",
        textfont=dict(color="#FFFFFF", size=12),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Count: %{y:,.0f}<extra></extra>"
        )
    )

    with st.container(border=True):
        st.subheader(f"📊 Accident Breakdown — {selected_city}")
        st.plotly_chart(city_fig, use_container_width=True)


# ---------------- TOP CITIES PAGE ----------------

# ---------------- TOP CITIES PAGE ----------------

elif page == "📊 Top Cities":

    st.header("📊 Top 10 Cities by Road Accidents")

    st.caption(
        "Explore the cities reporting the highest number of road accidents."
    )

    # Select top 10 cities
    top10_cities = cities_df.nlargest(10, "Road_Cases")

    # Create interactive graph
    fig = px.bar(
        top10_cities,
        x="Location",
        y="Road_Cases",
        text="Road_Cases",
        labels={
            "Location": "City",
            "Road_Cases": "Road Accidents"
        },
        color_discrete_sequence=["#22D3EE"]
    )

    # Premium dark graph styling
    fig.update_layout(
        template="plotly_dark",
        height=380,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0", size=12),
        margin=dict(l=30, r=20, t=30, b=30),
        xaxis=dict(
            tickangle=-35,
            showgrid=False,
            title=None
        ),
        yaxis=dict(
            gridcolor="#334155",
            title="Number of Accidents"
        ),
        showlegend=False
    )

    fig.update_traces(
        textposition="outside",
        textfont=dict(color="#FFFFFF", size=11),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Road Accidents: %{y:,}<extra></extra>"
        )
    )

    # Dashboard-style graph container
    with st.container(border=True):
        st.subheader("🚦 Highest Accident-Prone Cities")
        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ---------------- CORRELATION PAGE ----------------

elif page == "🔗 Correlation":

    st.header("🔗 Correlation Analysis")

    st.write(
        "This section shows the relationship between "
        "road accident cases, injuries, and deaths."
    )

    # Select numerical columns
    correlation_data = cities_df[
        ["Road_Cases", "Road_Injured", "Road_Died"]
    ]

    # Calculate correlation
    correlation_matrix = correlation_data.corr()

        # Premium Dark Correlation Heatmap
    fig_corr = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale=[
            [0.0, "#A78BFA"],
            [0.5, "#1E293B"],
            [1.0, "#22D3EE"]
        ],
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={
            "color": "Correlation"
        }
    )

    fig_corr.update_layout(
        template="plotly_dark",
        height=380,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(
            color="#E2E8F0",
            size=12
        ),
        margin=dict(
            l=30,
            r=30,
            t=30,
            b=30
        ),
        coloraxis_colorbar=dict(
            title="Correlation",
            thickness=12,
            len=0.75
        )
    )

    fig_corr.update_traces(
        textfont=dict(
            color="#FFFFFF",
            size=14
        ),
        hovertemplate=(
            "Variable 1: %{x}<br>"
            "Variable 2: %{y}<br>"
            "Correlation: %{z:.2f}"
            "<extra></extra>"
        )
    )

    with st.container(border=True):
        st.subheader("📊 Correlation Heatmap")
        st.plotly_chart(
            fig_corr,
            use_container_width=True
        )

    # Show correlation table
    st.subheader("📊 Correlation Matrix")
    st.dataframe(correlation_matrix.round(2))
    # ---------------- CLUSTERING PAGE ----------------

elif page == "🎯 Clustering":

    st.header("🎯 K-Means Clustering Analysis")

    st.write(
        "K-Means groups cities based on similarities in "
        "road accident cases, injuries, and deaths."
    )

    # Prepare clustering data
    cluster_data = cities_df[
        ["Location", "Road_Cases", "Road_Injured", "Road_Died"]
    ].dropna().copy()

    features = cluster_data[
        ["Road_Cases", "Road_Injured", "Road_Died"]
    ]

    # Standardize features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Apply K-Means
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_data["Cluster"] = kmeans.fit_predict(scaled_features)

    # Display cluster counts
    st.subheader("📊 Number of Cities in Each Cluster")

    cluster_counts = (
        cluster_data["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = ["Cluster", "Cities"]
    cluster_counts["Cluster"] = cluster_counts["Cluster"].astype(str)

    # Cluster count graph
    fig_count = px.bar(
        cluster_counts,
        x="Cluster",
        y="Cities",
        color="Cluster",
        text="Cities",
        color_discrete_map={
            "0": "#22D3EE",
            "1": "#A78BFA",
            "2": "#FB7185"
        }
    )

    fig_count.update_layout(
        template="plotly_dark",
        height=340,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0"),
        margin=dict(l=30, r=20, t=25, b=30),
        showlegend=False,
        xaxis=dict(
            title="Cluster",
            showgrid=False
        ),
        yaxis=dict(
            title="Number of Cities",
            gridcolor="#334155"
        )
    )

    fig_count.update_traces(
        textposition="outside",
        hovertemplate=(
            "Cluster: %{x}<br>"
            "Cities: %{y}<extra></extra>"
        )
    )

    with st.container(border=True):
        st.plotly_chart(fig_count, use_container_width=True)

    # Interactive clustering scatter plot
    st.subheader("🏙️ City Clustering Visualization")

    cluster_data["Cluster_Label"] = (
        cluster_data["Cluster"].astype(str)
    )

    fig_cluster = px.scatter(
        cluster_data,
        x="Road_Cases",
        y="Road_Died",
        color="Cluster_Label",
        size="Road_Injured",
        hover_name="Location",
        color_discrete_map={
            "0": "#22D3EE",
            "1": "#A78BFA",
            "2": "#FB7185"
        },
        labels={
            "Road_Cases": "Road Accident Cases",
            "Road_Died": "Road Deaths",
            "Cluster_Label": "Cluster"
        }
    )

    fig_cluster.update_layout(
        template="plotly_dark",
        height=400,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0"),
        margin=dict(l=30, r=20, t=25, b=30),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
        legend_title_text="Cluster"
    )

    fig_cluster.update_traces(
        marker=dict(
            opacity=0.85,
            line=dict(width=1, color="#FFFFFF")
        )
    )

    with st.container(border=True):
        st.plotly_chart(fig_cluster, use_container_width=True)

    # Display cluster table
    st.subheader("📋 City-wise Cluster Assignment")

    st.dataframe(
        cluster_data[
            [
                "Location",
                "Road_Cases",
                "Road_Injured",
                "Road_Died",
                "Cluster"
            ]
        ],
        use_container_width=True
    )


# ---------------- PREDICTION PAGE ----------------

elif page == "🤖 Prediction":

    st.header("🤖 Road Deaths Estimation")

    st.write(
        "Enter road accident cases and injured people "
        "to estimate road deaths using Linear Regression."
    )

    # Prepare dataset
    prediction_data = cities_df[
        ["Road_Cases", "Road_Injured", "Road_Died"]
    ].dropna()

    X = prediction_data[["Road_Cases", "Road_Injured"]]
    y = prediction_data["Road_Died"]

    # Train Linear Regression model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Prediction input section
    with st.container(border=True):

        st.subheader("📝 Enter Accident Information")

        col1, col2 = st.columns(2)

        with col1:
            cases = st.number_input(
                "🚗 Enter Road Accident Cases",
                min_value=0,
                value=1000,
                step=1
            )

        with col2:
            injured = st.number_input(
                "🏥 Enter Number of Injured People",
                min_value=0,
                value=800,
                step=1
            )

        # Prediction button
        if st.button("🔮 Predict Road Deaths"):

            input_data = pd.DataFrame({
                "Road_Cases": [cases],
                "Road_Injured": [injured]
            })

            predicted_deaths = model.predict(input_data)[0]

            st.success(
                f"💔 Estimated Road Deaths: "
                f"{max(0, predicted_deaths):,.0f}"
            )

            st.caption(
                "This is a statistical estimate based on historical "
                "city-level data, not a forecast of future accidents."
            )


# ---------------- MODEL COMPARISON PAGE ----------------

elif page == "📈 Model Comparison":

    st.header("📈 Machine Learning Model Comparison")

    st.write(
        "Comparing Random Forest Regression and Linear Regression "
        "for estimating road deaths using accident cases and injuries."
    )

    # Prepare data
    model_data = cities_df[
        ["Road_Cases", "Road_Injured", "Road_Died"]
    ].dropna()

    X = model_data[["Road_Cases", "Road_Injured"]]
    y = model_data["Road_Died"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    rf_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    # Train Linear Regression
    lr_model = LinearRegression()

    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    # Calculate evaluation metrics
    comparison_df = pd.DataFrame({
        "Model": ["Random Forest", "Linear Regression"],
        "MAE": [
            mean_absolute_error(y_test, rf_pred),
            mean_absolute_error(y_test, lr_pred)
        ],
        "RMSE": [
            np.sqrt(mean_squared_error(y_test, rf_pred)),
            np.sqrt(mean_squared_error(y_test, lr_pred))
        ],
        "R2 Score": [
            r2_score(y_test, rf_pred),
            r2_score(y_test, lr_pred)
        ]
    })

    # Display comparison table
    st.subheader("📊 Model Performance Results")

    st.dataframe(
        comparison_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    # Graph colors
    model_colors = {
        "Random Forest": "#22D3EE",
        "Linear Regression": "#A78BFA"
    }

    # MAE comparison graph
    fig_mae = px.bar(
        comparison_df,
        x="Model",
        y="MAE",
        color="Model",
        text_auto=".2f",
        color_discrete_map=model_colors
    )

    fig_mae.update_layout(
        template="plotly_dark",
        height=320,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=25, b=25),
        showlegend=False,
        xaxis=dict(title=None, showgrid=False),
        yaxis=dict(title="MAE", gridcolor="#334155")
    )

    fig_mae.update_traces(textposition="outside")

    # RMSE comparison graph
    fig_rmse = px.bar(
        comparison_df,
        x="Model",
        y="RMSE",
        color="Model",
        text_auto=".2f",
        color_discrete_map=model_colors
    )

    fig_rmse.update_layout(
        template="plotly_dark",
        height=320,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=25, b=25),
        showlegend=False,
        xaxis=dict(title=None, showgrid=False),
        yaxis=dict(title="RMSE", gridcolor="#334155")
    )

    fig_rmse.update_traces(textposition="outside")

    # Display MAE and RMSE side by side
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("📉 MAE")
            st.caption("Lower is better")
            st.plotly_chart(fig_mae, use_container_width=True)

    with col2:
        with st.container(border=True):
            st.subheader("📉 RMSE")
            st.caption("Lower is better")
            st.plotly_chart(fig_rmse, use_container_width=True)

    # R2 comparison graph
    fig_r2 = px.bar(
        comparison_df,
        x="Model",
        y="R2 Score",
        color="Model",
        text_auto=".3f",
        color_discrete_map=model_colors
    )

    fig_r2.update_layout(
        template="plotly_dark",
        height=320,
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=25, b=25),
        showlegend=False,
        xaxis=dict(title=None, showgrid=False),
        yaxis=dict(
            title="R² Score",
            gridcolor="#334155",
            zeroline=True,
            zerolinecolor="#94A3B8"
        )
    )

    fig_r2.update_traces(textposition="outside")

    with st.container(border=True):
        st.subheader("📈 R² Score Comparison")
        st.caption("Higher is better")
        st.plotly_chart(fig_r2, use_container_width=True)

    # Identify better model
    best_model = comparison_df.loc[
        comparison_df["RMSE"].idxmin(), "Model"
    ]

    st.success(
        f"🏆 Best Performing Model (based on test RMSE): {best_model}"
    )

    st.caption(
        "Results are based on a small city-level dataset and "
        "one train-test split. Performance may vary with other splits."
    )


# ---------------- UPCOMING PAGES ----------------

else:
    st.info("🚧 This section is coming soon!")