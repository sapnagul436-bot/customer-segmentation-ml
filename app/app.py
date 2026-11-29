from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Wholesale Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "customer_segments_k2.csv"

DISTRIBUTION_PATH = (
    ROOT / "outputs" / "metrics" / "cluster_distribution_k2.csv"
)

PROFILES_PATH = (
    ROOT / "outputs" / "metrics" / "cluster_spending_profiles_k2.csv"
)

MODEL_PATH = ROOT / "models" / "customer_kmeans_model_k2.joblib"
SCALER_PATH = ROOT / "models" / "customer_scaler_k2.joblib"

FEATURES = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen"
]

MODEL_METRICS = {
    "Silhouette Score": 0.2903,
    "Davies-Bouldin Score": 1.3515,
    "Calinski-Harabasz Score": 189.05
}

CLUSTER_COLORS = {
    0: "#2563EB",
    1: "#0D9488"
}


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #F8FAFC;
    }

    [data-testid="stSidebar"] {
        background-color: #F1F5F9;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #64748B;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }

    .section-title {
        color: #0F172A;
        font-size: 1.35rem;
        font-weight: 650;
    }

    .info-note {
        background-color: #EFF6FF;
        border-left: 4px solid #2563EB;
        padding: 12px 16px;
        border-radius: 5px;
        color: #1E3A8A;
        margin: 12px 0;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. DATA LOADING
# ============================================================

@st.cache_data
def load_project_data():

    customers = pd.read_csv(DATA_PATH)
    distribution = pd.read_csv(DISTRIBUTION_PATH)
    profiles = pd.read_csv(PROFILES_PATH)

    return customers, distribution, profiles


@st.cache_resource
def load_model_artifacts():

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# ============================================================
# 5. DATA VALIDATION
# ============================================================

def validate_customer_data(customers):

    required_columns = FEATURES + ["Cluster"]

    missing_columns = [
        column
        for column in required_columns
        if column not in customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Customer dataset is missing columns: {missing_columns}"
        )

    if customers.empty:
        raise ValueError("Customer dataset is empty.")

    if customers[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values were found in the required customer columns."
        )

    spending_values = customers[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(spending_values).all():
        raise ValueError(
            "The spending dataset contains invalid numeric values."
        )

    if (spending_values < 0).any():
        raise ValueError(
            "Negative spending values were found."
        )

    cluster_values = customers["Cluster"].unique()

    if len(cluster_values) != 2:
        raise ValueError(
            "Expected exactly two customer clusters."
        )

    return True


def prepare_distribution(distribution, customers):

    # Recalculate counts from the actual customer records.
    # This avoids relying on potentially outdated percentages.

    result = (
        customers["Cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Customers")
    )

    result["Percentage"] = (
        result["Customers"] / len(customers) * 100
    )

    return result


def prepare_profiles(profiles, customers):

    # Recalculate profiles from the original spending values.
    # These are the actual average spending amounts, not scaled values.

    result = (
        customers.groupby("Cluster")[FEATURES]
        .mean()
        .reset_index()
    )

    return result


# ============================================================
# 6. CHECK REQUIRED FILES AND LOAD DATA
# ============================================================

REQUIRED_FILES = [
    DATA_PATH,
    DISTRIBUTION_PATH,
    PROFILES_PATH,
    MODEL_PATH,
    SCALER_PATH
]

missing_files = [
    path for path in REQUIRED_FILES
    if not path.is_file()
]

if missing_files:

    st.error("Some required project files are missing.")

    for path in missing_files:
        st.write(f"- {path.relative_to(ROOT)}")

    st.info(
        "Check your project folders and run the required "
        "preprocessing, training, and analysis scripts."
    )

    st.stop()


try:

    customers, saved_distribution, saved_profiles = (
        load_project_data()
    )

    validate_customer_data(customers)

    model, scaler = load_model_artifacts()

    if getattr(model, "n_clusters", None) != 2:
        raise ValueError(
            "The saved K-Means model does not have two clusters."
        )

    if getattr(scaler, "n_features_in_", None) != len(FEATURES):
        raise ValueError(
            "The saved scaler does not match the six spending features."
        )

    if getattr(model, "n_features_in_", None) != len(FEATURES):
        raise ValueError(
            "The saved model does not match the six spending features."
        )

    distribution = prepare_distribution(
        saved_distribution,
        customers
    )

    profiles = prepare_profiles(
        saved_profiles,
        customers
    )

except (ValueError, KeyError, TypeError, OSError) as error:

    st.error(f"Dashboard data validation failed: {error}")
    st.stop()

except Exception as error:

    st.error(
        f"An unexpected error occurred while loading project files: {error}"
    )
    st.stop()


# ============================================================
# 7. SHARED DASHBOARD VALUES
# ============================================================

total_customers = len(customers)
total_clusters = customers["Cluster"].nunique()
total_categories = len(FEATURES)

cluster_labels = sorted(customers["Cluster"].unique())


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📊 Customer Analytics")

st.sidebar.caption(
    "Wholesale Customer Segmentation"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Cluster Analysis",
        "Spending Analysis",
        "Customer Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Configuration")

st.sidebar.write("**Algorithm:** K-Means")
st.sidebar.write("**Clusters:** 2")
st.sidebar.write("**Random State:** 42")

st.sidebar.write(
    "**Preprocessing:** Log Transformation + StandardScaler"
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Internship Project"
)


# ============================================================
# 9. DASHBOARD HEADER
# ============================================================

st.markdown(
    '<div class="main-title">Wholesale Customer Segmentation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An interactive machine learning dashboard for analyzing '
    'wholesale customer purchasing patterns.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 10. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.subheader("Project Overview")

    # KPI metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Customer Clusters",
        total_clusters
    )

    col3.metric(
        "Spending Categories",
        total_categories
    )

    st.divider()

    # Model evaluation
    st.subheader("Model Evaluation")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Silhouette Score",
        f"{MODEL_METRICS['Silhouette Score']:.4f}"
    )

    metric2.metric(
        "Davies-Bouldin Score",
        f"{MODEL_METRICS['Davies-Bouldin Score']:.4f}"
    )

    metric3.metric(
        "Calinski-Harabasz Score",
        f"{MODEL_METRICS['Calinski-Harabasz Score']:.2f}"
    )

    st.markdown(
        """
        <div class="info-note">
        <strong>Model interpretation:</strong>
        The silhouette score indicates modest separation between
        the two clusters. The results should be considered alongside
        the other evaluation metrics and the practical usefulness
        of the customer segments.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # Dataset preview
    st.subheader("Customer Dataset Preview")

    st.caption(
        "Showing the first 10 customer records and their assigned clusters."
    )

    display_columns = FEATURES + ["Cluster"]

    st.dataframe(
        customers[display_columns].head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. CLUSTER ANALYSIS PAGE
# ============================================================

elif page == "Cluster Analysis":

    st.subheader("Customer Cluster Distribution")

    col1, col2 = st.columns([1.2, 1])

    with col1:

        fig_pie = px.pie(
            distribution,
            names="Cluster",
            values="Customers",
            hole=0.55,
            title="Customer Distribution by Cluster",
            color="Cluster",
            color_discrete_map=CLUSTER_COLORS
        )

        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate=(
                "Cluster %{label}<br>"
                "Customers: %{value}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )

        fig_pie.update_layout(
            legend_title="Customer Cluster",
            margin=dict(t=55, b=20, l=20, r=20)
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    with col2:

        st.markdown("#### Cluster Statistics")

        st.dataframe(
            distribution.round(2),
            use_container_width=True,
            hide_index=True
        )

        for _, row in distribution.iterrows():

            cluster = int(row["Cluster"])

            st.metric(
                f"Cluster {cluster} Customers",
                f"{int(row['Customers']):,}",
                f"{row['Percentage']:.2f}% of total"
            )

    st.divider()

    st.subheader("Business Interpretation")

    cluster_0 = profiles.loc[
        profiles["Cluster"] == 0,
        FEATURES
    ].iloc[0]

    cluster_1 = profiles.loc[
        profiles["Cluster"] == 1,
        FEATURES
    ].iloc[0]

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Cluster 0")

        st.write(
            "Fresh-product focused spending pattern"
        )

        st.write(
            f"Average Fresh spending: "
            f"**{cluster_0['Fresh']:,.2f}**"
        )

        st.write(
            f"Average Frozen spending: "
            f"**{cluster_0['Frozen']:,.2f}**"
        )

        st.caption(
            "This cluster has higher average Fresh and Frozen "
            "spending than Cluster 1."
        )

    with col2:

        st.markdown("### Cluster 1")

        st.write(
            "Grocery and household-product focused spending pattern"
        )

        st.write(
            f"Average Grocery spending: "
            f"**{cluster_1['Grocery']:,.2f}**"
        )

        st.write(
            f"Average Milk spending: "
            f"**{cluster_1['Milk']:,.2f}**"
        )

        st.write(
            f"Average Detergents_Paper spending: "
            f"**{cluster_1['Detergents_Paper']:,.2f}**"
        )

        st.caption(
            "This cluster has higher average Milk, Grocery, "
            "and Detergents_Paper spending than Cluster 0."
        )

    st.caption(
        "Cluster descriptions are based on average spending "
        "patterns and do not establish customer motivations."
    )


# ============================================================
# 12. SPENDING ANALYSIS PAGE
# ============================================================

elif page == "Spending Analysis":

    st.subheader("Average Spending Comparison")

    spending_data = profiles.melt(
        id_vars="Cluster",
        value_vars=FEATURES,
        var_name="Category",
        value_name="Average Spending"
    )

    fig_bar = px.bar(
        spending_data,
        x="Category",
        y="Average Spending",
        color="Cluster",
        barmode="group",
        title="Average Annual Spending by Customer Cluster",
        color_discrete_map=CLUSTER_COLORS,
        hover_data={
            "Average Spending": ":,.2f"
        }
    )

    fig_bar.update_layout(
        xaxis_title="Product Category",
        yaxis_title="Average Annual Spending",
        legend_title="Customer Cluster",
        xaxis_tickangle=-25,
        margin=dict(t=60, b=70)
    )

    st.plotly_chart(
        fig_bar,
        use_container_width=True
    )

    st.caption(
        "Values represent average spending in the original dataset scale."
    )

    st.divider()

    # Heatmap
    st.subheader("Customer Spending Profile Heatmap")

    heatmap_data = np.log1p(
        profiles.set_index("Cluster")[FEATURES]
    )

    fig_heatmap = px.imshow(
        heatmap_data,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels={
            "x": "Spending Category",
            "y": "Customer Cluster",
            "color": "Log Spending"
        },
        title="Log-Transformed Average Spending Profiles"
    )

    fig_heatmap.update_layout(
        margin=dict(t=60, b=40)
    )

    st.plotly_chart(
        fig_heatmap,
        use_container_width=True
    )

    st.caption(
        "The heatmap applies log1p to the average original spending "
        "values for visualization. These values are not the "
        "standardized model inputs."
    )

    st.divider()

    st.subheader("Average Spending Table")

    st.dataframe(
        profiles.round(2),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 13. CUSTOMER EXPLORER PAGE
# ============================================================

elif page == "Customer Explorer":

    st.subheader("Explore Customer Segments")

    selected_cluster = st.selectbox(
        "Choose a Customer Cluster",
        cluster_labels,
        format_func=lambda value: f"Cluster {value}"
    )

    filtered_customers = customers.loc[
        customers["Cluster"] == selected_cluster,
        FEATURES + ["Cluster"]
    ]

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Cluster",
        f"Cluster {selected_cluster}"
    )

    col2.metric(
        "Number of Customers",
        f"{len(filtered_customers):,}"
    )

    st.divider()

    st.subheader("Customer Records")

    st.dataframe(
        filtered_customers,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Customer Spending Statistics")

    summary = filtered_customers[FEATURES].describe().T

    st.dataframe(
        summary.round(2),
        use_container_width=True
    )

    # CSV download
    csv_data = filtered_customers.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Selected Cluster Data",
        data=csv_data,
        file_name=f"customer_cluster_{selected_cluster}.csv",
        mime="text/csv"
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Wholesale Customer Segmentation | Machine Learning Project"
)

st.caption(
    "Developed using Python, Pandas, NumPy, Scikit-learn, "
    "Streamlit and Plotly."
)