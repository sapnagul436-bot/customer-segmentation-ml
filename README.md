# Wholesale Customer Segmentation

An end-to-end Machine Learning project that applies K-Means clustering to segment wholesale customers based on their annual spending patterns.

## Project Overview

This project uses unsupervised machine learning to identify groups of wholesale customers with similar purchasing patterns.

The analysis is based on six annual spending categories from the Wholesale Customers dataset. The final model uses log transformation, feature scaling, and K-Means clustering with two clusters.

An interactive dashboard built with Streamlit and Plotly allows users to explore the customer segments and their spending profiles.

## Objectives

- Explore and understand wholesale customer spending data.
- Preprocess spending features for clustering.
- Apply K-Means clustering.
- Compare clustering configurations using evaluation metrics.
- Analyze customer segments and spending patterns.
- Build an interactive dashboard for data exploration.

## Dataset

**Dataset:** Wholesale Customers Dataset

**Total Records:** 440 customers

**Features Used:**

| Feature | Description |
|---|---|
| Fresh | Annual spending on fresh products |
| Milk | Annual spending on milk products |
| Grocery | Annual spending on grocery products |
| Frozen | Annual spending on frozen products |
| Detergents_Paper | Annual spending on detergents and paper products |
| Delicassen | Annual spending on delicatessen products |

The `Channel` and `Region` columns are not used as clustering features.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Plotly
- Jupyter Notebook

## Machine Learning Workflow

1. Data loading and inspection
2. Data cleaning and validation
3. Exploratory Data Analysis
4. Log transformation using `np.log1p()`
5. Feature scaling using `StandardScaler`
6. K-Means clustering
7. Model evaluation
8. Cluster interpretation
9. Data visualization
10. Interactive dashboard development

## Final Model

**Algorithm:** K-Means Clustering

**Number of Clusters:** 2

**Random State:** 42

**Initialization:** 10 runs (`n_init=10`)

**Preprocessing:**
- Log transformation (`np.log1p`)
- Standardization (`StandardScaler`)

### Model Evaluation

| Metric | Score |
|---|---:|
| Silhouette Score | 0.2903 |
| Davies-Bouldin Score | 1.3515 |
| Calinski-Harabasz Score | 189.05 |

The silhouette score indicates modest separation between the two clusters. The results should be interpreted alongside the other evaluation metrics.

## Customer Segmentation Results

| Cluster | Customers | Percentage |
|---|---:|---:|
| Cluster 0 | 252 | 57.27% |
| Cluster 1 | 188 | 42.73% |

### Cluster Interpretation

**Cluster 0: Fresh and Frozen Spending Pattern**

This cluster has higher average spending on Fresh and Frozen products compared with Cluster 1.

**Cluster 1: Grocery and Household Product Spending Pattern**

This cluster has higher average spending on Milk, Grocery, and Detergents_Paper products compared with Cluster 0.

These descriptions represent observed spending patterns and do not establish customer motivations.

## Interactive Dashboard

The Streamlit dashboard provides four main sections:

1. **Overview:** Dataset summary and model evaluation metrics.
2. **Cluster Analysis:** Customer distribution and cluster interpretation.
3. **Spending Analysis:** Average spending comparison and heatmap.
4. **Customer Explorer:** Filter customer records by cluster and download selected data as CSV.

## Project Structure

```text
Task_02_Customer_Segmentation/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   └── metrics/
│
├── src/
│
├── .streamlit/
│   └── config.toml
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project

```bash
cd Task_02_Customer_Segmentation
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib streamlit plotly jupyter
```

### 6. Run the Dashboard

```bash
python -m streamlit run .\app\app.py
```

Open the local URL displayed in the terminal.

## Results and Visualizations

The project includes visualizations for:

- Customer cluster distribution
- Average spending comparison
- Customer spending profile heatmap

Generated visualizations are stored in `outputs/figures/`.

## Limitations

- K-Means requires the number of clusters to be selected in advance.
- The silhouette score indicates that the clusters have only modest separation.
- Cluster labels represent spending patterns, not verified customer behavior or motivations.
- The analysis is based on the available dataset and its six spending features.

## Conclusion

This project demonstrates an end-to-end unsupervised machine learning workflow, from data preprocessing and clustering to model evaluation, visualization, and interactive dashboard development.

The final K-Means model identifies two customer segments with different annual spending patterns.

---

**Project Category:** Unsupervised Machine Learning  
**Task:** Customer Segmentation  
**Tools:** Python, Scikit-learn, Streamlit, Plotly