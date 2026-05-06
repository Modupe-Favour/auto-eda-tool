import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Required for Streamlit compatibility
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64

sns.set_style("whitegrid")

# ── Basic Info ───────────────────────────────────────────────
def get_basic_info(df):
    """Returns key dataset statistics"""
    return {
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Numeric Columns": len(df.select_dtypes(include="number").columns),
        "Categorical Columns": len(df.select_dtypes(include="object").columns),
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Memory Usage (KB)": round(df.memory_usage(deep=True).sum() / 1024, 2)
    }

# ── Missing Values ───────────────────────────────────────────
def get_missing_values(df):
    """Returns missing value counts and percentages"""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    result = pd.DataFrame({
        "Column": missing.index,
        "Missing Count": missing.values,
        "Missing %": pct.values
    })
    return result[result["Missing Count"] > 0].sort_values(
        "Missing Count", ascending=False).reset_index(drop=True)

# ── Summary Statistics ───────────────────────────────────────
def get_summary_stats(df):
    """Returns descriptive statistics"""
    return df.describe().T.round(3)

# ── Missing Heatmap ──────────────────────────────────────────
def plot_missing_heatmap(df):
    """Plotly heatmap of missing values"""
    missing_matrix = df.isnull().astype(int)
    fig = px.imshow(missing_matrix.T,
                    color_continuous_scale=["#E8F4FD", "#EF553B"],
                    title="Missing Values Heatmap (Red = Missing)",
                    aspect="auto")
    fig.update_layout(height=400,
                      xaxis_title="Row Index",
                      yaxis_title="Column")
    return fig

# ── Distributions ────────────────────────────────────────────
def plot_distributions(df):
    """Returns list of Plotly histogram figures"""
    numeric_cols = df.select_dtypes(include="number").columns
    figs = []
    for col in numeric_cols:
        fig = px.histogram(df, x=col, nbins=30,
                           marginal="box",
                           title=f"Distribution of {col}",
                           color_discrete_sequence=["#2E75B6"])
        fig.update_layout(height=350)
        figs.append((col, fig))
    return figs

# ── Correlation Heatmap ──────────────────────────────────────
def plot_correlation_heatmap(df):
    """Plotly correlation heatmap"""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return None
    corr = numeric_df.corr().round(2)
    fig = px.imshow(corr,
                    text_auto=True,
                    color_continuous_scale="RdBu_r",
                    title="Correlation Heatmap",
                    zmin=-1, zmax=1)
    fig.update_layout(height=500)
    return fig

# ── Outlier Detection ────────────────────────────────────────
def plot_outliers(df):
    """Returns list of Plotly box plot figures"""
    numeric_cols = df.select_dtypes(include="number").columns
    figs = []
    for col in numeric_cols:
        fig = px.box(df, y=col,
                     title=f"Outliers in {col}",
                     color_discrete_sequence=["#EF553B"])
        fig.update_layout(height=350)
        figs.append((col, fig))
    return figs

# ── Categorical Analysis ─────────────────────────────────────
def plot_categorical(df):
    """Returns list of Plotly bar chart figures for cat columns"""
    cat_cols = df.select_dtypes(include="object").columns
    figs = []
    for col in cat_cols:
        if df[col].nunique() <= 30:
            counts = df[col].value_counts().reset_index()
            counts.columns = [col, "Count"]
            fig = px.bar(counts, x=col, y="Count",
                         title=f"Value Counts — {col}",
                         color="Count",
                         color_continuous_scale="Blues")
            fig.update_layout(height=350)
            figs.append((col, fig))
    return figs

# ── Outlier Summary ──────────────────────────────────────────
def get_outlier_summary(df):
    """Returns IQR-based outlier counts per column"""
    numeric_cols = df.select_dtypes(include="number").columns
    results = []
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)][col].count()
        pct = round(outliers / len(df) * 100, 2)
        results.append({
            "Column": col,
            "Outlier Count": int(outliers),
            "Outlier %": pct,
            "Lower Bound": round(lower, 2),
            "Upper Bound": round(upper, 2)
        })
    return pd.DataFrame(results).sort_values(
        "Outlier Count", ascending=False).reset_index(drop=True)

# ── HTML Report Generator ────────────────────────────────────
def generate_html_report(df, filename="dataset"):
    """Generates a standalone HTML EDA report"""
    info = get_basic_info(df)
    missing = get_missing_values(df)
    stats = get_summary_stats(df)
    outliers = get_outlier_summary(df)

    corr_fig = plot_correlation_heatmap(df)
    corr_html = corr_fig.to_html(full_html=False,
                                  include_plotlyjs=False) \
        if corr_fig else "<p>Not enough numeric columns.</p>"

    dist_figs = plot_distributions(df)
    dist_html = ""
    for col, fig in dist_figs[:6]:
        dist_html += fig.to_html(full_html=False,
                                  include_plotlyjs=False)

    cat_figs = plot_categorical(df)
    cat_html = ""
    for col, fig in cat_figs[:4]:
        cat_html += fig.to_html(full_html=False,
                                 include_plotlyjs=False)

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>EDA Report — {filename}</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px;
                   background: #F8FAFC; color: #1A1A1A; }}
            h1 {{ color: #1B3A5C; border-bottom: 3px solid #2E75B6;
                 padding-bottom: 10px; }}
            h2 {{ color: #2E75B6; margin-top: 40px; }}
            .metric-grid {{ display: grid;
                           grid-template-columns: repeat(4, 1fr);
                           gap: 15px; margin: 20px 0; }}
            .metric-card {{ background: white; padding: 20px;
                           border-radius: 8px; text-align: center;
                           box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            .metric-value {{ font-size: 32px; font-weight: bold;
                            color: #1B3A5C; }}
            .metric-label {{ font-size: 13px; color: #555; }}
            table {{ width: 100%; border-collapse: collapse;
                    background: white; border-radius: 8px;
                    overflow: hidden;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            th {{ background: #1B3A5C; color: white;
                 padding: 12px; text-align: left; }}
            td {{ padding: 10px 12px; border-bottom: 1px solid #eee; }}
            tr:hover {{ background: #F0F7FF; }}
            .chart-grid {{ display: grid;
                          grid-template-columns: repeat(2, 1fr);
                          gap: 20px; }}
        </style>
    </head>
    <body>
        <h1>📊 Automated EDA Report</h1>
        <p style="color:#555">Dataset: <strong>{filename}</strong>
        | Generated by Auto EDA Tool</p>

        <h2>📋 Dataset Overview</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{info['Rows']:,}</div>
                <div class="metric-label">Total Rows</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{info['Columns']}</div>
                <div class="metric-label">Total Columns</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{info['Missing Values']:,}</div>
                <div class="metric-label">Missing Values</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{info['Duplicate Rows']}</div>
                <div class="metric-label">Duplicate Rows</div>
            </div>
        </div>

        <h2>📈 Summary Statistics</h2>
        {stats.to_html(classes="", border=0)}

        <h2>❓ Missing Values</h2>
        {missing.to_html(index=False, classes="", border=0)
         if not missing.empty else
         "<p style='color:green'>✅ No missing values found!</p>"}

        <h2>🚨 Outlier Summary</h2>
        {outliers.to_html(index=False, classes="", border=0)
         if not outliers.empty else
         "<p>No numeric columns for outlier analysis.</p>"}

        <h2>🔥 Correlation Heatmap</h2>
        {corr_html}

        <h2>📉 Distributions</h2>
        <div class="chart-grid">
        {dist_html}
        </div>

        <h2>📊 Categorical Columns</h2>
        <div class="chart-grid">
        {cat_html}
        </div>

        <hr style="margin-top:50px; border-color:#eee">
        <p style="color:#aaa; font-size:12px; text-align:center">
        Generated by Auto EDA Tool | Built with Python, Pandas & Plotly
        </p>
    </body>
    </html>
    """
    return html