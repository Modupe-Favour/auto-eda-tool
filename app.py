import streamlit as st
import pandas as pd
import io
import time
from eda_engine import (
    get_basic_info, get_missing_values, get_summary_stats,
    plot_missing_heatmap, plot_distributions,
    plot_correlation_heatmap, plot_outliers,
    plot_categorical, get_outlier_summary,
    generate_html_report
)
st.write("App is working ✅")
# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Auto EDA Tool",
    page_icon="🗃️",
    layout="wide"
)

# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div style='background:#1B3A5C; padding:30px; border-radius:10px;
            margin-bottom:25px'>
    <h1 style='color:white; margin:0'>🗃️ Automated Data Analysis Tool</h1>
    <p style='color:#C9DCEF; margin:8px 0 0 0; font-size:16px'>
    Upload any CSV file and instantly get a full EDA report —
    distributions, correlations, missing values, and outliers.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("---")
show_raw = st.sidebar.checkbox("Show Raw Data", value=True)
max_cat_cols = st.sidebar.slider("Max Categorical Charts", 2, 10, 4)
max_dist_cols = st.sidebar.slider("Max Distribution Charts", 2, 10, 6)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Sample Datasets")

col_s1, col_s2 = st.sidebar.columns(2)
load_titanic = col_s1.button("Titanic")
load_superstore = col_s2.button("Superstore")

# ── File Upload ──────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "📁 Upload your CSV file",
    type=["csv"],
    help="Upload any CSV file to generate an instant EDA report"
)

# ── Load Sample Data if Requested ────────────────────────────
if load_titanic:
    try:
        df = pd.read_csv("Sample_Data/titanic.csv")
        st.success("✅ Titanic dataset loaded!")
        filename = "titanic"
    except Exception:
        st.error("Could not load Titanic sample. "
                 "Please upload a CSV manually.")
        df = None
        filename = "dataset"
elif load_superstore:
    try:
        df = pd.read_csv("Sample_Data/superstore.csv",
                         encoding="latin1")
        st.success("✅ Superstore dataset loaded!")
        filename = "superstore"
    except Exception:
        st.error("Could not load Superstore sample. "
                 "Please upload a CSV manually.")
        df = None
        filename = "dataset"
elif uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        filename = uploaded_file.name.replace(".csv", "")
        st.success(f"✅ File uploaded: **{uploaded_file.name}**")
    except Exception as e:
        st.error(f"Error reading file: {e}")
        df = None
        filename = "dataset"
else:
    df = None
    filename = "dataset"

# ── Main Analysis ─────────────────────────────────────────────
if df is not None:

    st.markdown("---")

    # ── SECTION 1: Dataset Overview ──
    st.header("📋 Dataset Overview")

    info = get_basic_info(df)
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Rows", f"{info['Rows']:,}")
    c2.metric("Columns", f"{info['Columns']}")
    c3.metric("Numeric Cols", f"{info['Numeric Columns']}")
    c4.metric("Categorical Cols", f"{info['Categorical Columns']}")
    c5.metric("Missing Values", f"{info['Missing Values']:,}")
    c6.metric("Duplicates", f"{info['Duplicate Rows']}")
    c7.metric("Memory (KB)", f"{info['Memory Usage (KB)']}")

    # ── Raw Data Preview ──
    if show_raw:
        st.subheader("🔍 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    # ── SECTION 2: Missing Values ──
    st.header("❓ Missing Values Analysis")

    missing = get_missing_values(df)
    col_m1, col_m2 = st.columns([1, 2])

    with col_m1:
        if missing.empty:
            st.success("✅ No missing values found in this dataset!")
        else:
            st.warning(f"⚠️ Found missing values in "
                       f"{len(missing)} column(s)")
            st.dataframe(missing, use_container_width=True)

    with col_m2:
        if not missing.empty:
            fig = plot_missing_heatmap(df)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── SECTION 3: Summary Statistics ──
    st.header("📈 Summary Statistics")
    stats = get_summary_stats(df)
    if not stats.empty:
        st.dataframe(stats, use_container_width=True)
    else:
        st.info("No numeric columns found for statistics.")

    st.markdown("---")

    # ── SECTION 4: Distributions ──
    st.header("📉 Column Distributions")

    dist_figs = plot_distributions(df)
    if dist_figs:
        shown = dist_figs[:max_dist_cols]
        cols = st.columns(2)
        for i, (col_name, fig) in enumerate(shown):
            with cols[i % 2]:
                st.plotly_chart(fig, use_container_width=True)
        if len(dist_figs) > max_dist_cols:
            st.info(f"Showing {max_dist_cols} of {len(dist_figs)} "
                    f"numeric columns. Increase the slider in the "
                    f"sidebar to see more.")
    else:
        st.info("No numeric columns found for distribution plots.")

    st.markdown("---")

    # ── SECTION 5: Correlation Heatmap ──
    st.header("🔥 Correlation Heatmap")
    corr_fig = plot_correlation_heatmap(df)
    if corr_fig:
        st.plotly_chart(corr_fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for a correlation heatmap.")

    st.markdown("---")

    # ── SECTION 6: Outlier Detection ──
    st.header("🚨 Outlier Detection")

    outlier_summary = get_outlier_summary(df)
    col_o1, col_o2 = st.columns([1, 2])

    with col_o1:
        st.subheader("Outlier Summary")
        if not outlier_summary.empty:
            st.dataframe(outlier_summary, use_container_width=True)
        else:
            st.info("No numeric columns for outlier detection.")

    with col_o2:
        outlier_figs = plot_outliers(df)
        if outlier_figs:
            shown_out = outlier_figs[:4]
            out_cols = st.columns(2)
            for i, (col_name, fig) in enumerate(shown_out):
                with out_cols[i % 2]:
                    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── SECTION 7: Categorical Analysis ──
    st.header("📊 Categorical Column Analysis")
    cat_figs = plot_categorical(df)
    if cat_figs:
        shown_cat = cat_figs[:max_cat_cols]
        cat_cols_display = st.columns(2)
        for i, (col_name, fig) in enumerate(shown_cat):
            with cat_cols_display[i % 2]:
                st.plotly_chart(fig, use_container_width=True)
        if len(cat_figs) > max_cat_cols:
            st.info(f"Showing {max_cat_cols} of {len(cat_figs)} "
                    f"categorical columns. Increase the slider "
                    f"in the sidebar to see more.")
    else:
        st.info("No categorical columns found or all have too "
                "many unique values.")

    st.markdown("---")

    # ── SECTION 8: Download Report ──
    st.header("📥 Download Your Report")

    col_d1, col_d2, col_d3 = st.columns(3)

    with col_d1:
        # HTML Report
        with st.spinner("Generating HTML report..."):
            html_report = generate_html_report(df, filename)
        st.download_button(
            label="📄 Download HTML Report",
            data=html_report,
            file_name=f"{filename}_eda_report.html",
            mime="text/html",
            use_container_width=True
        )
        st.caption("Open in any browser. "
                   "Best for sharing and presenting.")

    with col_d2:
        # CSV Summary Stats
        csv_stats = get_summary_stats(df).to_csv()
        st.download_button(
            label="📊 Download Summary Stats (CSV)",
            data=csv_stats,
            file_name=f"{filename}_summary_stats.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.caption("Summary statistics as a CSV file.")

    with col_d3:
        # Missing Values Report
        if not missing.empty:
            missing_csv = missing.to_csv(index=False)
            st.download_button(
                label="❓ Download Missing Values (CSV)",
                data=missing_csv,
                file_name=f"{filename}_missing_values.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.button("✅ No Missing Values",
                      disabled=True,
                      use_container_width=True)
        st.caption("Missing value counts per column.")

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#aaa; font-size:13px'>"
        "Built with Python, Pandas, Plotly & Streamlit | "
        "Auto EDA Tool by Modupe Favour Adetoki</p>",
        unsafe_allow_html=True
    )

else:
    # ── Empty State ──
    st.markdown("---")
    col_e1, col_e2, col_e3 = st.columns(3)

    with col_e1:
        st.info("**Step 1** \n\n 📁 Upload a CSV file above "
                "or load a sample dataset from the sidebar")
    with col_e2:
        st.info("**Step 2** \n\n 🤖 The app automatically analyses "
                "your data — no coding needed")
    with col_e3:
        st.info("**Step 3** \n\n 📥 Download your full EDA report "
                "as a professional HTML file")

    st.markdown("---")
    st.subheader("✨ What This Tool Analyses")
    f1, f2, f3, f4 = st.columns(4)
    f1.success("📋 Dataset Overview\n\nRows, columns, memory, duplicates")
    f2.success("❓ Missing Values\n\nCounts, percentages, heatmap")
    f3.success("📉 Distributions\n\nHistograms with KDE for every column")
    f4.success("🚨 Outliers\n\nIQR-based detection with boxplots")
    g1, g2, g3, g4 = st.columns(4)
    g1.info("🔥 Correlations\n\nInteractive correlation heatmap")
    g2.info("📊 Categoricals\n\nValue counts for text columns")
    g3.info("📈 Summary Stats\n\nMean, std, min, max, quartiles")
    g4.info("📥 Export\n\nDownload HTML report and CSVs")