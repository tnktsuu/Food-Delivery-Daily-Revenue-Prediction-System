"""
app.py — Main Streamlit Application Entry Point
Food Delivery Revenue Prediction System (FDRPS)

A Python-based web application that applies Multiple Linear Regression (MLR)
to predict total daily revenue of food delivery services.
Version 1.0 | June 2026
"""
import streamlit as st
import pandas as pd
import numpy as np
import os

# Module imports
from data_loader import (
    load_csv, load_sample_data, get_descriptive_stats, process_clean_dataframe,
    rename_aggregated_data, aggregate_transactional_data, REQUIRED_COLUMNS,
    FEATURE_COLUMNS, TARGET_COLUMN, VARIABLE_LABELS,
)
from model import (
    fit_ols_model, get_coefficients_table, get_model_summary,
    get_standardized_coefficients, get_key_contributor,
    compute_residuals, compute_vif, get_normality_test,
)
from simulation import (
    get_variable_ranges, simulate_revenue, compare_scenarios,
    get_sensitivity_analysis,
)
from visualizations import (
    plot_actual_vs_predicted, plot_residual_scatter,
    plot_residual_histogram, plot_coefficient_bar_chart,
    plot_correlation_heatmap, plot_scatter_matrix,
    plot_simulation_comparison, plot_vif_chart,
    plot_contribution_waterfall,
)
from insights import generate_model_insights, generate_recommendations
from exporter import export_report_pdf, export_ols_summary_csv

# ─── Page Configuration ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="FDRPS — Food Delivery Revenue Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Premium Design ──────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global font */
    html, body, [class*="css"], .stMarkdown, .stText, p, label {
        font-family: 'Inter', sans-serif;
        font-size: 14px;
    }
    
    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F4C3F 100%);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(16,185,129,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .main-header h1 {
        font-size: 2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #10B981 0%, #06B6D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.3rem 0 !important;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #94A3B8;
        font-size: 0.95rem;
        margin: 0;
    }
    
    /* KPI Metric Cards */
    .kpi-card {
        background: linear-gradient(145deg, #1E293B, #0F172A);
        border: 1px solid rgba(16, 185, 129, 0.15);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
        height: 150px !important;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(16, 185, 129, 0.4);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94A3B8;
        margin-bottom: 0.3rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #10B981;
        letter-spacing: -0.5px;
    }
    .kpi-value.warning { color: #F59E0B; }
    .kpi-value.danger { color: #EF4444; }
    .kpi-value.info { color: #06B6D4; }
    .kpi-value.date-range-val { font-size: 1.3rem !important; white-space: nowrap; letter-spacing: -0.5px; }
    .kpi-sub {
        font-size: 0.7rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    
    /* Key driver highlight card */
    .driver-card {
        background: linear-gradient(135deg, #064E3B 0%, #0F172A 100%);
        border: 2px solid #10B981;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        position: relative;
        overflow: hidden;
    }
    .driver-card::after {
        content: '';
        position: absolute;
        top: 10px;
        right: 15px;
        font-size: 1.5rem;
        opacity: 0.6;
    }
    .driver-card h3 {
        color: #10B981;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }
    .driver-card .driver-name {
        font-size: 1.3rem;
        font-weight: 700;
        color: #E2E8F0;
    }
    .driver-card .driver-detail {
        color: #94A3B8;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    
    /* Insight cards */
    .insight-card {
        background: linear-gradient(145deg, #1E293B, #0F172A);
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .insight-card.warning { border-left-color: #F59E0B; }
    .insight-card.danger { border-left-color: #EF4444; }
    .insight-card h4 {
        color: #E2E8F0;
        font-size: 0.95rem;
        margin: 0 0 0.3rem 0;
        font-weight: 600;
    }
    .insight-card p {
        color: #94A3B8;
        font-size: 0.85rem;
        margin: 0;
        line-height: 1.5;
    }
    
    /* Recommendation cards */
    .rec-card {
        background: linear-gradient(145deg, #1E293B, #162032);
        border: 1px solid rgba(16, 185, 129, 0.12);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s ease;
    }
    .rec-card:hover { border-color: rgba(16, 185, 129, 0.35); }
    .rec-card .rec-priority {
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #10B981;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .rec-card .rec-priority.high { color: #EF4444; }
    .rec-card .rec-priority.medium { color: #F59E0B; }
    .rec-card h4 {
        color: #E2E8F0;
        font-size: 1rem;
        margin: 0.2rem 0 0.4rem 0;
        font-weight: 600;
    }
    .rec-card p {
        color: #94A3B8;
        font-size: 0.85rem;
        line-height: 1.5;
        margin: 0 0 0.3rem 0;
    }
    .rec-card .rationale {
        font-size: 0.75rem;
        color: #64748B;
        font-style: italic;
    }
    
    /* Simulation delta */
    .sim-delta {
        text-align: center;
        padding: 1rem;
    }
    .sim-delta .delta-value {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .sim-delta .delta-value.positive { color: #10B981; }
    .sim-delta .delta-value.negative { color: #EF4444; }
    .sim-delta .delta-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h2 {
        color: #E2E8F0 !important;
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.5rem !important;
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 1rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Hide default streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    /* Data table */
    .stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────────────

def render_kpi(label, value, sub="", css_class=""):
    """Render a KPI metric card."""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {css_class}">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def render_insight_card(insight):
    """Render an insight card."""
    css = insight.get("css_class", "")
    
    st.markdown(f"""
    <div class="insight-card {css}">
        <h4>{insight['title']}</h4>
        <p>{insight['description']}</p>
    </div>
    """, unsafe_allow_html=True)


def render_rec_card(rec):
    """Render a recommendation card."""
    priority_css = "high" if "HIGH" in rec["priority"] else ("medium" if "MEDIUM" in rec["priority"] else "")
    st.markdown(f"""
    <div class="rec-card">
        <div class="rec-priority {priority_css}">{rec['priority']}</div>
        <h4>{rec['title']}</h4>
        <p>{rec['description']}</p>
        <div class="rationale">{rec['rationale']}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── MAIN APPLICATION ────────────────────────────────────────────────────────

def main():
    # ── Sidebar Configuration ──
    with st.sidebar:
        st.markdown("## Configuration")
        st.divider()

        # Data source
        st.markdown("### Data Source")
        data_source = st.radio(
            "Select data source",
            [" Use Sample Dataset", " Upload CSV File"],
            label_visibility="collapsed",
        )

        df = None
        raw_df = None
        errors = []
        warnings = []

        if data_source == " Upload CSV File":
            uploaded_file = st.file_uploader(
                "Upload your CSV file",
                type=["csv"],
                help="CSV file with required columns: date, total_orders, delivery_success_rate, "
                     "cancellation_rate, avg_delivery_time_min, avg_delivery_distance_km, "
                     "avg_partner_rating, avg_order_value_php, total_daily_revenue_php",
            )
            if uploaded_file is not None:
                # Clear mapping state if a new file is uploaded
                if st.session_state.get("last_uploaded_name") != uploaded_file.name:
                    if "mapped_df" in st.session_state:
                        del st.session_state["mapped_df"]
                    st.session_state["last_uploaded_name"] = uploaded_file.name
                    
                df, raw_df, errors, warnings = load_csv(uploaded_file)
        else:
            df, raw_df, errors, warnings = load_sample_data()

        st.divider()

        # Model parameters
        st.markdown("### Model Parameters")
        random_seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=99999,
            value=42,
            help="Set a reproducible random seed for train/test split.",
        )

        test_size = st.slider(
            "Test Split Ratio",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.05,
            help="Proportion of data held out for testing (default: 20%).",
        )

        st.divider()
        st.markdown(
            "<div style='text-align: center; color: #64748B; font-size: 0.7rem; margin-top: 1rem;'>"
            "FDRPS v1.0 · June 2026<br>OLS Multiple Linear Regression"
            "</div>",
            unsafe_allow_html=True,
        )

    # ── Error/Warning Display & Data Mapping UI ──
    if df is None and raw_df is not None:
        if "mapped_df" in st.session_state:
            df = st.session_state["mapped_df"]
            warnings.extend(st.session_state.get("missing_warnings", []))
        else:
            st.warning(" The uploaded CSV does not match the required schema. Please map your columns below.")
            
            st.markdown("###  Data Mapping & Aggregation")
            st.markdown("Select whether your data is already aggregated by day, or if it is raw transactional data.")
            
            data_type = st.radio("Data Type", ["Aggregated (Daily)", "Transactional (Raw Orders)"])
            
            col_options = ["None"] + list(raw_df.columns)
            mapping = {}
            
            st.markdown("#### Map Required Variables")
            if data_type == "Aggregated (Daily)":
                cols = st.columns(3)
                for i, req_col in enumerate(REQUIRED_COLUMNS):
                    with cols[i % 3]:
                        guess_idx = 0
                        for j, opt in enumerate(col_options):
                            if opt != "None" and (opt in req_col or req_col in opt):
                                guess_idx = j
                                break
                        mapping[req_col] = st.selectbox(f"Map to: {req_col}", options=col_options, index=guess_idx, key=f"map_{req_col}")
            else:
                trans_cols = [
                    ("date", "Date"),
                    ("order_status", "Order Status (for Success/Cancel rates)"),
                    ("avg_delivery_time_min", "Delivery Time"),
                    ("avg_delivery_distance_km", "Delivery Distance"),
                    ("avg_partner_rating", "Partner Rating"),
                    ("avg_order_value_php", "Order Value (for total revenue)"),
                ]
                cols = st.columns(3)
                for i, (sys_col, label) in enumerate(trans_cols):
                    with cols[i % 3]:
                        guess_idx = 0
                        for j, opt in enumerate(col_options):
                            if opt != "None" and (opt in sys_col or sys_col in opt or opt in label.lower() or label.lower() in opt):
                                guess_idx = j
                                break
                        mapping[sys_col] = st.selectbox(label, options=col_options, index=guess_idx, key=f"map_{sys_col}")
                
                st.markdown("#### Transactional Status Values")
                st.markdown("Specify the text values in your status column that represent successful and cancelled orders.")
                c1, c2 = st.columns(2)
                with c1:
                    success_val = st.text_input("Success Status Value (e.g. 'Delivered')", "Delivered")
                with c2:
                    cancel_val = st.text_input("Cancelled Status Value (e.g. 'Cancelled')", "Cancelled")
                    
            if st.button("Process Mapped Data", type="primary"):
                with st.spinner("Processing data..."):
                    if data_type == "Aggregated (Daily)":
                        mapped_df = rename_aggregated_data(raw_df, mapping)
                    else:
                        mapped_df = aggregate_transactional_data(raw_df, mapping, success_val, cancel_val)
                        
                    mapped_clean_df, schema_errors, missing_warnings = process_clean_dataframe(mapped_df)
                    
                    if schema_errors:
                        st.error("Still missing required columns after mapping. Please ensure all columns are mapped or default values will fail.")
                        for err in schema_errors:
                            st.error(err)
                        st.stop()
                    else:
                        st.session_state["mapped_df"] = mapped_clean_df
                        st.session_state["missing_warnings"] = missing_warnings
                        st.rerun()
            else:
                st.stop()
            
    elif errors:
        for err in errors:
            st.error(err)
        st.stop()

    if df is None:
        st.info(" Upload a CSV file or select the sample dataset from the sidebar to get started.")
        st.stop()

    if warnings:
        with st.expander(" Data Validation Warnings", expanded=False):
            for warn in warnings:
                st.warning(warn)

    # ── Fit Model ──
    # Fitting without spinner to prevent DOM shifts that reset active tabs
    model_data = fit_ols_model(df, TARGET_COLUMN, FEATURE_COLUMNS, test_size, random_seed)
    results = model_data["results"]
    coef_table = get_coefficients_table(results)
    model_summ = get_model_summary(results, model_data)
    std_coefs = get_standardized_coefficients(df, results, FEATURE_COLUMNS)
    key_var, key_val = get_key_contributor(std_coefs)
    residual_df = compute_residuals(results, model_data)
    vif_df = compute_vif(df, FEATURE_COLUMNS)
    normality_results = get_normality_test(results)
    var_ranges = get_variable_ranges(df, FEATURE_COLUMNS)

    # Generate insights and recommendations
    insights_list = generate_model_insights(
        model_summ, coef_table, std_coefs, vif_df, normality_results, VARIABLE_LABELS
    )
    rec_list = generate_recommendations(
        coef_table, std_coefs, get_descriptive_stats(df), model_summ, VARIABLE_LABELS
    )

    # ── Main Navigation Tabs ──
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        " Data Overview",
        " Model Results",
        " Visualizations",
        " Simulation",
        " Insights & Recommendations",
        " Export",
    ])

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 1: DATA OVERVIEW
    # ═══════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("""
        <div class="main-header">
            <h1> Food Delivery Revenue Prediction System</h1>
            <p>MLR-powered revenue forecasting, simulation, and operational insights — Version 1.0</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("###  Dataset Overview")

        # Quick stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_kpi("Total Records", f"{len(df):,}", "daily observations")
        with col2:
            if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
                date_range = f"{df['date'].min().strftime('%m/%d/%y')} - {df['date'].max().strftime('%m/%d/%y')}"
            else:
                date_range = "N/A"
            render_kpi("Date Range", date_range, "coverage period", "info date-range-val")
        with col3:
            render_kpi(
                "Avg Daily Revenue",
                f"₱{df[TARGET_COLUMN].mean():,.0f}",
                f"σ = ₱{df[TARGET_COLUMN].std():,.0f}",
            )
        with col4:
            render_kpi(
                "Revenue Range",
                f"₱{df[TARGET_COLUMN].min():,.0f} – ₱{df[TARGET_COLUMN].max():,.0f}",
                "min – max",
                "info",
            )

        st.markdown("")

        # Data preview Headings
        head_left, head_right = st.columns(2)
        with head_left:
            st.markdown("<h4 style='margin-top: 0px; margin-bottom: 0px;'>Data Preview (First 10 Rows)</h4>", unsafe_allow_html=True)
        with head_right:
            st.markdown("<h4 style='margin-top: 0px; margin-bottom: 0px;'>Descriptive Statistics</h4>", unsafe_allow_html=True)

        # Data preview Tables
        col_left, col_right = st.columns(2)
        with col_left:
            display_df = df.head(10).copy()
            if "date" in display_df.columns and pd.api.types.is_datetime64_any_dtype(display_df["date"]):
                display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(display_df, use_container_width=True, height=390)

        with col_right:
            desc_stats = get_descriptive_stats(df)
            st.dataframe(desc_stats, use_container_width=True, height=390)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 2: MODEL RESULTS
    # ═══════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("###  OLS Regression Results")

        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            r2_class = "" if model_summ["R²"] >= 0.70 else ("warning" if model_summ["R²"] >= 0.50 else "danger")
            render_kpi("R²", f"{model_summ['R²']:.4f}", "Coefficient of Determination", r2_class)
        with c2:
            render_kpi("Adjusted R²", f"{model_summ['Adjusted R²']:.4f}", "Penalized for predictors", "info")
        with c3:
            render_kpi("R² (Test)", f"{model_summ['R² (Test Set)']:.4f}", "Out-of-sample", "info")
        with c4:
            render_kpi("F-Statistic", f"{model_summ['F-Statistic']:.2f}", f"p = {model_summ['F p-value']:.2e}")
        with c5:
            render_kpi("Durbin-Watson", f"{model_summ['Durbin-Watson']:.3f}", "Autocorrelation test", "info")

        st.markdown("")

        # Key contributor card
        key_label = VARIABLE_LABELS.get(key_var, key_var)
        direction = "positively" if key_val > 0 else "negatively"
        st.markdown(f"""
        <div class="driver-card">
            <h3> Primary Revenue Driver</h3>
            <div class="driver-name">{key_label}</div>
            <div class="driver-detail">
                Standardized β = {key_val:.4f} · This variable {direction} impacts revenue more than any other predictor.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # Coefficients table
        col_coef, col_vif = st.columns([3, 2])

        with col_coef:
            st.markdown("####  Regression Coefficients")

            styled_coef = coef_table.copy()
            styled_coef["Coefficient"] = styled_coef["Coefficient"].map(lambda x: f"{x:+.4f}")
            styled_coef["Std Error"] = styled_coef["Std Error"].map(lambda x: f"{x:.4f}")
            styled_coef["t-Statistic"] = styled_coef["t-Statistic"].map(lambda x: f"{x:.4f}")
            styled_coef["p-Value"] = styled_coef["p-Value"].map(lambda x: f"{x:.4f}" if x >= 0.0001 else f"{x:.2e}")
            styled_coef["CI Lower (95%)"] = styled_coef["CI Lower (95%)"].map(lambda x: f"{x:.2f}")
            styled_coef["CI Upper (95%)"] = styled_coef["CI Upper (95%)"].map(lambda x: f"{x:.2f}")

            # Map variable names to labels
            styled_coef["Variable"] = styled_coef["Variable"].map(
                lambda v: VARIABLE_LABELS.get(v, v) if v != "Intercept (β₀)" else v
            )

            st.dataframe(styled_coef, use_container_width=True, hide_index=True, height=350)

        with col_vif:
            st.markdown("####  VIF — Multicollinearity Check")
            vif_display = vif_df.copy()
            vif_display["Variable"] = vif_display["Variable"].map(
                lambda v: VARIABLE_LABELS.get(v, v)
            )
            st.dataframe(vif_display, use_container_width=True, hide_index=True, height=350)

        # Model info
        st.markdown("")
        with st.expander(" Additional Model Information"):
            info_cols = st.columns(3)
            with info_cols[0]:
                st.markdown(f"**Random Seed:** `{model_summ['Random Seed']}`")
                st.markdown(f"**Test Split:** `{model_summ['Test Split Ratio']:.0%}`")
            with info_cols[1]:
                st.markdown(f"**AIC:** `{model_summ['AIC']:.2f}`")
                st.markdown(f"**BIC:** `{model_summ['BIC']:.2f}`")
            with info_cols[2]:
                st.markdown(f"**Training Samples:** `{model_summ['N (Training)']}`")
                st.markdown(f"**Test Samples:** `{model_summ['N (Test)']}`")

            st.divider()
            st.markdown("**Residual Normality Tests:**")
            norm_cols = st.columns(4)
            with norm_cols[0]:
                st.metric("Jarque-Bera", f"{normality_results['Jarque-Bera Statistic']:.3f}")
            with norm_cols[1]:
                st.metric("JB p-value", f"{normality_results['Jarque-Bera p-value']:.4f}")
            with norm_cols[2]:
                st.metric("Skewness", f"{normality_results['Skewness']:.3f}")
            with norm_cols[3]:
                st.metric("Kurtosis", f"{normality_results['Kurtosis']:.3f}")

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 3: VISUALIZATIONS
    # ═══════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("###  Data Visualizations")

        # Actual vs Predicted
        dates = df["date"] if "date" in df.columns else None
        fig_avp = plot_actual_vs_predicted(residual_df, dates)
        st.plotly_chart(fig_avp, use_container_width=True)
        
        with st.expander(" View Raw Daily Predictions Data"):
            display_residuals = residual_df.copy()
            if dates is not None:
                display_residuals.insert(0, "Date", dates.dt.strftime("%Y-%m-%d").values)
            display_residuals["Actual Revenue"] = display_residuals["Actual"].map(lambda x: f"₱{x:,.2f}")
            display_residuals["Predicted Revenue"] = display_residuals["Predicted"].map(lambda x: f"₱{x:,.2f}")
            display_residuals["Difference (Residual)"] = display_residuals["Residual"].map(lambda x: f"₱{x:+,.2f}")
            st.dataframe(
                display_residuals[["Date", "Actual Revenue", "Predicted Revenue", "Difference (Residual)"]] if dates is not None else display_residuals[["Actual Revenue", "Predicted Revenue", "Difference (Residual)"]],
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # Residual plots
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            fig_rs = plot_residual_scatter(residual_df)
            st.plotly_chart(fig_rs, use_container_width=True)
        with col_r2:
            fig_rh = plot_residual_histogram(residual_df)
            st.plotly_chart(fig_rh, use_container_width=True)

        st.divider()

        # Coefficient importance and VIF
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_cb = plot_coefficient_bar_chart(std_coefs, VARIABLE_LABELS)
            st.plotly_chart(fig_cb, use_container_width=True)
        with col_c2:
            fig_vif = plot_vif_chart(vif_df, VARIABLE_LABELS)
            st.plotly_chart(fig_vif, use_container_width=True)

        st.divider()

        # Correlation Heatmap
        st.markdown("####  Correlation Heatmap")
        corr_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        fig_hm = plot_correlation_heatmap(df, corr_cols)
        st.plotly_chart(fig_hm, use_container_width=True)

        st.divider()

        # Scatter Plots
        st.markdown("####  Bivariate Scatter Plots (Each X vs Revenue)")
        scatter_figs = plot_scatter_matrix(df, FEATURE_COLUMNS, TARGET_COLUMN, VARIABLE_LABELS)

        # Display in rows of 3
        for i in range(0, len(scatter_figs), 3):
            cols = st.columns(min(3, len(scatter_figs) - i))
            for j, col in enumerate(cols):
                if i + j < len(scatter_figs):
                    with col:
                        st.plotly_chart(scatter_figs[i + j], use_container_width=True)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 4: SIMULATION
    # ═══════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("###  Revenue Simulation Engine")
        st.markdown(
            "_Adjust the operational variables below to simulate projected revenue. "
            "Select your baseline scenario to compare against._"
        )

        st.markdown("")

        # Get coefficients for simulation
        raw_coefs = results.params.drop("const", errors="ignore")
        intercept = results.params.get("const", 0)

        # Baseline Configuration
        st.markdown("####  Baseline Configuration")
        baseline_mode = st.radio(
            "Select Baseline Scenario",
            ["Dataset Mean", "Specific Date", "Custom Revenue Input"],
            horizontal=True
        )

        baseline_vals = {col: float(var_ranges[col]["mean"]) for col in FEATURE_COLUMNS}
        custom_baseline_revenue = None

        if baseline_mode == "Specific Date":
            if "date" in df.columns:
                date_options = df["date"].dt.strftime("%Y-%m-%d").tolist() if pd.api.types.is_datetime64_any_dtype(df["date"]) else df["date"].astype(str).tolist()
                selected_date = st.selectbox("Select Date for Baseline", date_options)
                
                if pd.api.types.is_datetime64_any_dtype(df["date"]):
                    row = df[df["date"].dt.strftime("%Y-%m-%d") == selected_date].iloc[0]
                else:
                    row = df[df["date"].astype(str) == selected_date].iloc[0]
                    
                baseline_vals = {col: float(row[col]) for col in FEATURE_COLUMNS}
                custom_baseline_revenue = float(row[TARGET_COLUMN])
            else:
                st.warning("Date column not available in the dataset. Defaulting to Dataset Mean.")
        elif baseline_mode == "Custom Revenue Input":
            custom_baseline_revenue = st.number_input(
                "Enter Custom Baseline Revenue (₱)",
                min_value=0.0,
                value=float(df[TARGET_COLUMN].mean()),
                step=1000.0
            )

        st.divider()
        st.markdown("#### ️ Simulate Adjustments")

        # Slider configuration
        slider_configs = {
            "total_orders": {"label": " Total Daily Orders", "step": 1.0, "format": "%.0f"},
            "delivery_success_rate": {"label": " Delivery Success Rate", "step": 0.01, "format": "%.2f"},
            "cancellation_rate": {"label": " Cancellation Rate", "step": 0.01, "format": "%.2f"},
            "avg_delivery_time_min": {"label": "️ Avg Delivery Time (min)", "step": 0.5, "format": "%.1f"},
            "avg_delivery_distance_km": {"label": " Avg Delivery Distance (km)", "step": 0.1, "format": "%.1f"},
            "avg_partner_rating": {"label": " Avg Partner Rating", "step": 0.1, "format": "%.1f"},
            "avg_order_value_php": {"label": " Avg Order Value (₱)", "step": 1.0, "format": "%.0f"},
        }

        # Simulation inputs
        sim_values = {}
        col_s1, col_s2 = st.columns(2)

        for i, col_name in enumerate(FEATURE_COLUMNS):
            config = slider_configs[col_name]
            ranges = var_ranges[col_name]

            # Set simulation bounds strictly to the dataset's historical min and max
            min_val = float(ranges["min"])
            max_val = float(ranges["max"])

            # Safety fallback for zero-variance data (to prevent Streamlit slider crash)
            if min_val >= max_val:
                max_val = min_val + 1.0
                
            # Ensure logical absolute minimums
            if min_val < 0:
                min_val = 0.0

            # Special constraints
            if col_name in ["delivery_success_rate", "cancellation_rate"]:
                min_val = 0.0
                max_val = 1.0
            elif col_name == "avg_partner_rating":
                min_val = 1.0
                max_val = 5.0

            target_col = col_s1 if i < 4 else col_s2
            with target_col:
                sim_values[col_name] = st.slider(
                    config["label"],
                    min_value=min_val,
                    max_value=max_val,
                    value=float(baseline_vals[col_name]),
                    step=config["step"],
                    format=config["format"],
                    key=f"sim_{col_name}",
                )

        st.divider()

        # Compute simulation results
        comparison = compare_scenarios(
            baseline_vals, sim_values, raw_coefs, intercept, FEATURE_COLUMNS, custom_baseline_revenue
        )

        # Display results
        res_cols = st.columns(3)
        with res_cols[0]:
            if baseline_mode == "Specific Date" and "date" in df.columns:
                baseline_desc = f"Actual for {selected_date}"
            elif baseline_mode == "Custom Revenue Input":
                baseline_desc = "User-defined custom"
            else:
                baseline_desc = "Dataset mean values"

            render_kpi(
                "Baseline Revenue",
                f"₱{comparison['baseline_revenue']:,.2f}",
                baseline_desc,
                "info",
            )
        with res_cols[1]:
            delta_css = "" if comparison["delta"] >= 0 else "danger"
            render_kpi(
                "Simulated Revenue",
                f"₱{comparison['simulated_revenue']:,.2f}",
                "Your adjusted values",
                delta_css,
            )
        with res_cols[2]:
            delta_sign = "+" if comparison["delta"] >= 0 else ""
            delta_icon = "▲" if comparison["delta"] >= 0 else "▼"
            delta_css_class = "positive" if comparison["delta"] >= 0 else "negative"
            st.markdown(f"""
            <div class="sim-delta">
                <div class="delta-label">Revenue Change</div>
                <div class="delta-value {delta_css_class}">
                    {delta_icon} {delta_sign}₱{comparison['delta']:,.2f}
                </div>
                <div class="delta-label">({comparison['pct_change']:+.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # Charts
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig_sim = plot_simulation_comparison(
                comparison["baseline_revenue"],
                comparison["simulated_revenue"],
            )
            st.plotly_chart(fig_sim, use_container_width=True)

        with chart_col2:
            if any(c["revenue_impact"] != 0 for c in comparison["contributions"].values()):
                fig_wf = plot_contribution_waterfall(comparison["contributions"], VARIABLE_LABELS)
                st.plotly_chart(fig_wf, use_container_width=True)
            else:
                st.info("Adjust the sliders above to see per-variable revenue impact.")

        # Sensitivity analysis
        with st.expander(" Sensitivity Analysis (±10% Variation)"):
            sens_df = get_sensitivity_analysis(
                raw_coefs, intercept, baseline_vals, FEATURE_COLUMNS, 10.0
            )
            sens_display = sens_df.copy()
            sens_display["Variable"] = sens_display["Variable"].map(
                lambda v: VARIABLE_LABELS.get(v, v)
            )
            for col in ["-10% Revenue", "Baseline Revenue", "+10% Revenue", "Sensitivity (Revenue Range)"]:
                if col in sens_display.columns:
                    sens_display[col] = sens_display[col].map(lambda x: f"₱{x:,.2f}")
            if "Sensitivity (%)" in sens_display.columns:
                sens_display["Sensitivity (%)"] = sens_display["Sensitivity (%)"].map(lambda x: f"{x:.2f}%")
            st.dataframe(sens_display, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 5: INSIGHTS & RECOMMENDATIONS
    # ═══════════════════════════════════════════════════════════════════════
    with tab5:
        col_ins, col_rec = st.columns(2)

        with col_ins:
            st.markdown("###  Key Insights")
            st.markdown("_Auto-generated from model results and data patterns._")
            st.markdown("")
            for insight in insights_list:
                render_insight_card(insight)

        with col_rec:
            st.markdown("###  Recommendations")
            st.markdown("_Actionable strategies to improve revenue._")
            st.markdown("")
            for rec in rec_list:
                render_rec_card(rec)

    # ═══════════════════════════════════════════════════════════════════════
    # TAB 6: EXPORT
    # ═══════════════════════════════════════════════════════════════════════
    with tab6:
        st.markdown("###  Export Reports")
        st.markdown("_Download OLS results, insights, and recommendations._")

        st.markdown("")

        exp_col1, exp_col2 = st.columns(2)

        with exp_col1:
            st.markdown("####  PDF Report")
            st.markdown("Comprehensive report including model summary, coefficients, insights, and recommendations.")
            try:
                pdf_bytes = export_report_pdf(
                    model_summ, coef_table, std_coefs, vif_df,
                    insights_list, rec_list, normality_results, VARIABLE_LABELS,
                )
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"FDRPS_Report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error generating PDF: {str(e)}")

        with exp_col2:
            st.markdown("####  CSV Export")
            st.markdown("Raw OLS summary data including coefficients, standardized betas, and VIF values.")
            try:
                csv_bytes = export_ols_summary_csv(
                    coef_table, model_summ, std_coefs, vif_df,
                )
                st.download_button(
                    label="⬇️ Download CSV Data",
                    data=csv_bytes,
                    file_name=f"FDRPS_OLS_Summary_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error generating CSV: {str(e)}")

        st.divider()

        # Raw OLS summary from statsmodels
        with st.expander(" Full OLS Regression Summary (statsmodels output)"):
            st.text(str(results.summary()))


# ─── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
