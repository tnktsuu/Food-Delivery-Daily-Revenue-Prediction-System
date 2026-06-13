"""
visualizations.py — Interactive Chart Generation
Food Delivery Revenue Prediction System (FDRPS)

All charts built with Plotly for interactivity, with a consistent
dark theme and emerald/teal accent palette.
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

# ─── Color Palette ───────────────────────────────────────────────────────────
COLORS = {
    "primary": "#10B981",       # Emerald
    "secondary": "#06B6D4",     # Cyan
    "accent": "#8B5CF6",        # Violet
    "warning": "#F59E0B",       # Amber
    "danger": "#EF4444",        # Red
    "info": "#3B82F6",          # Blue
    "surface": "#1E293B",       # Dark slate
    "background": "#0F172A",    # Darker slate
    "text": "#E2E8F0",          # Light gray
    "muted": "#94A3B8",         # Muted gray
    "grid": "#334155",          # Grid lines
    "positive": "#10B981",
    "negative": "#EF4444",
}

CHART_PALETTE = [
    "#10B981", "#06B6D4", "#8B5CF6", "#F59E0B",
    "#EF4444", "#3B82F6", "#EC4899", "#14B8A6",
]


def _apply_dark_layout(fig, title="", height=500):
    """Apply consistent dark theme to a Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=18, color=COLORS["text"], family="Inter, sans-serif"),
            x=0.0,
            xanchor="left",
        ),
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["surface"],
        font=dict(color=COLORS["text"], size=13, family="Inter, sans-serif"),
        height=height,
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(
            bgcolor="rgba(30, 41, 59, 0.8)",
            bordercolor=COLORS["grid"],
            borderwidth=1,
            font=dict(size=12),
        ),
        xaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["grid"],
            showgrid=True,
            gridwidth=1,
        ),
        yaxis=dict(
            gridcolor=COLORS["grid"],
            zerolinecolor=COLORS["grid"],
            showgrid=True,
            gridwidth=1,
        ),
        hoverlabel=dict(
            bgcolor=COLORS["surface"],
            font_size=13,
            font_family="Inter, sans-serif",
        ),
    )
    return fig


def plot_actual_vs_predicted(residual_df: pd.DataFrame, dates: pd.Series = None) -> go.Figure:
    """
    Dual-line chart overlaying actual Y and predicted Ŷ over time.
    PRD §8.1: Actual vs Predicted Daily Revenue
    """
    fig = go.Figure()

    x_axis = dates if dates is not None else list(range(len(residual_df)))
    x_label = "Date" if dates is not None else "Observation Index"

    fig.add_trace(go.Scatter(
        x=x_axis,
        y=residual_df["Actual"],
        mode="lines+markers",
        name="Actual Revenue (Y)",
        line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=5, color=COLORS["primary"]),
        hovertemplate="<b>Actual</b>: ₱%{y:,.2f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=x_axis,
        y=residual_df["Predicted"],
        mode="lines+markers",
        name="Predicted Revenue (Ŷ)",
        line=dict(color=COLORS["secondary"], width=2.5, dash="dot"),
        marker=dict(size=5, color=COLORS["secondary"], symbol="diamond"),
        hovertemplate="<b>Predicted</b>: ₱%{y:,.2f}<extra></extra>",
    ))

    fig = _apply_dark_layout(fig, "Actual vs Predicted Daily Revenue", height=450)
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text="Revenue (₱)")

    return fig


def plot_residual_scatter(residual_df: pd.DataFrame) -> go.Figure:
    """
    Scatter plot of residuals vs predicted values.
    PRD §8.1: Residual Plot — assess homoscedasticity.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=residual_df["Predicted"],
        y=residual_df["Residual"],
        mode="markers",
        name="Residuals",
        marker=dict(
            color=COLORS["accent"],
            size=8,
            opacity=0.7,
            line=dict(width=1, color=COLORS["text"]),
        ),
        hovertemplate=(
            "<b>Predicted</b>: ₱%{x:,.2f}<br>"
            "<b>Residual</b>: ₱%{y:,.2f}<extra></extra>"
        ),
    ))

    # Zero line
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color=COLORS["warning"],
        line_width=2,
        annotation_text="Zero Line",
        annotation_font_color=COLORS["warning"],
    )

    fig = _apply_dark_layout(fig, "Residual Plot (Residuals vs Predicted Values)", height=450)
    fig.update_xaxes(title_text="Predicted Revenue (Ŷ)")
    fig.update_yaxes(title_text="Residual (Y − Ŷ)")

    return fig


def plot_residual_histogram(residual_df: pd.DataFrame) -> go.Figure:
    """
    Histogram of residuals with normal curve overlay.
    PRD §8.1: Residual Distribution Histogram.
    """
    residuals = residual_df["Residual"]

    fig = go.Figure()

    # Histogram
    fig.add_trace(go.Histogram(
        x=residuals,
        nbinsx=20,
        name="Residuals",
        marker_color=COLORS["primary"],
        opacity=0.75,
        histnorm="probability density",
        hovertemplate="<b>Range</b>: %{x}<br><b>Density</b>: %{y:.4f}<extra></extra>",
    ))

    # Normal curve overlay
    x_range = np.linspace(residuals.min(), residuals.max(), 100)
    mu, sigma = residuals.mean(), residuals.std()
    normal_curve = scipy_stats.norm.pdf(x_range, mu, sigma)

    fig.add_trace(go.Scatter(
        x=x_range,
        y=normal_curve,
        mode="lines",
        name=f"Normal Curve (μ={mu:.0f}, σ={sigma:.0f})",
        line=dict(color=COLORS["warning"], width=3),
    ))

    fig = _apply_dark_layout(fig, "Residual Distribution with Normal Curve Overlay", height=450)
    fig.update_xaxes(title_text="Residual Value (₱)")
    fig.update_yaxes(title_text="Density")

    return fig


def plot_coefficient_bar_chart(std_coefs_df: pd.DataFrame, labels: dict = None) -> go.Figure:
    """
    Horizontal bar chart of absolute standardized coefficients, sorted.
    The key driver is highlighted with a distinct color.
    PRD §8.1: Standardized Coefficient Bar Chart.
    """
    df = std_coefs_df.sort_values("Absolute Value", ascending=True).copy()

    # Apply labels
    if labels:
        df["Display Name"] = df["Variable"].map(lambda v: labels.get(v, v))
    else:
        df["Display Name"] = df["Variable"]

    # Color: highlight the top contributor
    max_idx = df["Absolute Value"].idxmax()
    colors = [
        COLORS["warning"] if i == max_idx else COLORS["primary"]
        for i in df.index
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df["Display Name"],
        x=df["Absolute Value"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.4f}" for v in df["Absolute Value"]],
        textposition="outside",
        textfont=dict(size=12, color=COLORS["text"]),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Standardized |β|: %{x:.4f}<extra></extra>"
        ),
    ))

    fig = _apply_dark_layout(fig, "Standardized Coefficient Importance (|β|)", height=max(350, len(df) * 55))
    fig.update_xaxes(title_text="Absolute Standardized Coefficient")
    fig.update_yaxes(title_text="")
    fig.update_layout(showlegend=False)

    return fig


def plot_correlation_heatmap(df: pd.DataFrame, columns: list = None) -> go.Figure:
    """
    Pairwise Pearson correlation matrix heatmap with annotations.
    PRD §8.1: Correlation Heatmap.
    """
    if columns:
        corr = df[columns].corr()
    else:
        corr = df.select_dtypes(include=[np.number]).corr()

    # Shorter labels for display
    labels = [col.replace("_", " ").title()[:20] for col in corr.columns]

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale=[
            [0.0, "#EF4444"],
            [0.25, "#F59E0B"],
            [0.5, "#1E293B"],
            [0.75, "#06B6D4"],
            [1.0, "#10B981"],
        ],
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=11, color=COLORS["text"]),
        hovertemplate=(
            "<b>%{x}</b> vs <b>%{y}</b><br>"
            "Correlation: %{z:.3f}<extra></extra>"
        ),
        colorbar=dict(
            title="r",
            tickfont=dict(color=COLORS["text"]),
            title_font=dict(color=COLORS["text"]),
        ),
    ))

    fig = _apply_dark_layout(fig, "Pearson Correlation Heatmap", height=550)
    fig.update_xaxes(tickangle=45)

    return fig


def plot_scatter_matrix(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    labels: dict = None,
) -> list:
    """
    Generate individual scatter plots of each Xᵢ vs Y.
    PRD §8.1: Scatter Plots — bivariate plots.
    
    Returns a list of Plotly figures (one per feature).
    """
    figures = []

    for i, col in enumerate(feature_cols):
        color = CHART_PALETTE[i % len(CHART_PALETTE)]
        display_name = labels.get(col, col) if labels else col

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=df[col],
            y=df[target_col],
            mode="markers",
            marker=dict(
                color=color,
                size=8,
                opacity=0.7,
                line=dict(width=1, color="rgba(255,255,255,0.3)"),
            ),
            hovertemplate=(
                f"<b>{display_name}</b>: %{{x:.2f}}<br>"
                f"<b>Revenue</b>: ₱%{{y:,.2f}}<extra></extra>"
            ),
        ))

        # Add trendline
        if len(df) > 2:
            try:
                # Drop NaNs/Infs just in case to prevent SVD convergence errors
                valid_mask = ~(df[col].isna() | df[target_col].isna() | np.isinf(df[col]) | np.isinf(df[target_col]))
                x_valid = df.loc[valid_mask, col]
                y_valid = df.loc[valid_mask, target_col]
                
                # Check for sufficient variance to fit a line
                if len(x_valid) > 2 and x_valid.nunique() > 1:
                    z = np.polyfit(x_valid, y_valid, 1)
                    p = np.poly1d(z)
                    x_range = np.linspace(x_valid.min(), x_valid.max(), 100)
                    fig.add_trace(go.Scatter(
                        x=x_range,
                        y=p(x_range),
                        mode="lines",
                        name="Trend",
                        line=dict(color=COLORS["warning"], width=2, dash="dash"),
                        hoverinfo="skip",
                    ))
            except Exception:
                pass  # Skip trendline if it fails

        fig = _apply_dark_layout(fig, f"{display_name} vs Revenue", height=380)
        fig.update_xaxes(title_text=display_name)
        fig.update_yaxes(title_text="Revenue (₱)")
        fig.update_layout(showlegend=False)

        figures.append(fig)

    return figures


def plot_simulation_comparison(
    baseline_revenue: float,
    simulated_revenue: float,
) -> go.Figure:
    """
    Side-by-side comparison of baseline vs simulated revenue.
    """
    delta = simulated_revenue - baseline_revenue
    pct = (delta / baseline_revenue * 100) if baseline_revenue != 0 else 0
    delta_color = COLORS["positive"] if delta >= 0 else COLORS["negative"]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=["Baseline (Mean)", "Simulated"],
        y=[baseline_revenue, simulated_revenue],
        marker_color=[COLORS["muted"], delta_color],
        text=[f"₱{baseline_revenue:,.2f}", f"₱{simulated_revenue:,.2f}"],
        textposition="outside",
        textfont=dict(size=14, color=COLORS["text"]),
        hovertemplate="<b>%{x}</b><br>Revenue: ₱%{y:,.2f}<extra></extra>",
    ))

    fig = _apply_dark_layout(
        fig,
        f"Revenue Comparison — {'▲' if delta >= 0 else '▼'} ₱{abs(delta):,.2f} ({pct:+.1f}%)",
        height=400,
    )
    fig.update_yaxes(title_text="Projected Revenue (₱)")
    fig.update_layout(showlegend=False)

    return fig


def plot_vif_chart(vif_df: pd.DataFrame, labels: dict = None) -> go.Figure:
    """
    Bar chart of VIF values with threshold line at 10.
    """
    df = vif_df.copy()
    if labels:
        df["Display Name"] = df["Variable"].map(lambda v: labels.get(v, v))
    else:
        df["Display Name"] = df["Variable"]

    colors = [
        COLORS["danger"] if v > 10 else (COLORS["warning"] if v > 5 else COLORS["primary"])
        for v in df["VIF"]
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["Display Name"],
        y=df["VIF"],
        marker_color=colors,
        text=[f"{v:.1f}" for v in df["VIF"]],
        textposition="outside",
        textfont=dict(size=12, color=COLORS["text"]),
        hovertemplate="<b>%{x}</b><br>VIF: %{y:.2f}<extra></extra>",
    ))

    # Threshold line
    fig.add_hline(
        y=10,
        line_dash="dash",
        line_color=COLORS["danger"],
        line_width=2,
        annotation_text="VIF = 10 (Threshold)",
        annotation_font_color=COLORS["danger"],
    )

    fig.add_hline(
        y=5,
        line_dash="dot",
        line_color=COLORS["warning"],
        line_width=1,
        annotation_text="VIF = 5 (Caution)",
        annotation_font_color=COLORS["warning"],
    )

    fig = _apply_dark_layout(fig, "Variance Inflation Factor (VIF) — Multicollinearity Diagnostics", height=420)
    fig.update_xaxes(title_text="Variable", tickangle=30)
    fig.update_yaxes(title_text="VIF Value")
    fig.update_layout(showlegend=False)

    return fig


def plot_contribution_waterfall(contributions: dict, labels: dict = None) -> go.Figure:
    """
    Waterfall chart showing per-variable revenue contribution in simulation.
    """
    variables = list(contributions.keys())
    impacts = [contributions[v]["revenue_impact"] for v in variables]

    display_names = [labels.get(v, v) if labels else v for v in variables]

    # Sort by absolute impact
    sorted_pairs = sorted(zip(display_names, impacts), key=lambda x: abs(x[1]), reverse=True)
    display_names = [p[0] for p in sorted_pairs]
    impacts = [p[1] for p in sorted_pairs]

    colors = [COLORS["positive"] if v >= 0 else COLORS["negative"] for v in impacts]

    fig = go.Figure(go.Waterfall(
        x=display_names,
        y=impacts,
        connector=dict(line=dict(color=COLORS["grid"])),
        increasing=dict(marker=dict(color=COLORS["positive"])),
        decreasing=dict(marker=dict(color=COLORS["negative"])),
        textposition="outside",
        text=[f"{'+'if v>=0 else ''}₱{v:,.0f}" for v in impacts],
        textfont=dict(size=11, color=COLORS["text"]),
        hovertemplate="<b>%{x}</b><br>Impact: ₱%{y:,.2f}<extra></extra>",
    ))

    fig = _apply_dark_layout(fig, "Revenue Impact by Variable Change", height=420)
    fig.update_xaxes(tickangle=30)
    fig.update_yaxes(title_text="Revenue Impact (₱)")

    return fig
