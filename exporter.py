"""
exporter.py — PDF and CSV Report Generation
Food Delivery Revenue Prediction System (FDRPS)

Generates downloadable reports from model results.
"""
import io
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from fpdf import FPDF
from datetime import datetime


class FDRPSReport(FPDF):
    """Custom PDF report generator for FDRPS."""

    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "FDRPS — Food Delivery Revenue Prediction System", align="R")
        self.ln(4)
        self.set_draw_color(16, 185, 129)  # Emerald
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(16, 185, 129)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def sub_title(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(60, 60, 60)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5, text)
        self.ln(2)

    def add_kv_pair(self, key: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(60, 60, 60)
        self.cell(70, 6, key)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.cell(0, 6, str(value), new_x="LMARGIN", new_y="NEXT")

    def add_table(self, headers: list, data: list, col_widths: list = None):
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)

        # Header row
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(16, 185, 129)
        self.set_text_color(255, 255, 255)
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 7, str(header), border=1, fill=True, align="C")
        self.ln()

        # Data rows
        self.set_font("Helvetica", "", 9)
        self.set_text_color(40, 40, 40)
        for row_idx, row in enumerate(data):
            if row_idx % 2 == 0:
                self.set_fill_color(245, 245, 245)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 6, str(cell), border=1, fill=True, align="C")
            self.ln()
        self.ln(3)


def export_report_pdf(
    model_summary: Dict[str, Any],
    coef_table: pd.DataFrame,
    std_coefs: pd.DataFrame,
    vif_df: pd.DataFrame,
    insights: List[Dict],
    recommendations: List[Dict],
    normality_results: Dict = None,
    labels: dict = None,
) -> bytes:
    """
    Generate a comprehensive PDF report.
    
    Returns PDF as bytes.
    """
    pdf = FDRPSReport()
    pdf.alias_nb_pages()
    pdf.add_page()

    # ── Title Page ──
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(16, 185, 129)
    pdf.ln(20)
    pdf.cell(0, 15, "Revenue Prediction Report", align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, "Food Delivery Revenue Prediction System (FDRPS)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)

    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 8, "Multiple Linear Regression Analysis (OLS)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(20)

    # ── Model Summary ──
    pdf.add_page()
    pdf.section_title("1. Model Summary")

    summary_items = [
        ("R-Squared (R²)", f"{model_summary.get('R²', 0):.4f}"),
        ("Adjusted R²", f"{model_summary.get('Adjusted R²', 0):.4f}"),
        ("R² (Test Set)", f"{model_summary.get('R² (Test Set)', 0):.4f}"),
        ("F-Statistic", f"{model_summary.get('F-Statistic', 0):.2f}"),
        ("F p-value", f"{model_summary.get('F p-value', 0):.4e}"),
        ("AIC", f"{model_summary.get('AIC', 0):.2f}"),
        ("BIC", f"{model_summary.get('BIC', 0):.2f}"),
        ("Durbin-Watson", f"{model_summary.get('Durbin-Watson', 0):.4f}"),
        ("N (Training)", str(model_summary.get("N (Training)", ""))),
        ("N (Test)", str(model_summary.get("N (Test)", ""))),
        ("Random Seed", str(model_summary.get("Random Seed", ""))),
        ("Test Split Ratio", str(model_summary.get("Test Split Ratio", ""))),
    ]

    for key, val in summary_items:
        pdf.add_kv_pair(key, val)
    pdf.ln(5)

    # ── Coefficients Table ──
    pdf.section_title("2. Regression Coefficients")

    headers = ["Variable", "Coeff", "Std Err", "t-Stat", "p-Value", "CI Low", "CI High"]
    col_widths = [45, 22, 22, 22, 25, 27, 27]

    data = []
    for _, row in coef_table.iterrows():
        data.append([
            str(row["Variable"])[:20],
            f"{row['Coefficient']:.2f}",
            f"{row['Std Error']:.2f}",
            f"{row['t-Statistic']:.2f}",
            f"{row['p-Value']:.4f}",
            f"{row['CI Lower (95%)']:.2f}",
            f"{row['CI Upper (95%)']:.2f}",
        ])
    pdf.add_table(headers, data, col_widths)

    # ── Standardized Coefficients ──
    pdf.section_title("3. Variable Importance (Standardized Coefficients)")

    headers = ["Variable", "Std. Coefficient", "|Value|"]
    col_widths = [80, 55, 55]

    data = []
    for _, row in std_coefs.iterrows():
        var_label = labels.get(row["Variable"], row["Variable"]) if labels else row["Variable"]
        data.append([
            str(var_label)[:35],
            f"{row['Standardized Coefficient']:.4f}",
            f"{row['Absolute Value']:.4f}",
        ])
    pdf.add_table(headers, data, col_widths)

    # ── VIF ──
    pdf.section_title("4. Multicollinearity Diagnostics (VIF)")

    headers = ["Variable", "VIF", "Status"]
    col_widths = [80, 55, 55]

    data = []
    for _, row in vif_df.iterrows():
        var_label = labels.get(row["Variable"], row["Variable"]) if labels else row["Variable"]
        data.append([
            str(var_label)[:35],
            f"{row['VIF']:.2f}",
            row["Status"],
        ])
    pdf.add_table(headers, data, col_widths)

    # ── Normality Tests ──
    if normality_results:
        pdf.section_title("5. Residual Normality Tests")
        for key, val in normality_results.items():
            if isinstance(val, float):
                pdf.add_kv_pair(key, f"{val:.4f}")
            else:
                pdf.add_kv_pair(key, str(val))
        pdf.ln(5)

    # ── Insights ──
    pdf.add_page()
    pdf.section_title("6. Key Insights")

    for insight in insights:
        pdf.sub_title(f"{insight['icon']} {insight['title']}")
        pdf.body_text(insight["description"])

    # ── Recommendations ──
    pdf.add_page()
    pdf.section_title("7. Recommendations")

    for rec in recommendations:
        pdf.sub_title(f"{rec['icon']} [{rec['priority']}] {rec['title']}")
        pdf.body_text(rec["description"])
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(120, 120, 120)
        pdf.multi_cell(0, 4, f"Rationale: {rec['rationale']}")
        pdf.set_text_color(40, 40, 40)
        pdf.ln(3)

    # ── Disclaimer ──
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 4, (
        "DISCLAIMER: This report presents statistical associations, not causal relationships. "
        "The regression model identifies correlations between operational metrics and revenue. "
        "Business decisions should be validated with operational testing before full implementation. "
        "Generated by FDRPS v1.0."
    ))

    return pdf.output()


def export_ols_summary_csv(
    coef_table: pd.DataFrame,
    model_summary: Dict[str, Any],
    std_coefs: pd.DataFrame = None,
    vif_df: pd.DataFrame = None,
) -> bytes:
    """
    Export OLS summary results as CSV bytes.
    """
    output = io.StringIO()

    # Model summary section
    output.write("=== MODEL SUMMARY ===\n")
    for key, val in model_summary.items():
        if isinstance(val, float):
            output.write(f"{key},{val:.6f}\n")
        else:
            output.write(f"{key},{val}\n")
    output.write("\n")

    # Coefficients table
    output.write("=== REGRESSION COEFFICIENTS ===\n")
    coef_table.to_csv(output, index=False)
    output.write("\n")

    # Standardized coefficients
    if std_coefs is not None:
        output.write("=== STANDARDIZED COEFFICIENTS ===\n")
        std_coefs.to_csv(output, index=False)
        output.write("\n")

    # VIF
    if vif_df is not None:
        output.write("=== VARIANCE INFLATION FACTORS ===\n")
        vif_df.to_csv(output, index=False)

    return output.getvalue().encode("utf-8")
