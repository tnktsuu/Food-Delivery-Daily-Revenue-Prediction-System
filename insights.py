"""
insights.py — Rule-Based Insights & Recommendations Engine
Food Delivery Revenue Prediction System (FDRPS)

Generates auto-narrative insights from model results and
actionable business recommendations.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any


def generate_model_insights(
    model_summary: Dict[str, Any],
    coef_table: pd.DataFrame,
    std_coefs: pd.DataFrame,
    vif_df: pd.DataFrame,
    normality_results: Dict[str, Any] = None,
    labels: dict = None,
) -> List[Dict[str, str]]:
    """
    Generate narrative insight strings from model results.
    
    Returns list of dicts with keys: 'category', 'icon', 'title', 'description'
    """
    insights = []

    # ── 1. Model Quality Assessment ──
    r2 = model_summary.get("R²", 0)
    adj_r2 = model_summary.get("Adjusted R²", 0)
    r2_test = model_summary.get("R² (Test Set)", 0)

    if r2 >= 0.90:
        quality = "excellent"
        quality_icon = ""
    elif r2 >= 0.70:
        quality = "good"
        quality_icon = ""
    elif r2 >= 0.50:
        quality = "moderate"
        quality_icon = ""
    else:
        quality = "weak"
        quality_icon = ""

    insights.append({
        "category": "Model Quality",
        "icon": "", "css_class": "" if r2 >= 0.70 else ("warning" if r2 >= 0.50 else "danger"),
        "title": f"Model explains {r2:.1%} of revenue variation (R² = {r2:.4f})",
        "description": (
            f"The model achieves an R² of {r2:.4f} on training data and {r2_test:.4f} on the test set, "
            f"indicating {quality} predictive power. "
            f"Adjusted R² ({adj_r2:.4f}) accounts for the number of predictors. "
            f"{'This meets the target threshold of R² ≥ 0.70. ' if r2 >= 0.70 else '️ This is below the recommended R² ≥ 0.70 threshold. Consider collecting more data or re-evaluating the model.'}"
        ),
    })

    # ── 2. Overall Model Significance ──
    f_stat = model_summary.get("F-Statistic", 0)
    f_pval = model_summary.get("F p-value", 1)

    insights.append({
        "category": "Model Significance",
        "icon": "", "css_class": "" if f_pval < 0.05 else "danger",
        "title": f"Overall model is {'statistically significant' if f_pval < 0.05 else 'NOT statistically significant'}",
        "description": (
            f"F-statistic = {f_stat:.2f}, p-value = {f_pval:.4e}. "
            f"{'At the 5% significance level, the model demonstrates that at least one predictor has a meaningful relationship with revenue.' if f_pval < 0.05 else '️ The model fails to demonstrate overall significance. Results should be interpreted with caution.'}"
        ),
    })

    # ── 3. Key Revenue Driver ──
    if not std_coefs.empty:
        top_var = std_coefs.iloc[0]
        var_name = labels.get(top_var["Variable"], top_var["Variable"]) if labels else top_var["Variable"]
        std_val = top_var["Standardized Coefficient"]
        direction = "positively" if std_val > 0 else "negatively"

        insights.append({
            "category": "Key Driver",
            "icon": "",
            "title": f"Primary revenue driver: {var_name}",
            "description": (
                f"With a standardized coefficient of {std_val:.4f} (|β| = {abs(std_val):.4f}), "
                f"'{var_name}' is the strongest predictor and {direction} impacts daily revenue. "
                f"A one standard deviation change in this variable is associated with a "
                f"{abs(std_val):.4f} standard deviation change in revenue."
            ),
        })

    # ── 4. Significant vs Insignificant Predictors ──
    significant = coef_table[
        (coef_table["Variable"] != "Intercept (β₀)") & (coef_table["p-Value"] < 0.05)
    ]
    insignificant = coef_table[
        (coef_table["Variable"] != "Intercept (β₀)") & (coef_table["p-Value"] >= 0.05)
    ]

    if len(significant) > 0:
        sig_names = [
            labels.get(v, v) if labels else v
            for v in significant["Variable"]
        ]
        insights.append({
            "category": "Statistical Significance",
            "icon": "",
            "title": f"{len(significant)} of 7 predictors are statistically significant (p < 0.05)",
            "description": (
                f"Significant predictors: {', '.join(sig_names)}. "
                f"These variables show a statistically reliable relationship with revenue."
            ),
        })

    if len(insignificant) > 0:
        insig_names = [
            labels.get(v, v) if labels else v
            for v in insignificant["Variable"]
        ]
        insights.append({
            "category": "Statistical Significance",
            "icon": "",
            "title": f"{len(insignificant)} predictor(s) are not statistically significant",
            "description": (
                f"Non-significant predictors: {', '.join(insig_names)}. "
                f"These may still contribute to overall model fit but their individual effects "
                f"cannot be reliably distinguished from zero."
            ),
        })

    # ── 5. Multicollinearity Warnings ──
    high_vif = vif_df[vif_df["VIF"] > 10] if "VIF" in vif_df.columns else pd.DataFrame()
    moderate_vif = vif_df[(vif_df["VIF"] > 5) & (vif_df["VIF"] <= 10)] if "VIF" in vif_df.columns else pd.DataFrame()

    if len(high_vif) > 0:
        vif_names = [
            labels.get(v, v) if labels else v
            for v in high_vif["Variable"]
        ]
        insights.append({
            "category": "Multicollinearity",
            "icon": "",
            "title": f"High multicollinearity detected (VIF > 10)",
            "description": (
                f"Variables with VIF > 10: {', '.join(vif_names)}. "
                f"This indicates strong linear relationships between predictors, which can inflate "
                f"standard errors and make individual coefficient estimates unreliable. "
                f"Consider removing or combining correlated variables."
            ),
        })
    elif len(moderate_vif) > 0:
        insights.append({
            "category": "Multicollinearity",
            "icon": "",
            "title": "Moderate multicollinearity present (VIF 5–10)",
            "description": (
                "Some variables show moderate multicollinearity. While not critical, "
                "this may slightly affect coefficient reliability. Monitor these variables "
                "if the model is updated with new data."
            ),
        })
    else:
        insights.append({
            "category": "Multicollinearity",
            "icon": "",
            "title": "No problematic multicollinearity detected",
            "description": (
                "All VIF values are below 5, indicating low multicollinearity. "
                "Coefficient estimates are reliable and can be interpreted independently."
            ),
        })

    # ── 6. Model Assumptions (Normality) ──
    if normality_results:
        jb_normal = normality_results.get("Residuals Normal (JB, α=0.05)", "Unknown")
        insights.append({
            "category": "Assumptions",
            "icon": "", "css_class": "" if jb_normal == "Yes" else "warning",
            "title": f"Residual normality: {'Satisfied' if jb_normal == 'Yes' else 'May be violated'}",
            "description": (
                f"Jarque-Bera test indicates residuals are "
                f"{'approximately normally distributed' if jb_normal == 'Yes' else 'not perfectly normal'}. "
                f"Skewness: {normality_results.get('Skewness', 0):.3f}, "
                f"Kurtosis: {normality_results.get('Kurtosis', 0):.3f}. "
                f"{'This supports the validity of confidence intervals and hypothesis tests.' if jb_normal == 'Yes' else 'Confidence intervals and p-values should be interpreted with some caution.'}"
            ),
        })

    # ── 7. Overfitting Check ──
    r2_gap = r2 - r2_test
    if r2_gap > 0.15:
        insights.append({
            "category": "Model Health",
            "icon": "",
            "title": "Potential overfitting detected",
            "description": (
                f"The gap between training R² ({r2:.4f}) and test R² ({r2_test:.4f}) is {r2_gap:.4f}. "
                f"A gap exceeding 0.15 suggests the model may be overfitting to training data. "
                f"Consider collecting more data or using regularization."
            ),
        })

    return insights


def generate_recommendations(
    coef_table: pd.DataFrame,
    std_coefs: pd.DataFrame,
    data_summary: pd.DataFrame = None,
    model_summary: Dict[str, Any] = None,
    labels: dict = None,
) -> List[Dict[str, str]]:
    """
    Generate actionable business recommendations from model results.
    
    Returns list of dicts with keys: 'priority', 'icon', 'title', 'description', 'rationale'
    """
    recommendations = []

    if std_coefs.empty:
        return recommendations

    # Build coefficient lookup
    coef_lookup = {}
    for _, row in coef_table.iterrows():
        if row["Variable"] != "Intercept (β₀)":
            coef_lookup[row["Variable"]] = {
                "coefficient": row["Coefficient"],
                "p_value": row["p-Value"],
                "significant": row["p-Value"] < 0.05,
            }

    # ── 1. Top Revenue Drivers ──
    top_3 = std_coefs.head(3)
    for i, (_, row) in enumerate(top_3.iterrows()):
        var = row["Variable"]
        var_label = labels.get(var, var) if labels else var
        info = coef_lookup.get(var, {})
        coef = info.get("coefficient", 0)
        direction = "increasing" if coef > 0 else "decreasing"
        action = "Increase" if coef > 0 else "Reduce"

        recommendations.append({
            "priority": f"HIGH — Priority #{i+1}",
            "icon": "" if i == 0 else "",
            "title": f"{action} {var_label}",
            "description": (
                f"{action} '{var_label}' is the {'top' if i == 0 else f'#{i+1}'} operational lever for revenue growth. "
                f"Each unit {'increase' if coef > 0 else 'decrease'} in this metric is associated with "
                f"a ₱{abs(coef):,.2f} {'increase' if coef > 0 else 'decrease'} in daily revenue."
            ),
            "rationale": (
                f"Standardized |β| = {row['Absolute Value']:.4f}, "
                f"raw coefficient = {coef:+.2f}, "
                f"{'statistically significant (p < 0.05)' if info.get('significant') else 'not statistically significant'}"
            ),
        })

    # ── 2. Specific Operational Recommendations ──
    # Delivery Success Rate
    if "delivery_success_rate" in coef_lookup:
        info = coef_lookup["delivery_success_rate"]
        if info["coefficient"] > 0:
            recommendations.append({
                "priority": "MEDIUM",
                "icon": "",
                "title": "Improve Delivery Success Rate",
                "description": (
                    "Invest in driver training, route optimization, and real-time delivery tracking "
                    "to maximize successful deliveries. Each percentage point improvement in delivery "
                    f"success is worth approximately ₱{abs(info['coefficient']) * 0.01:,.2f} in daily revenue."
                ),
                "rationale": f"Coefficient: {info['coefficient']:+.2f}",
            })

    # Cancellation Rate
    if "cancellation_rate" in coef_lookup:
        info = coef_lookup["cancellation_rate"]
        if info["coefficient"] < 0:
            recommendations.append({
                "priority": "MEDIUM",
                "icon": "",
                "title": "Reduce Order Cancellation Rate",
                "description": (
                    "Implement order confirmation workflows, improve estimated delivery time accuracy, "
                    "and offer real-time order tracking to reduce cancellations. "
                    f"Each percentage point reduction in cancellations can recover approximately "
                    f"₱{abs(info['coefficient']) * 0.01:,.2f} in daily revenue."
                ),
                "rationale": f"Coefficient: {info['coefficient']:+.2f}",
            })

    # Delivery Time
    if "avg_delivery_time_min" in coef_lookup:
        info = coef_lookup["avg_delivery_time_min"]
        if info["coefficient"] < 0:
            recommendations.append({
                "priority": "MEDIUM",
                "icon": "",
                "title": "Optimize Average Delivery Time",
                "description": (
                    "Reduce delivery times through better route planning, strategic partner allocation, "
                    "and peak-hour staffing optimization. "
                    f"Each minute saved is associated with ₱{abs(info['coefficient']):,.2f} more revenue."
                ),
                "rationale": f"Coefficient: {info['coefficient']:+.2f}",
            })

    # Partner Rating
    if "avg_partner_rating" in coef_lookup:
        info = coef_lookup["avg_partner_rating"]
        if info["coefficient"] > 0:
            recommendations.append({
                "priority": "MEDIUM",
                "icon": "",
                "title": "Boost Partner Quality & Ratings",
                "description": (
                    "Implement partner training programs, incentive systems for high-rated partners, "
                    "and quality monitoring. Higher partner ratings drive customer satisfaction and "
                    f"repeat orders. Each rating point improvement contributes ₱{abs(info['coefficient']):,.2f} to revenue."
                ),
                "rationale": f"Coefficient: {info['coefficient']:+.2f}",
            })

    # Average Order Value
    if "avg_order_value_php" in coef_lookup:
        info = coef_lookup["avg_order_value_php"]
        if info["coefficient"] > 0:
            recommendations.append({
                "priority": "MEDIUM",
                "icon": "",
                "title": "Increase Average Order Value",
                "description": (
                    "Implement upselling strategies, bundle deals, minimum order thresholds for free delivery, "
                    "and promotional combos to raise average order value. "
                    f"Each ₱1 increase in average order value adds ₱{abs(info['coefficient']):,.2f} to daily revenue."
                ),
                "rationale": f"Coefficient: {info['coefficient']:+.2f}",
            })

    # ── 3. Data Quality Recommendations ──
    if model_summary:
        n_train = model_summary.get("N (Training)", 0)
        if n_train < 50:
            recommendations.append({
                "priority": "LOW",
                "icon": "",
                "title": "Collect More Data for Model Stability",
                "description": (
                    f"The model was trained on only {n_train} observations. "
                    f"Collecting at least 60–90 days of data will improve model stability "
                    f"and the reliability of coefficient estimates."
                ),
                "rationale": "Statistical best practice recommends ≥10 observations per predictor variable.",
            })

    # ── 4. Caveat ──
    recommendations.append({
        "priority": "NOTICE",
        "icon": "",
        "title": "Correlation ≠ Causation",
        "description": (
            "The regression model identifies statistical associations between operational metrics "
            "and revenue, not causal relationships. Changes to one variable may affect others "
            "(e.g., reducing delivery time may also affect delivery distance). Always validate "
            "recommendations with small-scale operational tests before full implementation."
        ),
        "rationale": "Standard statistical caveat for observational regression analysis.",
    })

    return recommendations
