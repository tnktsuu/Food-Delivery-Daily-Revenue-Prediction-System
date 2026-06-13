"""
simulation.py — Scenario Simulation Engine
Food Delivery Revenue Prediction System (FDRPS)

Allows users to adjust operational variables and instantly project
revenue using the fitted MLR coefficients.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple


def get_variable_ranges(df: pd.DataFrame, feature_cols: list) -> Dict[str, Dict[str, float]]:
    """
    Compute min, max, mean, and std for each feature column.
    Used to set slider bounds in the simulation UI.
    
    Args:
        df: Cleaned DataFrame.
        feature_cols: List of independent variable column names.
    
    Returns:
        Dict mapping column name → {min, max, mean, std, q25, q75}
    """
    ranges = {}
    for col in feature_cols:
        series = df[col]
        ranges[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "q25": float(series.quantile(0.25)),
            "q75": float(series.quantile(0.75)),
            "median": float(series.median()),
        }
    return ranges


def simulate_revenue(
    coefficients: pd.Series,
    intercept: float,
    input_values: Dict[str, float],
    feature_cols: list,
) -> float:
    """
    Apply the fitted MLR equation: Ŷ = β₀ + Σ(βᵢ × Xᵢ)
    
    Args:
        coefficients: Series of raw regression coefficients (β₁-β₇).
        intercept: The intercept term (β₀).
        input_values: Dict mapping feature name → user-specified value.
        feature_cols: Ordered list of feature column names.
    
    Returns:
        Predicted revenue (Ŷ).
    """
    predicted = intercept
    for col in feature_cols:
        if col in coefficients.index and col in input_values:
            predicted += coefficients[col] * input_values[col]
    return predicted


def compare_scenarios(
    baseline_values: Dict[str, float],
    simulated_values: Dict[str, float],
    coefficients: pd.Series,
    intercept: float,
    feature_cols: list,
    custom_baseline_revenue: float = None,
) -> Dict[str, any]:
    """
    Compare baseline (mean values) vs simulated (user-adjusted) scenarios.
    
    Returns:
        Dict with baseline_revenue, simulated_revenue, delta, pct_change,
        and per-variable contribution breakdown.
    """
    if custom_baseline_revenue is not None:
        baseline_revenue = custom_baseline_revenue
    else:
        baseline_revenue = simulate_revenue(coefficients, intercept, baseline_values, feature_cols)
        
    simulated_revenue = simulate_revenue(coefficients, intercept, simulated_values, feature_cols)

    delta = simulated_revenue - baseline_revenue
    pct_change = (delta / baseline_revenue * 100) if baseline_revenue != 0 else 0

    # Per-variable contribution to the change
    contributions = {}
    sum_contributions = 0
    for col in feature_cols:
        if col in coefficients.index:
            val_diff = simulated_values.get(col, 0) - baseline_values.get(col, 0)
            contribution = coefficients[col] * val_diff
            sum_contributions += contribution
            contributions[col] = {
                "baseline": baseline_values.get(col, 0),
                "simulated": simulated_values.get(col, 0),
                "change": val_diff,
                "revenue_impact": contribution,
            }

    if custom_baseline_revenue is not None:
        unexplained = delta - sum_contributions
        if abs(unexplained) > 1e-4:
            contributions["Baseline Adjustment"] = {
                "baseline": 0,
                "simulated": 0,
                "change": 0,
                "revenue_impact": unexplained,
            }

    return {
        "baseline_revenue": baseline_revenue,
        "simulated_revenue": simulated_revenue,
        "delta": delta,
        "pct_change": pct_change,
        "contributions": contributions,
    }


def get_sensitivity_analysis(
    coefficients: pd.Series,
    intercept: float,
    baseline_values: Dict[str, float],
    feature_cols: list,
    variation_pct: float = 10.0,
) -> pd.DataFrame:
    """
    Compute how a ±X% change in each variable affects predicted revenue.
    Useful for identifying the most sensitive operational levers.
    
    Args:
        coefficients: Raw regression coefficients.
        intercept: Intercept term.
        baseline_values: Baseline (mean) values for each feature.
        feature_cols: Feature column names.
        variation_pct: Percentage variation to test (default ±10%).
    
    Returns:
        DataFrame with Variable, -X% Revenue, Baseline Revenue, +X% Revenue, Sensitivity.
    """
    baseline_rev = simulate_revenue(coefficients, intercept, baseline_values, feature_cols)

    rows = []
    for col in feature_cols:
        if col not in coefficients.index:
            continue

        base_val = baseline_values.get(col, 0)
        pct_factor = variation_pct / 100.0

        # -X% scenario
        low_values = baseline_values.copy()
        low_values[col] = base_val * (1 - pct_factor)
        low_rev = simulate_revenue(coefficients, intercept, low_values, feature_cols)

        # +X% scenario
        high_values = baseline_values.copy()
        high_values[col] = base_val * (1 + pct_factor)
        high_rev = simulate_revenue(coefficients, intercept, high_values, feature_cols)

        rows.append({
            "Variable": col,
            f"-{variation_pct:.0f}% Revenue": low_rev,
            "Baseline Revenue": baseline_rev,
            f"+{variation_pct:.0f}% Revenue": high_rev,
            "Sensitivity (Revenue Range)": high_rev - low_rev,
            "Sensitivity (%)": ((high_rev - low_rev) / baseline_rev * 100) if baseline_rev != 0 else 0,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Sensitivity (Revenue Range)", ascending=False, key=abs).reset_index(drop=True)
    return df
