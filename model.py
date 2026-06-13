"""
model.py — OLS Multiple Linear Regression Engine
Food Delivery Revenue Prediction System (FDRPS)

Implements Ordinary Least Squares regression using statsmodels,
with coefficient extraction, diagnostics, VIF computation, and residual analysis.
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from scipy import stats as scipy_stats
from typing import Dict, Tuple, Optional, Any


def fit_ols_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Fit an OLS Multiple Linear Regression model.
    
    Args:
        df: Cleaned DataFrame with all required columns.
        target_col: Name of the dependent variable column (Y).
        feature_cols: List of independent variable column names (X1-X7).
        test_size: Proportion of data for test split (default 0.2 = 80/20).
        random_seed: Random seed for reproducibility.
    
    Returns:
        Dictionary containing:
        - 'results': statsmodels OLS RegressionResults object
        - 'X_train', 'X_test', 'y_train', 'y_test': train/test splits
        - 'X_full', 'y_full': full dataset (with constant)
        - 'random_seed': seed used
        - 'test_size': test split ratio
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )

    # Add constant (intercept term β₀)
    X_train_const = sm.add_constant(X_train)
    X_test_const = sm.add_constant(X_test)
    X_full_const = sm.add_constant(X)

    # Fit OLS model on training data
    model = sm.OLS(y_train, X_train_const)
    results = model.fit()

    return {
        "results": results,
        "X_train": X_train_const,
        "X_test": X_test_const,
        "y_train": y_train,
        "y_test": y_test,
        "X_full": X_full_const,
        "y_full": y,
        "random_seed": random_seed,
        "test_size": test_size,
    }


def get_coefficients_table(results) -> pd.DataFrame:
    """
    Extract regression coefficients with full statistical details.
    
    Returns DataFrame with columns:
    - Variable, Coefficient, Std Error, t-Statistic, p-Value, CI Lower (95%), CI Upper (95%)
    """
    coef_df = pd.DataFrame({
        "Variable": results.params.index,
        "Coefficient": results.params.values,
        "Std Error": results.bse.values,
        "t-Statistic": results.tvalues.values,
        "p-Value": results.pvalues.values,
        "CI Lower (95%)": results.conf_int()[0].values,
        "CI Upper (95%)": results.conf_int()[1].values,
    })

    # Replace 'const' with 'Intercept (β₀)'
    coef_df.loc[coef_df["Variable"] == "const", "Variable"] = "Intercept (β₀)"

    return coef_df


def get_model_summary(results, model_data: Dict) -> Dict[str, Any]:
    """
    Extract key model-level statistics.
    
    Returns dict with: R², Adjusted R², F-statistic, F p-value,
    AIC, BIC, Durbin-Watson, number of observations, degrees of freedom.
    """
    from statsmodels.stats.stattools import durbin_watson

    residuals = results.resid
    dw = durbin_watson(residuals)

    # Test-set R² (out-of-sample)
    X_test = model_data["X_test"]
    y_test = model_data["y_test"]
    y_pred_test = results.predict(X_test)
    ss_res_test = ((y_test - y_pred_test) ** 2).sum()
    ss_tot_test = ((y_test - y_test.mean()) ** 2).sum()
    r2_test = 1 - (ss_res_test / ss_tot_test) if ss_tot_test > 0 else 0

    return {
        "R²": results.rsquared,
        "Adjusted R²": results.rsquared_adj,
        "F-Statistic": results.fvalue,
        "F p-value": results.f_pvalue,
        "AIC": results.aic,
        "BIC": results.bic,
        "Durbin-Watson": dw,
        "N (Training)": int(results.nobs),
        "N (Test)": len(y_test),
        "Degrees of Freedom (Model)": int(results.df_model),
        "Degrees of Freedom (Residual)": int(results.df_resid),
        "R² (Test Set)": r2_test,
        "Random Seed": model_data["random_seed"],
        "Test Split Ratio": model_data["test_size"],
    }


def get_standardized_coefficients(
    df: pd.DataFrame, results, feature_cols: list
) -> pd.DataFrame:
    """
    Compute standardized (beta) coefficients for variable importance comparison.
    
    Standardized β = raw β × (SD of X / SD of Y)
    
    Returns DataFrame with Variable, Standardized Coefficient, Absolute Value.
    """
    y_std = df[df.columns[-1]].std() if df.columns[-1] not in feature_cols else 1.0

    # Get raw coefficients (excluding intercept)
    raw_coefs = results.params.drop("const", errors="ignore")

    std_coefs = []
    for col in feature_cols:
        if col in raw_coefs.index:
            x_std = df[col].std()
            raw_beta = raw_coefs[col]
            std_beta = raw_beta * (x_std / y_std) if y_std > 0 else 0
            std_coefs.append({
                "Variable": col,
                "Standardized Coefficient": std_beta,
                "Absolute Value": abs(std_beta),
            })

    std_df = pd.DataFrame(std_coefs)
    std_df = std_df.sort_values("Absolute Value", ascending=False).reset_index(drop=True)
    return std_df


def get_key_contributor(std_coefs_df: pd.DataFrame) -> Tuple[str, float]:
    """
    Identify the independent variable with the highest absolute standardized coefficient.
    
    Returns (variable_name, standardized_coefficient_value).
    """
    if std_coefs_df.empty:
        return ("Unknown", 0.0)
    top = std_coefs_df.loc[std_coefs_df["Absolute Value"].idxmax()]
    return (top["Variable"], top["Standardized Coefficient"])


def compute_residuals(results, model_data: Dict) -> pd.DataFrame:
    """
    Compute residuals for the full dataset.
    
    Returns DataFrame with columns: Actual, Predicted, Residual.
    """
    X_full = model_data["X_full"]
    y_full = model_data["y_full"]
    y_predicted = results.predict(X_full)

    residual_df = pd.DataFrame({
        "Actual": y_full.values,
        "Predicted": y_predicted.values,
        "Residual": (y_full.values - y_predicted.values),
    })

    return residual_df


def compute_vif(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor (VIF) for multicollinearity diagnostics.
    VIF > 10 indicates problematic multicollinearity.
    
    Returns DataFrame with Variable, VIF, and Warning flag.
    """
    X = df[feature_cols].copy()
    X = sm.add_constant(X)

    vif_data = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        try:
            vif_val = variance_inflation_factor(X.values, i)
        except Exception:
            vif_val = np.nan
        vif_data.append({
            "Variable": col,
            "VIF": round(vif_val, 2),
            "Status": "️ High" if vif_val > 10 else " OK",
        })

    return pd.DataFrame(vif_data)


def get_predictions(results, df: pd.DataFrame, feature_cols: list) -> np.ndarray:
    """
    Generate predicted Y values for any dataset using the fitted model.
    """
    X = sm.add_constant(df[feature_cols])
    return results.predict(X)


def get_test_predictions(results, model_data: Dict) -> pd.DataFrame:
    """
    Get predictions on the test set for model evaluation.
    """
    X_test = model_data["X_test"]
    y_test = model_data["y_test"]
    y_pred = results.predict(X_test)

    return pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred.values,
        "Residual": y_test.values - y_pred.values,
    })


def get_normality_test(results) -> Dict[str, Any]:
    """
    Perform normality tests on residuals (Jarque-Bera and Shapiro-Wilk).
    """
    residuals = results.resid

    # Jarque-Bera test
    jb_stat, jb_pvalue, skew, kurtosis = sm.stats.jarque_bera(residuals)

    # Shapiro-Wilk test (for smaller samples)
    if len(residuals) <= 5000:
        sw_stat, sw_pvalue = scipy_stats.shapiro(residuals)
    else:
        sw_stat, sw_pvalue = np.nan, np.nan

    return {
        "Jarque-Bera Statistic": jb_stat,
        "Jarque-Bera p-value": jb_pvalue,
        "Skewness": skew,
        "Kurtosis": kurtosis,
        "Shapiro-Wilk Statistic": sw_stat,
        "Shapiro-Wilk p-value": sw_pvalue,
        "Residuals Normal (JB, α=0.05)": "Yes" if jb_pvalue > 0.05 else "No",
        "Residuals Normal (SW, α=0.05)": "Yes" if sw_pvalue > 0.05 else "No",
    }
