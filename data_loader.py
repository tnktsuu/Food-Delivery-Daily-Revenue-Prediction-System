"""
data_loader.py — CSV Ingestion, Schema Validation & Data Cleaning
Food Delivery Revenue Prediction System (FDRPS)
"""
import pandas as pd
import numpy as np
import os
from typing import Tuple, List, Optional, Dict

# Required columns per PRD §9.1
REQUIRED_COLUMNS = [
    "date",
    "total_orders",
    "delivery_success_rate",
    "cancellation_rate",
    "avg_delivery_time_min",
    "avg_delivery_distance_km",
    "avg_partner_rating",
    "avg_order_value_php",
    "total_daily_revenue_php",
]

# Feature columns (independent variables X1-X7)
FEATURE_COLUMNS = [
    "total_orders",
    "delivery_success_rate",
    "cancellation_rate",
    "avg_delivery_time_min",
    "avg_delivery_distance_km",
    "avg_partner_rating",
    "avg_order_value_php",
]

# Target column (dependent variable Y)
TARGET_COLUMN = "total_daily_revenue_php"

# Human-readable variable labels
VARIABLE_LABELS = {
    "total_orders": "Total Daily Orders (X₁)",
    "delivery_success_rate": "Delivery Success Rate (X₂)",
    "cancellation_rate": "Order Cancellation Rate (X₃)",
    "avg_delivery_time_min": "Avg Delivery Time — min (X₄)",
    "avg_delivery_distance_km": "Avg Delivery Distance — km (X₅)",
    "avg_partner_rating": "Avg Partner Rating (X₆)",
    "avg_order_value_php": "Avg Order Value — ₱ (X₇)",
    "total_daily_revenue_php": "Total Daily Revenue — ₱ (Y)",
    "date": "Date",
}


def validate_schema(df: pd.DataFrame) -> List[str]:
    """Check that all 9 required columns exist in the DataFrame."""
    errors = []
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        errors.append(
            f"Missing required columns: {', '.join(missing)}."
        )
    return errors


def validate_data_ranges(df: pd.DataFrame) -> List[str]:
    """Enforce PRD validation rules on data ranges."""
    warnings = []

    # Rates
    for col in ["delivery_success_rate", "cancellation_rate"]:
        if col in df.columns:
            out_of_range = df[(df[col] < 0) | (df[col] > 1)]
            if len(out_of_range) > 0:
                warnings.append(f"️ {len(out_of_range)} rows have {col} outside [0, 1]. Clipped.")
                df[col] = df[col].clip(0, 1)

    # Rating
    if "avg_partner_rating" in df.columns:
        out_of_range = df[(df["avg_partner_rating"] < 1) | (df["avg_partner_rating"] > 5)]
        if len(out_of_range) > 0:
            warnings.append(f"️ {len(out_of_range)} rows have avg_partner_rating outside [1, 5]. Clipped.")
            df["avg_partner_rating"] = df["avg_partner_rating"].clip(1, 5)

    # Numerics >= 0
    numeric_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    for col in numeric_cols:
        if col in ["delivery_success_rate", "cancellation_rate", "avg_partner_rating"]:
            continue
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            warnings.append(f"️ {neg_count} negative values found in '{col}'. Set to 0.")
            df[col] = df[col].clip(lower=0)

    # Date parseability
    if "date" in df.columns:
        try:
            pd.to_datetime(df["date"])
        except Exception:
            warnings.append("️ Some dates in the 'date' column could not be parsed.")

    # Minimum rows warning
    if len(df) < 30:
        warnings.append(f"️ Dataset has only {len(df)} records. Minimum 30 recommended.")

    return warnings


def handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Handle missing values per PRD: exclude >50% missing, mean-impute rest."""
    warnings = []
    original_len = len(df)

    numeric_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    missing_pct = df[numeric_cols].isnull().mean(axis=1)

    # Exclude rows with >50% missing
    rows_to_drop = missing_pct > 0.5
    if rows_to_drop.sum() > 0:
        warnings.append(f"️ Removed {rows_to_drop.sum()} rows with >50% missing values.")
        df = df[~rows_to_drop].copy()

    # Mean-impute remaining
    remaining_missing = df[numeric_cols].isnull().sum()
    cols_imputed = remaining_missing[remaining_missing > 0]
    for col in cols_imputed.index:
        mean_val = df[col].mean()
        df[col] = df[col].fillna(mean_val)
        warnings.append(f" Imputed {cols_imputed[col]} missing values in '{col}' with mean.")

    if len(df) < original_len:
        warnings.append(f" Final dataset: {len(df)} of {original_len} original records retained.")

    return df, warnings


def read_raw_csv(uploaded_file) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Reads a CSV file into a pandas DataFrame without validation."""
    try:
        if isinstance(uploaded_file, str):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip().str.lower()
        return df, []
    except Exception as e:
        return None, [f" Failed to read CSV file: {str(e)}"]


def process_clean_dataframe(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Validates and cleans a pre-mapped dataframe."""
    errors = validate_schema(df)
    if errors:
        return None, errors, []

    warnings = []
    
    # Convert numeric columns
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            errors.append(f" Column '{col}' could not be converted to numeric.")

    if errors:
        return None, errors, warnings

    warnings.extend(validate_data_ranges(df))
    df, missing_warnings = handle_missing_values(df)
    warnings.extend(missing_warnings)

    try:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    except Exception:
        warnings.append("️ Could not parse date column.")

    return df, errors, warnings


def load_csv(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], List[str], List[str]]:
    """
    Attempts to load and validate a CSV.
    Returns: (cleaned_df, raw_df, errors, warnings)
    If cleaned_df is None but raw_df is present, it means schema validation failed 
    and the user needs to map columns.
    """
    raw_df, errors = read_raw_csv(uploaded_file)
    if raw_df is None:
        return None, None, errors, []

    df_clean, schema_errors, warnings = process_clean_dataframe(raw_df.copy())
    
    # If schema failed, we return the raw_df so the UI can prompt for mapping
    if schema_errors:
        return None, raw_df, schema_errors, []

    return df_clean, raw_df, [], warnings


def load_sample_data() -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Load the bundled sample dataset."""
    sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "sample_food_delivery.csv")
    if not os.path.exists(sample_path):
        return None, None, [f" Sample dataset not found at: {sample_path}"], []
    return load_csv(sample_path)


def get_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Generate descriptive statistics for all numeric columns."""
    numeric_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    stats = df[numeric_cols].describe().T
    stats.columns = ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max"]
    stats.index = [VARIABLE_LABELS.get(col, col) for col in stats.index]
    return stats.round(4)


# ─── New Mapping & Aggregation Functions ────────────────────────────────────

def aggregate_transactional_data(raw_df: pd.DataFrame, mapping: Dict[str, str], success_val: str, cancel_val: str) -> pd.DataFrame:
    """
    Aggregate raw transactional data into daily metrics per the PRD.
    mapping maps target_column -> raw_column_name.
    """
    df = raw_df.copy()
    date_col = mapping.get("date")
    status_col = mapping.get("order_status")
    time_col = mapping.get("avg_delivery_time_min")
    dist_col = mapping.get("avg_delivery_distance_km")
    rating_col = mapping.get("avg_partner_rating")
    val_col = mapping.get("avg_order_value_php")

    # Ensure date is parsed for grouping
    df[date_col] = pd.to_datetime(df[date_col]).dt.date

    # Helper functions for aggregation
    def success_rate(s):
        if len(s) == 0: return 0
        return (s == success_val).sum() / len(s)

    def cancel_rate(s):
        if len(s) == 0: return 0
        return (s == cancel_val).sum() / len(s)

    # Groupby date
    grouped = df.groupby(date_col)
    
    agg_df = pd.DataFrame()
    agg_df["date"] = grouped.groups.keys()
    
    # Calculate each required column
    agg_df["total_orders"] = grouped.size().values
    
    if status_col and status_col in df.columns:
        agg_df["delivery_success_rate"] = grouped[status_col].agg(success_rate).values
        agg_df["cancellation_rate"] = grouped[status_col].agg(cancel_rate).values
    else:
        # Default to 1.0 success and 0.0 cancel if not provided
        agg_df["delivery_success_rate"] = 1.0
        agg_df["cancellation_rate"] = 0.0

    if time_col and time_col in df.columns:
        agg_df["avg_delivery_time_min"] = grouped[time_col].mean().values
    else:
        agg_df["avg_delivery_time_min"] = 30.0

    if dist_col and dist_col in df.columns:
        agg_df["avg_delivery_distance_km"] = grouped[dist_col].mean().values
    else:
        agg_df["avg_delivery_distance_km"] = 5.0

    if rating_col and rating_col in df.columns:
        agg_df["avg_partner_rating"] = grouped[rating_col].mean().values
    else:
        agg_df["avg_partner_rating"] = 4.5

    if val_col and val_col in df.columns:
        agg_df["avg_order_value_php"] = grouped[val_col].mean().values
        agg_df["total_daily_revenue_php"] = grouped[val_col].sum().values
    else:
        agg_df["avg_order_value_php"] = 0.0
        agg_df["total_daily_revenue_php"] = 0.0

    return agg_df

def rename_aggregated_data(raw_df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Rename user columns to required system columns for pre-aggregated data."""
    df = raw_df.copy()
    rename_dict = {raw_col: sys_col for sys_col, raw_col in mapping.items() if raw_col != "None"}
    df = df.rename(columns=rename_dict)
    
    # Ensure all required columns exist, if missing add them with defaults (handled in processing if needed)
    # But schema validation will catch it if we don't map everything.
    return df
