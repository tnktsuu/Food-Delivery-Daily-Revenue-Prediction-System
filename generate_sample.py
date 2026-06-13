"""
Sample Data Generator for FDRPS
Generates a realistic 90-day food delivery dataset with embedded linear relationships.
Run this script once to create sample_data/sample_food_delivery.csv
"""
import pandas as pd
import numpy as np
import os

def generate_sample_dataset(n_days=90, seed=42):
    """Generate a realistic food delivery dataset with known linear relationships."""
    np.random.seed(seed)

    # Date range: March 1 - May 29, 2026
    dates = pd.date_range(start="2026-03-01", periods=n_days, freq="D")

    # Generate independent variables with realistic distributions
    # X1: Total Daily Orders (50-300 range, slight upward trend)
    base_orders = np.linspace(120, 160, n_days)
    day_of_week = np.array([d.dayofweek for d in dates])
    weekend_boost = np.where((day_of_week == 5) | (day_of_week == 6), 40, 0)
    total_orders = np.clip(
        base_orders + weekend_boost + np.random.normal(0, 20, n_days), 50, 350
    ).round(0).astype(int)

    # X2: Delivery Success Rate (0.85-0.99, generally high)
    delivery_success_rate = np.clip(
        np.random.normal(0.92, 0.03, n_days), 0.80, 0.99
    ).round(4)

    # X3: Order Cancellation Rate (0.01-0.15, inversely related to success)
    cancellation_rate = np.clip(
        0.12 - delivery_success_rate * 0.08 + np.random.normal(0, 0.02, n_days),
        0.01, 0.15
    ).round(4)

    # X4: Average Delivery Time in minutes (20-55 range)
    avg_delivery_time = np.clip(
        np.random.normal(35, 6, n_days), 18, 60
    ).round(1)

    # X5: Average Delivery Distance in km (2-12 range)
    avg_delivery_distance = np.clip(
        np.random.normal(5.5, 1.5, n_days), 1.5, 14.0
    ).round(2)

    # X6: Average Partner Rating (3.0-5.0 range)
    avg_partner_rating = np.clip(
        np.random.normal(4.2, 0.3, n_days), 3.0, 5.0
    ).round(2)

    # X7: Average Order Value in PHP (150-450 range)
    avg_order_value = np.clip(
        np.random.normal(285, 45, n_days), 120, 500
    ).round(2)

    # Generate dependent variable Y with known coefficients + noise
    # Y = β0 + β1*X1 + β2*X2 + β3*X3 + β4*X4 + β5*X5 + β6*X6 + β7*X7 + ε
    # True coefficients (designed for interpretability):
    beta_0 = -15000      # Intercept
    beta_1 = 180         # +180 PHP per additional order
    beta_2 = 25000       # High positive impact of delivery success
    beta_3 = -18000      # Strong negative impact of cancellations
    beta_4 = -120        # Longer delivery times reduce revenue
    beta_5 = -350        # Longer distances reduce revenue
    beta_6 = 4500        # Higher partner ratings boost revenue
    beta_7 = 85          # Higher order values boost revenue

    total_daily_revenue = (
        beta_0
        + beta_1 * total_orders
        + beta_2 * delivery_success_rate
        + beta_3 * cancellation_rate
        + beta_4 * avg_delivery_time
        + beta_5 * avg_delivery_distance
        + beta_6 * avg_partner_rating
        + beta_7 * avg_order_value
        + np.random.normal(0, 2500, n_days)  # Random noise
    ).round(2)

    # Ensure revenue is positive and realistic (10k-80k PHP range)
    total_daily_revenue = np.clip(total_daily_revenue, 8000, 95000)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "total_orders": total_orders,
        "delivery_success_rate": delivery_success_rate,
        "cancellation_rate": cancellation_rate,
        "avg_delivery_time_min": avg_delivery_time,
        "avg_delivery_distance_km": avg_delivery_distance,
        "avg_partner_rating": avg_partner_rating,
        "avg_order_value_php": avg_order_value,
        "total_daily_revenue_php": total_daily_revenue,
    })

    return df


if __name__ == "__main__":
    os.makedirs("sample_data", exist_ok=True)
    df = generate_sample_dataset()
    df.to_csv("sample_data/sample_food_delivery.csv", index=False)
    print(f"Generated {len(df)} records")
    print(f"Revenue range: PHP {df['total_daily_revenue_php'].min():,.2f} - PHP {df['total_daily_revenue_php'].max():,.2f}")
    print(f"Mean revenue: PHP {df['total_daily_revenue_php'].mean():,.2f}")
    print(df.describe().round(2))
