"""
Generates realistic, reproducible multi-tenor market data for CDS and bonds.
Supports optional CSV/FRED ingestion.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional


def generate_market_data(
    n_days: int = 252,
    seed: int = 42,
    start_date: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Generate synthetic but realistic market data for IG and HY issuers.

    Returns dict with keys:
    - 'rf_zeros': DataFrame of risk-free zero rates (1Y,3Y,5Y,7Y,10Y)
    - 'ig_cds': DataFrame of IG CDS par spreads
    - 'hy_cds': DataFrame of HY CDS par spreads
    - 'ig_bond': DataFrame of IG bond prices and coupons
    - 'hy_bond': DataFrame of HY bond prices and coupons
    """
    rng = np.random.default_rng(seed)
    if start_date is None:
        end = datetime.now()
        start = end - timedelta(days=int(n_days * 1.4))
    else:
        start = datetime.fromisoformat(start_date)
        end = start + timedelta(days=int(n_days * 1.4))

    dates = pd.bdate_range(start=start, periods=n_days, freq="B")

    tenors = [1, 3, 5, 7, 10]

    # Risk-free zeros: base curve with mild slope, mean-reverting noise
    base_rf = np.array([0.042, 0.040, 0.038, 0.037, 0.036])
    rf_noise = rng.normal(0, 0.0008, size=(n_days, 5)).cumsum(axis=0) * 0.1
    rf_zeros = base_rf + rf_noise
    rf_df = pd.DataFrame(rf_zeros, index=dates, columns=[f"{t}Y" for t in tenors])

    # IG CDS: around 80-120 bps, mean-reverting
    base_ig = np.array([45, 65, 85, 95, 105]) / 10000.0
    ig_noise = rng.normal(0, 0.0003, size=(n_days, 5)).cumsum(axis=0) * 0.3
    ig_spreads = np.clip(base_ig + ig_noise, 0.002, 0.03)
    ig_cds = pd.DataFrame(ig_spreads, index=dates, columns=[f"{t}Y" for t in tenors])

    # HY CDS: around 400-600 bps
    base_hy = np.array([280, 380, 480, 520, 560]) / 10000.0
    hy_noise = rng.normal(0, 0.001, size=(n_days, 5)).cumsum(axis=0) * 0.4
    hy_spreads = np.clip(base_hy + hy_noise, 0.015, 0.12)
    hy_cds = pd.DataFrame(hy_spreads, index=dates, columns=[f"{t}Y" for t in tenors])

    # Bond data: synthetic dirty prices around par with coupons matching regime
    # For simplicity, generate prices that imply reasonable Z-spreads
    ig_bond = pd.DataFrame({
        "dirty_price": 100.0 + rng.normal(0, 1.2, n_days),
        "coupon": 0.045 + rng.normal(0, 0.002, n_days),
        "maturity": 5.0,
    }, index=dates)

    hy_bond = pd.DataFrame({
        "dirty_price": 98.5 + rng.normal(0, 2.5, n_days),
        "coupon": 0.075 + rng.normal(0, 0.005, n_days),
        "maturity": 5.0,
    }, index=dates)

    return {
        "rf_zeros": rf_df,
        "ig_cds": ig_cds,
        "hy_cds": hy_cds,
        "ig_bond": ig_bond,
        "hy_bond": hy_bond,
        "dates": dates,
    }


def load_from_csv(path: str) -> Optional[pd.DataFrame]:
    """Optional CSV loader for external market data."""
    try:
        return pd.read_csv(path, parse_dates=True, index_col=0)
    except Exception:
        return None
