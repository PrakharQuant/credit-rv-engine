"""
Comprehensive pytest suite for CDS pricing, bootstrapping, and Z-spread recovery.
"""

import numpy as np
import pytest
from src.curves import DiscountCurve, bootstrap_hazard_rates, SurvivalCurve
from src.cds_pricer import CDSPricer
from src.bond_basis import BondPricer


@pytest.fixture
def flat_curve():
    tenors = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    zeros = np.array([0.03] * 5)
    return DiscountCurve(tenors, zeros)


def test_par_cds_repricing_zero_npv(flat_curve):
    """Re-pricing a par CDS with bootstrapped hazards yields NPV ≈ 0."""
    tenors = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    par_spreads = np.array([0.005, 0.008, 0.010, 0.011, 0.012])  # 50-120 bps
    survival = bootstrap_hazard_rates(tenors, par_spreads, flat_curve, recovery=0.40)
    pricer = CDSPricer(flat_curve, recovery=0.40)

    for i, T in enumerate(tenors):
        result = pricer.price(survival, T, par_spreads[i], notional=1.0)
        # Upfront should be near zero for par spread
        assert abs(result["upfront_points"]) < 1e-4, f"NPV not zero at {T}Y: {result['upfront_points']}"


def test_upfront_zero_when_spread_equals_coupon(flat_curve):
    """Upfront points = 0 when market par spread equals the fixed coupon."""
    tenors = np.array([5.0])
    par = 0.01  # 100 bps
    survival = bootstrap_hazard_rates(tenors, np.array([par]), flat_curve, recovery=0.40)
    pricer = CDSPricer(flat_curve, recovery=0.40)
    result = pricer.price(survival, 5.0, running_coupon=par)
    assert abs(result["upfront_points"]) < 1e-6


def test_survival_monotonic_and_positive_metrics(flat_curve):
    """Survival probabilities are monotonically decreasing; RPV01 and CS01 > 0."""
    tenors = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    spreads = np.array([0.006, 0.009, 0.011, 0.012, 0.013])
    survival = bootstrap_hazard_rates(tenors, spreads, flat_curve, recovery=0.40)
    pricer = CDSPricer(flat_curve, recovery=0.40)

    t_points = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
    qs = [survival.survival(t) for t in t_points]
    for i in range(1, len(qs)):
        assert qs[i] <= qs[i - 1] + 1e-8, "Survival not monotonic"

    result = pricer.price(survival, 5.0, 0.01)
    assert result["rpv01"] > 0
    assert result["cs01"] > 0


def test_z_spread_recovery_on_synthetic_bond(flat_curve):
    """Exact Z-spread recovery on a synthetic cash bond priced from known Z."""
    bond_pricer = BondPricer(flat_curve)
    known_z = 0.015  # 150 bps
    coupon = 0.05
    maturity = 5.0
    face = 100.0
    frequency = 2

    # Build synthetic dirty price from known Z
    times = np.arange(1, int(maturity * frequency) + 1) / frequency
    times = times[times <= maturity]
    coupon_pmt = face * coupon / frequency
    dirty = 0.0
    for t in times:
        df = flat_curve.df(t) * np.exp(-known_z * t)
        cf = coupon_pmt + (face if abs(t - maturity) < 0.01 else 0)
        dirty += cf * df

    recovered = bond_pricer.z_spread(dirty, coupon, maturity, frequency, face)
    assert abs(recovered - known_z * 10000) < 1.0, f"Z-spread recovery failed: {recovered} vs {known_z*10000}"


def test_hazard_positive(flat_curve):
    """Bootstrapped hazard rates are positive."""
    tenors = np.array([1.0, 5.0, 10.0])
    spreads = np.array([0.008, 0.012, 0.015])
    survival = bootstrap_hazard_rates(tenors, spreads, flat_curve, recovery=0.40)
    assert np.all(survival.hazard_rates > 0)
