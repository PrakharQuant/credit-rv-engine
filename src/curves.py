"""
Discount curve interpolation and piecewise-constant hazard rate bootstrapping.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import interp1d


class DiscountCurve:
    """Risk-free discount curve with continuous compounding and log-linear interpolation."""

    def __init__(self, tenors: np.ndarray, zero_rates: np.ndarray):
        """
        Parameters
        ----------
        tenors : array of years
        zero_rates : continuously compounded zero rates
        """
        self.tenors = np.asarray(tenors, dtype=float)
        self.zero_rates = np.asarray(zero_rates, dtype=float)
        # DF(t) = exp(-r(t) * t)
        self.dfs = np.exp(-self.zero_rates * self.tenors)
        self._interp = interp1d(
            self.tenors, np.log(self.dfs),
            kind="linear", fill_value="extrapolate", bounds_error=False
        )

    def df(self, t: float) -> float:
        """Discount factor to time t (years)."""
        if t <= 0:
            return 1.0
        return float(np.exp(self._interp(t)))

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate to t."""
        if t <= 0:
            return 0.0
        return -np.log(self.df(t)) / t


class SurvivalCurve:
    """Piecewise-constant hazard rate survival curve."""

    def __init__(self, tenors: np.ndarray, hazard_rates: np.ndarray):
        self.tenors = np.asarray(tenors, dtype=float)
        self.hazard_rates = np.asarray(hazard_rates, dtype=float)
        # Precompute survival at knots
        self.survival_at_knots = self._compute_survival_knots()

    def _compute_survival_knots(self) -> np.ndarray:
        q = np.ones(len(self.tenors) + 1)
        prev_t = 0.0
        for i, (t, lam) in enumerate(zip(self.tenors, self.hazard_rates)):
            q[i + 1] = q[i] * np.exp(-lam * (t - prev_t))
            prev_t = t
        return q

    def survival(self, t: float) -> float:
        """Survival probability Q(t) = P(τ > t)."""
        if t <= 0:
            return 1.0
        # Find segment
        idx = np.searchsorted(self.tenors, t, side="right")
        if idx == 0:
            return np.exp(-self.hazard_rates[0] * t)
        if idx > len(self.tenors):
            # Extrapolate with last hazard
            last_q = self.survival_at_knots[-1]
            last_t = self.tenors[-1]
            return last_q * np.exp(-self.hazard_rates[-1] * (t - last_t))
        # Within segment
        prev_t = 0.0 if idx == 1 else self.tenors[idx - 2]
        prev_q = self.survival_at_knots[idx - 1]
        lam = self.hazard_rates[idx - 1]
        return prev_q * np.exp(-lam * (t - prev_t))

    def hazard_at(self, t: float) -> float:
        """Hazard rate active at time t."""
        idx = np.searchsorted(self.tenors, t, side="right")
        if idx == 0:
            return self.hazard_rates[0]
        if idx > len(self.hazard_rates):
            return self.hazard_rates[-1]
        return self.hazard_rates[idx - 1]


def bootstrap_hazard_rates(
    cds_tenors: np.ndarray,
    par_spreads: np.ndarray,
    discount_curve: DiscountCurve,
    recovery: float = 0.40,
    coupon: float = 0.01,
    tol: float = 1e-12,
) -> SurvivalCurve:
    """
    Sequentially bootstrap piecewise-constant hazard rates from CDS par spreads.

    For each tenor, solve for λ such that CDS NPV = 0 using the previously
    determined hazards for earlier segments.
    """
    n = len(cds_tenors)
    hazards = np.zeros(n)
    # Standard quarterly schedule for valuation
    # We use a simplified approach with mid-period defaults

    def cds_npv_for_hazard(lam_candidate: float, maturity_idx: int) -> float:
        """Compute CDS NPV given candidate hazard for the current segment."""
        trial_hazards = hazards.copy()
        trial_hazards[maturity_idx] = lam_candidate
        surv = SurvivalCurve(cds_tenors[: maturity_idx + 1], trial_hazards[: maturity_idx + 1])
        return _cds_npv(surv, discount_curve, cds_tenors[maturity_idx], par_spreads[maturity_idx], recovery)

    for i in range(n):
        # Bracket search for positive hazard
        try:
            lam = brentq(
                lambda l: cds_npv_for_hazard(l, i),
                1e-6, 2.0,
                xtol=tol, rtol=tol
            )
            hazards[i] = lam
        except ValueError:
            # Fallback if no root (e.g., very low spread)
            hazards[i] = max(par_spreads[i] / (1 - recovery), 1e-6)

    return SurvivalCurve(cds_tenors, hazards)


def _cds_npv(
    survival: SurvivalCurve,
    discount: DiscountCurve,
    maturity: float,
    running_spread: float,
    recovery: float,
) -> float:
    """
    Compute CDS NPV for a given maturity using quarterly schedule.
    Returns (Protection - Premium) / Notional, so zero at par.
    """
    # Quarterly payment dates
    n_quarters = max(1, int(np.round(maturity * 4)))
    payment_times = np.linspace(0.25, maturity, n_quarters)
    # Ensure maturity is included
    if abs(payment_times[-1] - maturity) > 1e-6:
        payment_times = np.append(payment_times, maturity)

    prot = 0.0
    prem = 0.0
    prev_t = 0.0

    for t in payment_times:
        df = discount.df(t)
        q_prev = survival.survival(prev_t)
        q_curr = survival.survival(t)
        delta_t = t - prev_t

        # Protection leg: mid-period default
        default_prob = q_prev - q_curr
        prot += df * default_prob * (1 - recovery)

        # Premium leg: survival to payment date * delta
        # Plus half-period accrued on default
        survival_avg = (q_prev + q_curr) / 2.0
        prem += df * survival_avg * delta_t * running_spread
        # Accrued on default approximation (half period)
        prem += df * default_prob * (delta_t / 2.0) * running_spread

        prev_t = t

    return prot - prem
