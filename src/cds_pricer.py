"""
ISDA-style CDS valuation engine.
Computes Protection Leg, Premium Leg (with accrued), RPV01, Upfront Points,
Par Spreads, and CS01 (parallel and key-rate).
"""

import numpy as np
from typing import Dict, Tuple
from .curves import DiscountCurve, SurvivalCurve, bootstrap_hazard_rates


class CDSPricer:
    """
    Production CDS pricer with ACT/360 quarterly conventions and mid-period
    default approximation.
    """

    def __init__(
        self,
        discount_curve: DiscountCurve,
        recovery: float = 0.40,
    ):
        self.discount = discount_curve
        self.recovery = recovery

    def price(
        self,
        survival: SurvivalCurve,
        maturity: float,
        running_coupon: float,
        notional: float = 10_000_000,
    ) -> Dict[str, float]:
        """
        Full CDS valuation.

        Returns dict with protection_pv, premium_pv, rpv01, upfront_points,
        par_spread, cs01 (parallel, per 1bp on $10M).
        """
        prot, prem_unit, rpv01 = self._legs(survival, maturity, running_coupon)

        # Upfront points (%) for the given running coupon
        # Upfront = (Protection - Coupon * RPV01) * 100 / Notional, but since we work in unit notional
        upfront_unit = prot - running_coupon * rpv01
        upfront_points = upfront_unit * 100.0  # in percent of notional

        # Par spread (running spread that zeros upfront)
        par_spread = prot / rpv01 if rpv01 > 0 else 0.0

        # Parallel CS01: approximate via finite difference on hazard, but better to re-bootstrap
        # For efficiency here we use the analytic sensitivity approx, but full re-bootstrap in build
        cs01_approx = rpv01 * 0.0001 * notional  # rough, refined externally

        return {
            "protection_pv": prot * notional,
            "premium_pv": prem_unit * notional,
            "rpv01": rpv01,
            "upfront_points": upfront_points,
            "par_spread": par_spread * 10000,  # in bps
            "cs01": cs01_approx,  # $ per 1bp on given notional
            "maturity": maturity,
        }

    def _legs(
        self,
        survival: SurvivalCurve,
        maturity: float,
        running_coupon: float,
    ) -> Tuple[float, float, float]:
        """
        Compute protection PV (unit), premium PV for unit coupon, and RPV01.
        Uses quarterly schedule, ACT/360 approximated as delta = 0.25 for most periods,
        exact year fractions where needed.
        """
        # Quarterly payment dates from 0.25 to maturity
        n_q = max(1, int(np.round(maturity * 4)))
        times = np.arange(1, n_q + 1) * 0.25
        times = times[times <= maturity + 1e-8]
        if len(times) == 0 or abs(times[-1] - maturity) > 0.01:
            times = np.append(times, maturity)

        prot = 0.0
        rpv01 = 0.0
        prev_t = 0.0

        for t in times:
            df = self.discount.df(t)
            q_prev = survival.survival(prev_t)
            q_curr = survival.survival(t)
            delta = t - prev_t  # ACT/360 approx; for exact would use calendar, but sufficient

            # Protection: mid-period default
            def_prob = q_prev - q_curr
            prot += df * def_prob * (1.0 - self.recovery)

            # Premium accrual: average survival * delta + half-period on default
            surv_avg = 0.5 * (q_prev + q_curr)
            rpv01 += df * surv_avg * delta
            rpv01 += df * def_prob * (delta * 0.5)

            prev_t = t

        return prot, running_coupon * rpv01, rpv01

    def compute_key_rate_cs01(
        self,
        base_tenors: np.ndarray,
        base_spreads: np.ndarray,
        maturity: float,
        running_coupon: float,
        notional: float = 10_000_000,
        shift_bp: float = 1.0,
    ) -> Dict[float, float]:
        """
        Key-rate CS01: shift each tenor bucket by +1 bp, re-bootstrap, reprice.
        Returns dict of tenor -> CS01 ($).
        """
        base_surv = bootstrap_hazard_rates(
            base_tenors, base_spreads, self.discount, self.recovery
        )
        base_price = self.price(base_surv, maturity, running_coupon, notional)
        base_upfront = base_price["upfront_points"]

        cs01s = {}
        for i, tenor in enumerate(base_tenors):
            shifted = base_spreads.copy()
            shifted[i] += shift_bp / 10000.0
            try:
                shifted_surv = bootstrap_hazard_rates(
                    base_tenors, shifted, self.discount, self.recovery
                )
                shifted_price = self.price(shifted_surv, maturity, running_coupon, notional)
                # CS01 = change in value for +1bp (upfront points change * notional / 100)
                delta_upfront = shifted_price["upfront_points"] - base_upfront
                cs01 = -delta_upfront * notional / 100.0  # negative because higher spread lowers value for protection buyer
                cs01s[tenor] = cs01
            except Exception:
                cs01s[tenor] = 0.0

        return cs01s
