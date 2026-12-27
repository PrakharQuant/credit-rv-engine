"""
Corporate cash bond Z-spread solver and CDS-Bond basis calculation.
"""

import numpy as np
from scipy.optimize import brentq
from typing import Dict
from .curves import DiscountCurve


class BondPricer:
    """Z-spread calculator for corporate bonds over a risk-free curve."""

    def __init__(self, discount_curve: DiscountCurve):
        self.discount = discount_curve

    def z_spread(
        self,
        dirty_price: float,
        coupon_rate: float,
        maturity: float,
        frequency: int = 2,
        face: float = 100.0,
    ) -> float:
        """
        Solve for Z-spread (continuously compounded equivalent, returned in bps)
        such that the sum of discounted cashflows equals the dirty price.
        """
        times = np.arange(1, int(maturity * frequency) + 1) / frequency
        times = times[times <= maturity + 1e-6]
        if abs(times[-1] - maturity) > 0.01:
            times = np.append(times, maturity)

        coupon_payment = face * coupon_rate / frequency

        def price_error(z: float) -> float:
            pv = 0.0
            for t in times:
                df_rf = self.discount.df(t)
                # Apply Z-spread as continuous additive
                df_z = df_rf * np.exp(-z * t)
                cf = coupon_payment
                if abs(t - maturity) < 0.01:
                    cf += face
                pv += cf * df_z
            return pv - dirty_price

        try:
            z = brentq(price_error, -0.05, 0.50, xtol=1e-10)
            return z * 10000.0  # in bps
        except ValueError:
            return 0.0

    def cds_bond_basis(
        self,
        cds_par_spread_bps: float,
        bond_z_spread_bps: float,
    ) -> Dict[str, float]:
        """
        CDS-Bond Basis = CDS Par Spread - Bond Z-Spread (both in bps).
        """
        basis = cds_par_spread_bps - bond_z_spread_bps
        regime = "Negative Basis" if basis < 0 else "Positive Basis"
        return {
            "basis_bps": basis,
            "regime": regime,
            "cds_spread_bps": cds_par_spread_bps,
            "z_spread_bps": bond_z_spread_bps,
        }
