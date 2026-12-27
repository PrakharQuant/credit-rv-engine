# credit-rv-engine: CDS Pricer & Relative-Value Basis Monitor

A production-grade, open-source Python quantitative library for pricing Credit Default Swaps (CDS) and monitoring the CDS-Bond basis, designed for interactive deployment on GitHub Pages.

Built by [Prakhar Gupta](https://www.linkedin.com/in/prakhar-gupta-5b7250372/) ([@PrakharQuant](https://x.com/PrakharQuant) | bestofprakhar@gmail.com)

## Features

- **ISDA-style CDS valuation** with piecewise-constant hazard rate bootstrapping
- **Survival curve construction** using sequential bootstrapping across standard tenors
- **Risk metrics**: RPV01, Upfront Points (100bps/500bps), Parallel & Key-Rate CS01
- **Corporate bond Z-spread** calculation and CDS-Bond basis monitoring
- **Relative-value analytics**: Rolling Z-scores of basis and curve slopes (3s5s, 5s10s)
- **Interactive dark-mode dashboard** generated for GitHub Pages

## Mathematical Foundations

### Survival Curve Bootstrapping

Given market par spreads \( s_i \) for tenors \( T_i \in \{1Y, 3Y, 5Y, 7Y, 10Y\} \), we solve sequentially for piecewise-constant hazard rates \( \lambda_i \) such that the CDS NPV is zero for each successive maturity.

Survival probability:
\[
Q(t) = \exp\left(-\int_0^t \lambda(s)\,ds\right)
\]

For piecewise-constant hazards, \( Q(t) \) is continuous and piecewise exponential.

### CDS Pricing (ISDA Conventions)

- **Day Count**: ACT/360 for premium accrual
- **Payment Frequency**: Quarterly (IMM-style)
- **Default Timing**: Mid-period approximation for protection leg
- **Accrued Interest on Default**: Half-period approximation

**Protection Leg PV**:
\[
\text{Prot} = (1-R) \sum_{i} \text{DF}(t_i) \cdot [Q(t_{i-1}) - Q(t_i)]
\]

**Premium Leg PV** (including accrued on default):
\[
\text{Prem} = s \cdot \text{RPV01}
\]

**Risky PV01 (RPV01)**:
\[
\text{RPV01} = \sum_{i} \text{DF}(t_i) \cdot \delta_i \cdot \frac{Q(t_{i-1}) + Q(t_i)}{2} + \text{accrued on default}
\]

**Upfront Points (%)**:
\[
\text{Upfront} = \frac{\text{Prot} - c \cdot \text{RPV01}}{\text{Notional}} \times 100
\]
where \( c \) is the fixed coupon (100 bps for IG, 500 bps for HY).

**Par Spread**: The running spread that sets upfront to zero.

**CS01**: Change in CDS value for a +1 bp parallel shift in the par spread curve (re-bootstrapping required), scaled to $10M notional. Key-rate CS01 computed by shifting individual tenor buckets.

### Z-Spread & CDS-Bond Basis

**Z-Spread**: The constant spread \( z \) over the risk-free discount curve that equates the discounted bond cashflows to the dirty price:
\[
P_{\text{dirty}} = \sum_{i} \frac{CF_i}{(1 + r_i + z)^{\tau_i}}
\]

**CDS-Bond Basis**:
\[
\text{Basis} = \text{CDS Par Spread} - \text{Bond Z-Spread}
\]

- **Negative Basis**: CDS cheaper than bond (buy bond, buy protection)
- **Positive Basis**: Bond cheaper than CDS

## Installation

```bash
git clone https://github.com/PrakharQuant/credit-rv-engine.git
cd credit-rv-engine
pip install -r requirements.txt
```

## Usage

Generate the interactive dashboard:

```bash
python build_site.py
```

This creates `docs/index.html`. Enable GitHub Pages on the `main` branch `/docs` folder, or use the included GitHub Actions workflow for automatic deployment.

Run tests:

```bash
pytest tests/ -v
```

## Dashboard Interpretation

1. **KPI Cards**: Current 5Y metrics for the selected issuer.
2. **Term Structure Panel**: Par spreads, survival probabilities \( Q(t) \), and hazard rate steps.
3. **Basis Time Series**: Historical 5Y CDS vs matched-maturity Z-spread with regime shading.
4. **Dislocation Monitor**: 20D/60D rolling Z-scores of basis and curve slopes with ±2σ bands.
5. **Sensitivity Table**: Key-rate CS01 across the curve for $10M notional.

## Conventions & Assumptions

- Recovery Rate: Configurable, default 40%
- Mid-market pricing (no bid-ask)
- Synthetic multi-issuer historical data for demonstration (CSV/FRED ingestion supported)
- ACT/360 quarterly CDS conventions approximating ISDA Standard Model

## License

MIT License

---

*Built by Prakhar Gupta | [LinkedIn](https://www.linkedin.com/in/prakhar-gupta-5b7250372/) | [@PrakharQuant](https://x.com/PrakharQuant) | bestofprakhar@gmail.com*
