# Fixed Income Pricing, Duration & Convexity Engine

[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-0EA5E9?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black)](pyproject.toml)
[![Streamlit App](https://img.shields.io/badge/Terminal-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](app/dashboard.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](pyproject.toml)

An institutional-grade quantitative fixed-income library (`src/bond_engine`) and interactive 4-tab Streamlit analytics terminal (`app/dashboard.py`) for exact coupon scheduling, analytical bond pricing, custom numerical YTM root-finding, Taylor risk approximation, binomial short-rate callable valuation, zero-curve bootstrapping, Key Rate Durations (KRDs), DV01-neutral hedging, Bullet vs. Barbell strategy construction, and Redington horizon immunization.

---

## Architecture

The codebase strictly separates quantitative modeling from presentation—**zero fixed-income math resides in the UI layer**.

```text
bond-yield-risk-engine/
├── .github/workflows/ci.yml            # GitHub Actions CI: ruff check . & pytest -v
├── src/bond_engine/
│   ├── __init__.py                     # Exposes Bond, BondPricer, YieldCurve, BondPortfolio
│   ├── config.py                       # DayCountConvention, Indian G-Sec & US Treasury presets
│   ├── core/
│   │   ├── daycount.py                 # 30/360 (Bond Basis), ACT/ACT ICMA, ACT/365, ACT/360
│   │   ├── schedule.py                 # Backward coupon schedules, fractional t_i & accrued interest
│   │   └── bond.py                     # Immutable Bond dataclass (fixed, zero-coupon, callable)
│   ├── pricing/
│   │   ├── ytm.py                      # Dirty/clean pricing + custom Newton-Raphson & Brent YTM solver
│   │   ├── risk.py                     # Macaulay, Modified, DV01, Convexity & Taylor error engine
│   │   ├── callable.py                 # Arrow-Debreu BDT binomial tree for Effective Dur/Conv & OAS
│   │   └── curve.py                    # Par-to-zero bootstrapping, forwards, Z-spread & KRDs
│   ├── portfolio/
│   │   ├── analytics.py                # Multi-bond aggregation & DV01-neutral hedge sizing
│   │   └── strategies.py               # Duration-matched Barbell vs. Bullet & Immunization engine
│   └── visualization/
│       └── plots.py                    # Dark-theme Plotly builders (hovermode="x unified")
├── app/dashboard.py                    # Thin 4-tab Streamlit terminal with st.form sidebar
├── notebooks/
│   └── fixed_income_case_study.ipynb   # Executed Indian G-Sec curve, KRD & Barbell study
├── tests/                              # 59 deterministic unit tests verifying mathematical invariants
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Duration Explained Properly

Fixed-income risk is frequently taught as four disconnected formulas. In reality, they form a unified hierarchy from cash-flow geometry to non-parallel term-structure decomposition:

1. **Macaulay Duration ($D_{\text{Mac}}$) — The Cash-Flow Center of Mass (Fulcrum)**
   Imagine placing each cash flow's present value $PV(CF_i)$ along a timeline $[0, T]$. Macaulay Duration is the exact **balance point (fulcrum)** in years:
   $$D_{\text{Mac}} = \sum_{i=1}^{N} t_i \cdot \frac{PV(CF_i)}{P_{\text{dirty}}}$$
   - For a zero-coupon bond maturing at $T$, 100% of weight sits at $T$, so $D_{\text{Mac}} = T$.
   - For a coupon bond, coupons pull the center of mass earlier ($D_{\text{Mac}} < T$).
   - **Immunization link**: Setting holding horizon $H = D_{\text{Mac}}$ balances opposing price risk and coupon-reinvestment risk to first order, locking in at least the initial YTM across parallel shifts.

2. **Modified Duration ($D_{\text{Mod}}$) & DV01 — First-Order Slope**
   Modified Duration converts the time fulcrum $D_{\text{Mac}}$ into the **tangent slope** of the price–yield curve:
   $$D_{\text{Mod}} = \frac{D_{\text{Mac}}}{1 + y/m} = -\frac{1}{P_{\text{dirty}}}\frac{dP_{\text{dirty}}}{dy}, \qquad \text{DV01} = -\frac{dP_{\text{dirty}}}{dy} \times 10^{-4}$$
   Because the price–yield relationship of an option-free bond is strictly convex, the tangent line always underestimates the bond's true price when yields move sharply ($\pm 200\text{–}300\text{ bps}$).

3. **Effective Duration ($D_{\text{eff}}$) & Negative Convexity — When Cash Flows Depend on Rates**
   Analytical $D_{\text{Mac}}$ assumes fixed cash flows $\{CF_i\}$. For a **callable bond**, when rates drop below the coupon rate, the issuer exercises the call option, truncating upside price appreciation and flipping curvature to **negative convexity** ($C_{\text{eff}} < 0$). Effective Duration and Effective Convexity reprice on a calibrated binomial short-rate tree under parallel curve bumps $\pm \Delta y$:
   $$D_{\text{eff}} = \frac{P_{-} - P_{+}}{2 \, P_0 \, \Delta y}, \qquad C_{\text{eff}} = \frac{P_{+} + P_{-} - 2 P_0}{P_0 \, (\Delta y)^2}$$

4. **Key Rate Durations ($\text{KRD}_k$) — Localized Curve Twist Exposure**
   Modified and Effective Duration assume parallel yield shifts ($\Delta y$ constant across all maturities). Real yield curves steepen, flatten, and twist. Key Rate Durations bump individual zero-curve pillars $K_k \in \{1\text{Y}, 2\text{Y}, 5\text{Y}, 10\text{Y}, 20\text{Y}, 30\text{Y}\}$ using triangular tent functions $\phi_k(t)$ satisfying the partition of unity $\sum_k \phi_k(t) \equiv 1$, yielding the additive invariant:
   $$\sum_{k} \text{KRD}_k \approx D_{\text{eff}}^{\text{parallel}}$$

---

## Core Mathematical Equations

- **Dirty Price & Analytical Derivative**:
  $$P_{\text{dirty}}(y) = \sum_{i=1}^{N} \frac{CF_i}{(1 + y/m)^{m t_i}}, \qquad \frac{dP_{\text{dirty}}}{dy} = -\sum_{i=1}^{N} t_i \, CF_i \, (1 + y/m)^{-m t_i - 1}$$
- **Analytical Convexity & Second-Order Taylor Approximation**:
  $$C = \frac{1}{P_{\text{dirty}}(1 + y/m)^2} \sum_{i=1}^{N} t_i \left(t_i + \frac{1}{m}\right) \frac{CF_i}{(1 + y/m)^{m t_i}}, \qquad \frac{\Delta P}{P} \approx -D_{\text{Mod}}\Delta y + \frac{1}{2} C (\Delta y)^2$$
- **Par-to-Zero Curve Bootstrapping**:
  $$DF(t_j) = \frac{1 - \frac{c_j}{m}\sum_{k=1}^{j-1} DF(t_k)}{1 + \frac{c_j}{m}}, \qquad z(t_j) = m\left(DF(t_j)^{-1/(m t_j)} - 1\right)$$
- **Z-Spread Solver**:
  $$\sum_{i=1}^{N} \frac{CF_i}{\left(1 + \frac{z(t_i) + s}{m}\right)^{m t_i}} = P_{\text{dirty}}^{\text{mkt}}$$
- **Duration-Matched Barbell Weights**:
  $$w_{\text{short}} = \frac{D_{\text{long}} - D_{\text{bullet}}}{D_{\text{long}} - D_{\text{short}}}, \qquad w_{\text{long}} = 1 - w_{\text{short}}$$

---

## Python API Quickstart

```python
from bond_engine import (
    BOND_PRESETS,
    Bond,
    BondPortfolio,
    BondPricer,
    MarketCurvePreset,
    PortfolioPosition,
    YieldCurve,
)
from bond_engine.pricing.callable import analyze_callable_bond
from bond_engine.portfolio.strategies import build_duration_matched_barbell

# 1. Price & solve YTM for Indian G-Sec 7.18% GOI 2033
bond = Bond.from_preset("7.18% GOI 2033")
pricer = BondPricer(bond)
pricing = pricer.solve_ytm(99.50, price_type="clean")
risk = pricer.risk_metrics(pricing.ytm)
print(f"YTM: {pricing.ytm:.4%} | ModDur: {risk.modified_duration:.3f} | Convexity: {risk.convexity:.2f}")

# 2. Bootstrap sovereign curve, solve Z-spread & compute Key Rate Durations
curve = YieldCurve.from_preset(MarketCurvePreset.INDIA_GSEC, interpolation="cubic")
z_spread = curve.solve_z_spread(bond, pricing.clean_price)
krds = curve.key_rate_durations(bond, z_spread=z_spread)
print(f"Z-Spread: {z_spread*1e4:+.2f} bps | Sum(KRD): {krds.sum_krds:.4f} vs EffDur: {krds.effective_duration_parallel:.4f}")

# 3. Evaluate callable bond negative convexity via BDT short-rate tree
callable_bond = Bond.from_preset("8.25% Corporate Callable 2032")
call_res = analyze_callable_bond(callable_bond, yield_rate=0.065, volatility=0.15)
print(f"Callable Clean: {call_res.callable_clean_price:.3f} | EffConv: {call_res.effective_convexity:.2f}")

# 4. Duration-matched 2Y + 30Y US Treasury Barbell vs. 10Y Bullet
comp = build_duration_matched_barbell(
    short_bond=Bond.from_preset("4.25% UST 2Y"),
    short_ytm=BOND_PRESETS["4.25% UST 2Y"].default_ytm,
    bullet_bond=Bond.from_preset("4.375% UST 10Y"),
    bullet_ytm=BOND_PRESETS["4.375% UST 10Y"].default_ytm,
    long_bond=Bond.from_preset("4.625% UST 30Y"),
    long_ytm=BOND_PRESETS["4.625% UST 30Y"].default_ytm,
)
print(f"Barbell Convexity: {comp.barbell_convexity:.2f} vs Bullet: {comp.bullet_convexity:.2f}")
```

---

## Local Setup, Testing & Deployment

### 1. Local Installation
```bash
git clone https://github.com/<your-username>/bond-yield-risk-engine.git
cd bond-yield-risk-engine
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Linter & Deterministic Unit Tests
```bash
ruff check .
pytest -v
```
Verified invariants across all 59 unit tests:
- Exact day-count fractions across `30/360`, `ACT/ACT (ICMA)`, `ACT/365`, and `ACT/360`.
- Par bond YTM equals coupon rate within `1e-9` and Price $\to$ YTM $\to$ Price round-trip error $< 10^{-10}$.
- Zero-coupon Macaulay Duration equals maturity $T$ within `1e-9`.
- Analytical Modified Duration and Convexity match central finite differences within `1e-5` (relative/absolute).
- Callable bond price $\le$ option-free price with negative effective convexity when deep in-the-money.
- Sum of Key Rate Durations matches parallel Effective Duration within `1e-3`.
- DV01-neutral hedge residual DV01 $\approx 0$ and duration-matched Barbell convexity strictly exceeds Bullet convexity.

### 3. Launch the Interactive Streamlit Terminal
```bash
streamlit run app/dashboard.py
```

### 4. Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (the included `requirements.txt` installs runtime dependencies and the local `bond_engine` package via `.`).
2. Visit [share.streamlit.io](https://share.streamlit.io), select your repository and branch, and set **Main file path** to `app/dashboard.py`.
3. Click **Deploy**.
