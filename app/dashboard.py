"""Thin, institutional 4-tab Streamlit terminal for Fixed Income Pricing & Risk."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from bond_engine.config import (
    BOND_PRESETS,
    DayCountConvention,
    MarketCurvePreset,
)
from bond_engine.core.bond import Bond
from bond_engine.core.schedule import generate_cashflow_schedule
from bond_engine.portfolio.analytics import BondPortfolio, PortfolioPosition
from bond_engine.portfolio.strategies import (
    analyze_immunization,
    build_duration_matched_barbell,
)
from bond_engine.pricing.callable import (
    analyze_callable_bond,
    callable_price_yield_curve,
    solve_oas,
)
from bond_engine.pricing.curve import YieldCurve
from bond_engine.pricing.ytm import BondPricer
from bond_engine.visualization.plots import (
    plot_barbell_vs_bullet,
    plot_bullet_barbell_scenarios,
    plot_callable_vs_option_free,
    plot_cashflow_macaulay_fulcrum,
    plot_effective_risk_shift,
    plot_horizon_decomposition,
    plot_immunization_curves,
    plot_krd_profile,
    plot_price_yield_convexity,
    plot_yield_curves,
)

st.set_page_config(
    page_title="Fixed Income Pricing, Duration & Convexity Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-density institutional terminal styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1500px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.32rem;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
    }
    div[data-testid="stHorizontalBlock"] > div {
        background: rgba(17, 24, 39, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 8px;
        padding: 0.45rem 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _sync_preset_to_state(preset_name: str) -> None:
    """Populate session state defaults when a benchmark preset is selected."""
    preset = BOND_PRESETS[preset_name]
    st.session_state["active_preset"] = preset_name
    st.session_state["currency"] = preset.currency
    st.session_state["face_value"] = float(preset.face_value)
    st.session_state["coupon_pct"] = float(preset.coupon_rate * 100.0)
    st.session_state["settlement_date"] = preset.settlement_date
    st.session_state["maturity_date"] = preset.maturity_date
    st.session_state["frequency"] = int(preset.frequency)
    st.session_state["day_count"] = preset.day_count.value
    st.session_state["ytm_pct"] = float(preset.default_ytm * 100.0)
    st.session_state["clean_price_input"] = float(preset.face_value)
    st.session_state["is_callable"] = preset.call_price is not None
    st.session_state["call_price"] = (
        float(preset.call_price) if preset.call_price is not None else float(preset.face_value)
    )
    st.session_state["first_call_date"] = (
        preset.first_call_date
        if preset.first_call_date is not None
        else min(
            preset.maturity_date - timedelta(days=365),
            date(
                preset.settlement_date.year + 3,
                preset.settlement_date.month,
                min(preset.settlement_date.day, 28),
            ),
        )
    )


def _init_session_state() -> None:
    if "active_preset" not in st.session_state:
        _sync_preset_to_state("7.18% GOI 2033")
    if "input_mode" not in st.session_state:
        st.session_state["input_mode"] = "YTM → Compute Price"
    if "tree_vol_pct" not in st.session_state:
        st.session_state["tree_vol_pct"] = 15.0


_init_session_state()

st.title("Fixed Income Pricing, Duration & Convexity Engine")
st.caption(
    "Institutional Fixed-Income Analytics Terminal · Exact Schedules, YTM Root-Finding, "
    "Taylor Risk, BDT Callable Trees, Bootstrapped Curves, KRDs & Immunization"
)

# ---------------------------------------------------------------------------
# Sidebar Configuration (Preset Loader + Atomic st.form)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Instrument Parameters")
    preset_names = list(BOND_PRESETS.keys())
    selected_preset = st.selectbox(
        "Benchmark Preset",
        options=preset_names,
        index=preset_names.index(st.session_state["active_preset"]),
        help="Select an Indian G-Sec or US Treasury benchmark to pre-load conventions.",
    )
    if selected_preset != st.session_state["active_preset"]:
        _sync_preset_to_state(selected_preset)
        st.rerun()

    with st.form("bond_config_form"):
        col_cur, col_face = st.columns(2)
        with col_cur:
            currency = st.selectbox(
                "Currency",
                options=["₹", "$"],
                index=0 if st.session_state["currency"] == "₹" else 1,
            )
        with col_face:
            face_options = [100.0, 1000.0]
            default_face_idx = 0 if abs(st.session_state["face_value"] - 100.0) < 1e-6 else 1
            face_value = st.selectbox("Face Value", options=face_options, index=default_face_idx)

        coupon_pct = st.number_input(
            "Coupon Rate (%)",
            min_value=0.0,
            max_value=25.0,
            value=float(st.session_state["coupon_pct"]),
            step=0.05,
            format="%.3f",
        )

        col_s, col_m = st.columns(2)
        with col_s:
            settlement_date = st.date_input(
                "Settlement Date", value=st.session_state["settlement_date"]
            )
        with col_m:
            maturity_date = st.date_input(
                "Maturity Date", value=st.session_state["maturity_date"]
            )

        freq_labels = {
            0: "Zero-Coupon (0)",
            1: "Annual (1)",
            2: "Semi-Annual (2)",
            4: "Quarterly (4)",
        }
        freq_keys = [0, 1, 2, 4]
        frequency = st.selectbox(
            "Coupon Frequency",
            options=freq_keys,
            format_func=lambda k: freq_labels[k],
            index=freq_keys.index(st.session_state["frequency"]),
        )

        dc_options = [dc.value for dc in DayCountConvention]
        day_count_str = st.selectbox(
            "Day-Count Convention",
            options=dc_options,
            index=dc_options.index(st.session_state["day_count"]),
        )

        input_mode = st.radio(
            "Valuation Input Mode",
            options=["YTM → Compute Price", "Price → Solve YTM"],
            index=0 if st.session_state["input_mode"].startswith("YTM") else 1,
        )

        if input_mode == "YTM → Compute Price":
            ytm_pct = st.number_input(
                "Yield to Maturity (%)",
                min_value=-2.0,
                max_value=30.0,
                value=float(st.session_state["ytm_pct"]),
                step=0.05,
                format="%.3f",
            )
            clean_price_input = st.session_state["clean_price_input"]
        else:
            clean_price_input = st.number_input(
                f"Market Clean Price ({currency})",
                min_value=1.0,
                max_value=float(face_value) * 3.0,
                value=float(
                    min(max(st.session_state["clean_price_input"], 1.0), float(face_value) * 2.5)
                ),
                step=0.10,
                format="%.4f",
            )
            ytm_pct = st.session_state["ytm_pct"]

        st.divider()
        is_callable = st.checkbox(
            "Enable Embedded Call Option",
            value=bool(st.session_state["is_callable"]),
        )
        col_cp, col_vol = st.columns(2)
        with col_cp:
            call_price = st.number_input(
                f"Call Price ({currency})",
                min_value=1.0,
                max_value=float(face_value) * 2.0,
                value=float(st.session_state["call_price"]),
                step=0.25,
                format="%.2f",
            )
        with col_vol:
            tree_vol_pct = st.number_input(
                "Rate Vol σ (%)",
                min_value=0.0,
                max_value=60.0,
                value=float(st.session_state["tree_vol_pct"]),
                step=1.0,
                format="%.1f",
            )
        first_call_date = st.date_input(
            "First Call Date",
            value=st.session_state["first_call_date"],
        )

        submitted = st.form_submit_button(
            "Calculate / Update", type="primary", width="stretch"
        )
        if submitted:
            st.session_state["currency"] = currency
            st.session_state["face_value"] = face_value
            st.session_state["coupon_pct"] = coupon_pct
            st.session_state["settlement_date"] = settlement_date
            st.session_state["maturity_date"] = maturity_date
            st.session_state["frequency"] = frequency
            st.session_state["day_count"] = day_count_str
            st.session_state["input_mode"] = input_mode
            st.session_state["ytm_pct"] = ytm_pct
            st.session_state["clean_price_input"] = clean_price_input
            st.session_state["is_callable"] = is_callable
            st.session_state["call_price"] = call_price
            st.session_state["first_call_date"] = first_call_date
            st.session_state["tree_vol_pct"] = tree_vol_pct

# Construct validated Bond object via core engine
effective_coupon = 0.0 if frequency == 0 else coupon_pct / 100.0
try:
    bond = Bond(
        face_value=float(face_value),
        coupon_rate=float(effective_coupon),
        settlement_date=settlement_date,
        maturity_date=maturity_date,
        frequency=int(frequency),
        day_count=DayCountConvention(day_count_str),
        currency=currency,
        name=selected_preset,
        call_price=float(call_price) if is_callable else None,
        first_call_date=first_call_date if is_callable else None,
    )
    pricer = BondPricer(bond)
    if input_mode == "YTM → Compute Price":
        pricing_res = pricer.price(ytm_pct / 100.0)
    else:
        pricing_res = pricer.solve_ytm(clean_price_input, price_type="clean")
    active_ytm = pricing_res.ytm
    risk_metrics = pricer.risk_metrics(active_ytm)
    shock_df = pricer.shock_profile(active_ytm, min_bps=-300, max_bps=300, step_bps=25)
except ValueError as exc:
    st.error(f"Invalid bond configuration: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# 4 Focused Analytical Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1 · Pricing & Duration Intuition",
        "2 · Callable Bonds & Effective Risk",
        "3 · Yield Curve, Z-Spread & KRDs",
        "4 · Portfolio Hedging, Barbell & Immunization",
    ]
)

# === TAB 1: Pricing & Duration Intuition ===
with tab1:
    k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
    k1.metric("Clean Price", f"{currency}{pricing_res.clean_price:,.3f}")
    k2.metric("Dirty Price", f"{currency}{pricing_res.dirty_price:,.3f}")
    k3.metric("Accrued Int.", f"{currency}{pricing_res.accrued_interest:,.4f}")
    k4.metric("YTM", f"{pricing_res.ytm * 100:.3f}%", f"CY {pricing_res.current_yield * 100:.2f}%")
    k5.metric("Macaulay Dur", f"{risk_metrics.macaulay_duration:.3f} Y")
    k6.metric("Modified Dur", f"{risk_metrics.modified_duration:.3f}")
    k7.metric("Convexity", f"{risk_metrics.convexity:.2f}")
    k8.metric("DV01 (1 bp)", f"{currency}{risk_metrics.dv01_analytical:.4f}")

    c_left, c_right = st.columns(2)
    with c_left:
        fig_py = plot_price_yield_convexity(
            shock_df, currency, active_ytm, pricing_res.dirty_price
        )
        st.plotly_chart(fig_py, width="stretch")
    with c_right:
        fig_cf = plot_cashflow_macaulay_fulcrum(
            risk_metrics.cashflow_table,
            risk_metrics.macaulay_duration,
            risk_metrics.modified_duration,
            currency,
        )
        st.plotly_chart(fig_cf, width="stretch")

    with st.expander(
        "Newton-Raphson Solver Trace, Taylor Shock P&L & Cash-Flow PV Table",
        expanded=False,
    ):
        t_col1, t_col2 = st.columns([1, 2])
        with t_col1:
            st.markdown(
                f"**Solver Method:** `{pricing_res.solver_method}` · "
                f"**Iterations:** `{pricing_res.iterations}`"
            )
            trace_df = pd.DataFrame(
                pricing_res.convergence_trace,
                columns=["Iteration", "YTM Estimate", "Dirty Price Error"],
            )
            trace_df["YTM (%)"] = trace_df["YTM Estimate"] * 100.0
            st.dataframe(
                trace_df[["Iteration", "YTM (%)", "Dirty Price Error"]],
                width="stretch",
                hide_index=True,
            )
        with t_col2:
            st.markdown("**Taylor Approximation Shock Profile (±300 bps)**")
            display_shock = shock_df[
                [
                    "shock_bps",
                    "exact_dirty_price",
                    "duration_only_price",
                    "duration_convexity_price",
                    "convexity_gain",
                    "duration_only_error",
                    "duration_convexity_error",
                ]
            ].copy()
            display_shock.columns = [
                "Shock (bps)",
                "Exact Price",
                "Dur-Only",
                "Dur + Conv",
                "Convexity Gain",
                "Dur-Only Err",
                "Dur+Conv Err",
            ]
            st.dataframe(
                display_shock.style.format(
                    {
                        "Shock (bps)": "{:+d}",
                        "Exact Price": "{:.4f}",
                        "Dur-Only": "{:.4f}",
                        "Dur + Conv": "{:.4f}",
                        "Convexity Gain": "{:+.4f}",
                        "Dur-Only Err": "{:+.4f}",
                        "Dur+Conv Err": "{:+.4f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        st.markdown("**Cash-Flow PV Weight & Macaulay Fulcrum Decomposition**")
        cf_disp = risk_metrics.cashflow_table.copy()
        cf_disp["pv_weight"] *= 100.0
        cf_disp.columns = [
            "Payment Date",
            "Time (Yrs)",
            "Cash Flow",
            "Discount Factor",
            "Present Value",
            "PV Weight (%)",
            "Duration Contrib (Yrs)",
        ]
        st.dataframe(
            cf_disp.style.format(
                {
                    "Time (Yrs)": "{:.4f}",
                    "Cash Flow": "{:.2f}",
                    "Discount Factor": "{:.6f}",
                    "Present Value": "{:.4f}",
                    "PV Weight (%)": "{:.2f}%",
                    "Duration Contrib (Yrs)": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

# === TAB 2: Callable Bonds & Effective Risk ===
with tab2:
    sigma = float(st.session_state["tree_vol_pct"]) / 100.0
    if not bond.is_callable:
        st.info(
            "Embedded Call Option is currently disabled in the sidebar. "
            "Showing analysis on a temporary callable overlay (Call = Par, First Call = +3Y), "
            "or select **8.25% Corporate Callable 2032** / enable **Embedded Call Option** "
            "in the sidebar."
        )
        sched_tmp = generate_cashflow_schedule(bond)
        mat_yrs = float(sched_tmp.times[-1])
        fallback_call_date = date(
            bond.settlement_date.year + max(1, int(mat_yrs * 0.45)),
            bond.settlement_date.month,
            min(bond.settlement_date.day, 28),
        )
        if fallback_call_date >= bond.maturity_date:
            fallback_call_date = bond.settlement_date + timedelta(
                days=max(30, (bond.maturity_date - bond.settlement_date).days // 2)
            )
        demo_callable = bond.with_updates(
            call_price=bond.face_value,
            first_call_date=fallback_call_date,
        )
    else:
        demo_callable = bond

    call_res = analyze_callable_bond(demo_callable, active_ytm, volatility=sigma, bump_bps=25.0)
    oas_bps = (
        solve_oas(
            demo_callable,
            call_res.callable_clean_price,
            base_yield=active_ytm,
            volatility=sigma,
        )
        * 1e4
    )

    ck1, ck2, ck3, ck4, ck5, ck6 = st.columns(6)
    ck1.metric("Callable Clean Price", f"{currency}{call_res.callable_clean_price:,.3f}")
    ck2.metric("Option-Free Clean", f"{currency}{call_res.option_free_clean_price:,.3f}")
    ck3.metric("Embedded Call Value", f"{currency}{call_res.embedded_option_value:,.3f}")
    ck4.metric("Effective Duration", f"{call_res.effective_duration:.3f}")
    ck5.metric(
        "Effective Convexity",
        f"{call_res.effective_convexity:.2f}",
        "Negative Convexity" if call_res.effective_convexity < 0 else "Positive Convexity",
        delta_color="inverse" if call_res.effective_convexity < 0 else "normal",
    )
    ck6.metric("Model OAS (vs Base)", f"{oas_bps:+.1f} bps")

    y_low = max(0.015, active_ytm - 0.045)
    y_high = active_ytm + 0.045
    sweep_grid = np.linspace(y_low, y_high, 21)
    sweep_df = callable_price_yield_curve(
        demo_callable, sweep_grid, volatility=sigma, bump_bps=25.0
    )

    cc_left, cc_right = st.columns(2)
    with cc_left:
        st.plotly_chart(
            plot_callable_vs_option_free(
                sweep_df, currency, demo_callable.coupon_rate, demo_callable.call_price
            ),
            width="stretch",
        )
    with cc_right:
        st.plotly_chart(plot_effective_risk_shift(sweep_df), width="stretch")

# === TAB 3: Yield Curve, Z-Spread & Key Rate Durations ===
with tab3:
    default_curve_idx = 0 if currency == "₹" else 1
    ctrl_1, ctrl_2, ctrl_3 = st.columns([2, 1, 2])
    with ctrl_1:
        curve_choice = st.selectbox(
            "Sovereign Benchmark Curve",
            options=[MarketCurvePreset.INDIA_GSEC.value, MarketCurvePreset.US_TREASURY.value],
            index=default_curve_idx,
        )
    with ctrl_2:
        interp_choice = st.selectbox("Interpolation", options=["cubic", "linear"], index=0)
    with ctrl_3:
        twist_preset = st.selectbox(
            "Non-Parallel Twist Scenario",
            options=[
                "Custom Sliders",
                "Bear Steepener (+0 / +50 / +100 bps)",
                "Bull Flattener (0 / -50 / -100 bps)",
                "Positive Butterfly (+50 / -25 / +50 bps)",
            ],
            index=1,
        )

    curve = YieldCurve.from_preset(curve_choice, interpolation=interp_choice)  # type: ignore[arg-type]
    curve_df = curve.to_dataframe()
    z_spread = curve.solve_z_spread(bond, pricing_res.clean_price, price_type="clean")
    krd_report = curve.key_rate_durations(bond, z_spread=z_spread)

    zk1, zk2, zk3, zk4, zk5 = st.columns(5)
    zk1.metric("Z-Spread (vs Curve)", f"{z_spread * 1e4:+.2f} bps")
    zk2.metric("Curve Fair Clean (0 bp)", f"{currency}{curve.clean_price(bond):,.3f}")
    zk3.metric("Σ Key Rate Durations", f"{krd_report.sum_krds:.4f}")
    zk4.metric("Parallel Eff. Duration", f"{krd_report.effective_duration_parallel:.4f}")
    zk5.metric(
        "KRD Sum Residual",
        f"{abs(krd_report.sum_krds - krd_report.effective_duration_parallel):.2e}",
    )

    yc_left, yc_right = st.columns(2)
    with yc_left:
        st.plotly_chart(plot_yield_curves(curve_df, curve_choice), width="stretch")
    with yc_right:
        st.plotly_chart(plot_krd_profile(krd_report), width="stretch")

    st.markdown("**Non-Parallel Curve Twist Scenario Simulator**")
    if twist_preset.startswith("Bear Steepener"):
        default_shifts = {1.0: 0, 2.0: 10, 5.0: 25, 10.0: 50, 20.0: 80, 30.0: 100}
    elif twist_preset.startswith("Bull Flattener"):
        default_shifts = {1.0: 0, 2.0: -10, 5.0: -30, 10.0: -50, 20.0: -80, 30.0: -100}
    elif twist_preset.startswith("Positive Butterfly"):
        default_shifts = {1.0: 50, 2.0: 25, 5.0: -25, 10.0: -25, 20.0: 25, 30.0: 50}
    else:
        default_shifts = {1.0: -25, 2.0: -10, 5.0: 0, 10.0: 25, 20.0: 40, 30.0: 50}

    shift_cols = st.columns(6)
    user_shifts: dict[float, float] = {}
    for idx_t, tenor_k in enumerate([1.0, 2.0, 5.0, 10.0, 20.0, 30.0]):
        with shift_cols[idx_t]:
            user_shifts[tenor_k] = float(
                st.slider(
                    f"{int(tenor_k)}Y Shift (bps)",
                    min_value=-150,
                    max_value=150,
                    value=int(default_shifts[tenor_k]),
                    step=5,
                    key=f"twist_{int(tenor_k)}_{twist_preset}",
                )
            )

    twist_res = curve.scenario_reprice(bond, user_shifts, z_spread=z_spread)
    krd_pred_pct = -sum(
        krd * (user_shifts[float(t)] * 1e-4)
        for t, krd in zip(krd_report.key_tenors, krd_report.krds, strict=True)
    )
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Base Dirty Price", f"{currency}{twist_res['base_dirty_price']:,.3f}")
    sc2.metric("Twist Shocked Dirty", f"{currency}{twist_res['shocked_dirty_price']:,.3f}")
    sc3.metric(
        "Exact Twist P&L",
        f"{currency}{twist_res['pnl']:+,.3f}",
        f"{twist_res['pct_change'] * 100:+.2f}%",
    )
    sc4.metric("KRD 1st-Order Predicted Return", f"{krd_pred_pct * 100:+.2f}%")

# === TAB 4: Portfolio Hedging, Barbell & Immunization ===
with tab4:
    st.subheader("A · Duration-Matched Bullet vs. Barbell Strategy Lab")
    lab_market = st.radio(
        "Strategy Lab Market",
        options=["Indian G-Sec (₹)", "US Treasury ($)"],
        index=0 if currency == "₹" else 1,
        horizontal=True,
    )

    if lab_market.startswith("Indian"):
        lab_cur = "₹"
        short_b = Bond(
            face_value=100.0,
            coupon_rate=0.0685,
            settlement_date=bond.settlement_date,
            maturity_date=date(bond.settlement_date.year + 2, 12, 11),
            frequency=2,
            day_count=DayCountConvention.THIRTY_360,
            currency="₹",
            name="6.85% GOI 2Y",
        )
        bullet_b = Bond.from_preset("7.10% GOI 2034", settlement_date=bond.settlement_date)
        long_b = Bond.from_preset("7.30% GOI 2053", settlement_date=bond.settlement_date)
        s_ytm, b_ytm, l_ytm = 0.0685, 0.0718, 0.0732
    else:
        lab_cur = "$"
        short_b = Bond.from_preset("4.25% UST 2Y", settlement_date=bond.settlement_date)
        bullet_b = Bond.from_preset("4.375% UST 10Y", settlement_date=bond.settlement_date)
        long_b = Bond.from_preset("4.625% UST 30Y", settlement_date=bond.settlement_date)
        s_ytm, b_ytm, l_ytm = 0.0425, 0.04375, 0.04625

    bb_comp = build_duration_matched_barbell(
        short_bond=short_b,
        short_ytm=s_ytm,
        bullet_bond=bullet_b,
        bullet_ytm=b_ytm,
        long_bond=long_b,
        long_ytm=l_ytm,
        target_market_value=1_000_000.0,
    )

    bk1, bk2, bk3, bk4, bk5, bk6 = st.columns(6)
    bk1.metric(
        "Barbell Weights (2Y / 30Y)",
        f"{bb_comp.weight_short * 100:.1f}% / {bb_comp.weight_long * 100:.1f}%",
    )
    bk2.metric("Matched Mod. Duration", f"{bb_comp.barbell_duration:.3f}")
    bk3.metric("Bullet Convexity", f"{bb_comp.bullet_convexity:.2f}")
    bk4.metric(
        "Barbell Convexity",
        f"{bb_comp.barbell_convexity:.2f}",
        f"+{bb_comp.convexity_advantage:.2f} Advantage",
    )
    bk5.metric("Barbell YTM", f"{bb_comp.barbell_ytm*100:.3f}%")
    bk6.metric("Yield Pickup / Give-up", f"{bb_comp.yield_giveup_bps:+.1f} bps")

    bb_left, bb_right = st.columns(2)
    with bb_left:
        st.plotly_chart(
            plot_barbell_vs_bullet(bb_comp.parallel_stress_df), width="stretch"
        )
    with bb_right:
        st.plotly_chart(
            plot_bullet_barbell_scenarios(bb_comp.curve_scenarios_df),
            width="stretch",
        )

    st.divider()
    st.subheader("B · Multi-Bond Portfolio & DV01-Neutral Hedge Ratio Calculator")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        n1 = st.number_input("2Y Leg Notional", value=400_000.0, step=50_000.0, format="%.0f")
    with p_col2:
        n2 = st.number_input("10Y Leg Notional", value=600_000.0, step=50_000.0, format="%.0f")
    with p_col3:
        n3 = st.number_input("Long Bond Notional", value=300_000.0, step=50_000.0, format="%.0f")
    with p_col4:
        hedge_choice = st.selectbox(
            "Hedge Instrument",
            options=[bullet_b.name, short_b.name, long_b.name],
            index=0,
        )

    portfolio = BondPortfolio(
        [
            PortfolioPosition(bond=short_b, notional=n1, ytm=s_ytm),
            PortfolioPosition(bond=bullet_b, notional=n2, ytm=b_ytm),
            PortfolioPosition(bond=long_b, notional=n3, ytm=l_ytm),
        ]
    )
    hedge_map = {
        short_b.name: (short_b, s_ytm),
        bullet_b.name: (bullet_b, b_ytm),
        long_b.name: (long_b, l_ytm),
    }
    h_bond, h_ytm = hedge_map[hedge_choice]
    hedge_res = portfolio.compute_dv01_hedge(h_bond, h_ytm)
    p_sum = portfolio.summary

    pk1, pk2, pk3, pk4, pk5, pk6 = st.columns(6)
    pk1.metric("Portfolio Market Value", f"{lab_cur}{p_sum.total_market_value:,.0f}")
    pk2.metric("Portfolio Mod. Dur", f"{p_sum.modified_duration:.3f}")
    pk3.metric("Portfolio DV01", f"{lab_cur}{p_sum.total_dv01:,.2f}")
    pk4.metric("DV01-Wtd YTM", f"{p_sum.dv01_weighted_ytm * 100:.3f}%")
    pk5.metric("Hedge Notional", f"{lab_cur}{hedge_res.hedge_notional:,.0f}")
    pk6.metric("Hedged Residual DV01", f"{lab_cur}{hedge_res.hedged_residual_dv01:.2e}")

    st.dataframe(
        hedge_res.stress_test_df.style.format(
            {
                "shock_bps": "{:+.0f}",
                "unhedged_pnl": f"{lab_cur}{{:,.2f}}",
                "hedge_pnl": f"{lab_cur}{{:,.2f}}",
                "hedged_net_pnl": f"{lab_cur}{{:,.2f}}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("C · Horizon Return & Redington Immunization Engine")
    sched_imm = generate_cashflow_schedule(bond)
    max_h = float(sched_imm.times[-1])
    min_h = min(0.5, round(max_h * 0.25, 2))
    max_slider_h = max(round(max_h, 2), min_h + 0.25)
    default_h = float(np.clip(risk_metrics.macaulay_duration, min_h, max_slider_h))
    horizon_slider = st.slider(
        f"Holding Horizon H (Years) — D_Mac = {risk_metrics.macaulay_duration:.2f}Y",
        min_value=min_h,
        max_value=max_slider_h,
        value=round(default_h, 2),
        step=0.25,
    )
    imm_profile = analyze_immunization(bond, active_ytm, min(horizon_slider, max_h))

    im_left, im_right = st.columns(2)
    with im_left:
        st.plotly_chart(plot_immunization_curves(imm_profile), width="stretch")
    with im_right:
        st.plotly_chart(
            plot_horizon_decomposition(
                imm_profile.single_horizon_df,
                currency,
                imm_profile.initial_dirty_price,
                horizon_slider,
            ),
            width="stretch",
        )
