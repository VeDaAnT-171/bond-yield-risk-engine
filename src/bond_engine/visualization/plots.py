"""Reusable institutional dark-theme Plotly chart builders."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bond_engine.portfolio.strategies import ImmunizationProfile
from bond_engine.pricing.curve import KeyRateDurationReport

_BG_DARK = "#0B1120"
_PANEL_DARK = "#111827"
_GRID_COLOR = "rgba(148, 163, 184, 0.14)"
_TEXT_COLOR = "#E2E8F0"
_MUTED_TEXT = "#94A3B8"

_CYAN = "#38BDF8"
_AMBER = "#F59E0B"
_EMERALD = "#10B981"
_ROSE = "#F43F5E"
_VIOLET = "#A78BFA"
_SLATE = "#64748B"


def _apply_terminal_layout(
    fig: go.Figure,
    *,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 420,
) -> go.Figure:
    """Apply consistent dark-terminal styling and unified hover mode."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_TEXT_COLOR), x=0.01),
        paper_bgcolor=_BG_DARK,
        plot_bgcolor=_PANEL_DARK,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=_TEXT_COLOR),
        hovermode="x unified",
        height=height,
        margin=dict(l=52, r=24, t=48, b=46),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(17, 24, 39, 0.7)",
            font=dict(size=11),
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
            showline=True,
            linecolor="rgba(148, 163, 184, 0.25)",
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
            showline=True,
            linecolor="rgba(148, 163, 184, 0.25)",
        ),
    )
    return fig


def plot_price_yield_convexity(
    shock_df: pd.DataFrame,
    currency: str,
    base_ytm: float,
    base_dirty_price: float,
) -> go.Figure:
    """Plot Exact Price vs. Duration Tangent Line vs. Duration + Convexity Curve."""
    x_ytm_pct = shock_df["shocked_ytm"] * 100.0
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_ytm_pct,
            y=shock_df["duration_only_price"],
            mode="lines",
            name="Duration-Only (Linear)",
            line=dict(color=_AMBER, width=2, dash="dash"),
            customdata=shock_df["shock_bps"],
            hovertemplate=(
                "Yield: %{x:.2f}% (%{customdata:+d} bps)<br>"
                f"Duration-Only: {currency}%{{y:,.3f}}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_ytm_pct,
            y=shock_df["exact_dirty_price"],
            mode="lines",
            name="Exact Repriced (Convexity Gap Shaded)",
            line=dict(color=_CYAN, width=3),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
            customdata=shock_df["convexity_gain"],
            hovertemplate=(
                f"Exact Price: {currency}%{{y:,.3f}}<br>"
                f"Convexity Gain: {currency}%{{customdata:,.3f}}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_ytm_pct,
            y=shock_df["duration_convexity_price"],
            mode="lines",
            name="Duration + Convexity (Taylor 2nd Order)",
            line=dict(color=_EMERALD, width=2, dash="dot"),
            hovertemplate=f"Dur + Conv: {currency}%{{y:,.3f}}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[base_ytm * 100.0],
            y=[base_dirty_price],
            mode="markers",
            name="Current Valuation",
            marker=dict(color=_ROSE, size=9, line=dict(width=1.5, color="#FFFFFF")),
            hovertemplate=f"Base: %{{x:.2f}}% → {currency}%{{y:,.3f}}<extra></extra>",
        )
    )

    fig.add_vline(
        x=base_ytm * 100.0,
        line_width=1,
        line_dash="dot",
        line_color=_MUTED_TEXT,
    )

    return _apply_terminal_layout(
        fig,
        title="Price–Yield Curve & Convexity Approximation Gap (±300 bps)",
        xaxis_title="Yield to Maturity (%)",
        yaxis_title=f"Dirty Price ({currency})",
    )


def plot_cashflow_macaulay_fulcrum(
    cf_table: pd.DataFrame,
    macaulay_duration: float,
    modified_duration: float,
    currency: str,
) -> go.Figure:
    """Plot discounted cash-flow PV bars with a vertical Macaulay fulcrum marker."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=cf_table["time_years"],
            y=cf_table["cash_flow"],
            name="Undiscounted Cash Flow",
            marker=dict(color="rgba(100, 116, 139, 0.30)", line=dict(color=_SLATE, width=1)),
            hovertemplate=f"Time: %{{x:.2f}}Y<br>Cash Flow: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Bar(
            x=cf_table["time_years"],
            y=cf_table["pv"],
            name="Present Value (PV)",
            marker=dict(color=_CYAN, opacity=0.88),
            customdata=cf_table["pv_weight"] * 100.0,
            hovertemplate=(
                f"PV: {currency}%{{y:,.2f}} (%{{customdata:.2f}}% weight)<extra></extra>"
            ),
        )
    )

    fig.update_layout(barmode="overlay")

    fig.add_vline(
        x=macaulay_duration,
        line_width=2.5,
        line_dash="dash",
        line_color=_AMBER,
        annotation_text=f"Fulcrum D_Mac = {macaulay_duration:.2f}Y",
        annotation_position="top right",
        annotation_font=dict(color=_AMBER, size=11),
    )
    fig.add_vline(
        x=modified_duration,
        line_width=1.5,
        line_dash="dot",
        line_color=_EMERALD,
        annotation_text=f"D_Mod = {modified_duration:.2f}Y",
        annotation_position="top left",
        annotation_font=dict(color=_EMERALD, size=11),
    )

    return _apply_terminal_layout(
        fig,
        title="Cash-Flow PV Distribution & Macaulay Duration Fulcrum",
        xaxis_title="Time to Cash Flow (Years)",
        yaxis_title=f"Cash Flow / PV ({currency})",
    )


def plot_callable_vs_option_free(
    sweep_df: pd.DataFrame,
    currency: str,
    coupon_rate: float,
    call_price: float | None,
) -> go.Figure:
    """Compare Option-Free vs. Callable price-yield curves showing price compression."""
    x_pct = sweep_df["yield_pct"]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["option_free_clean_price"],
            mode="lines",
            name="Option-Free Clean Price",
            line=dict(color=_CYAN, width=2.5, dash="dash"),
            hovertemplate=f"Option-Free: {currency}%{{y:,.3f}}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["callable_clean_price"],
            mode="lines",
            name="Callable Clean Price (Option Value Shaded)",
            line=dict(color=_ROSE, width=3),
            fill="tonexty",
            fillcolor="rgba(244, 63, 94, 0.16)",
            customdata=sweep_df["embedded_option_value"],
            hovertemplate=(
                f"Callable: {currency}%{{y:,.3f}}<br>"
                f"Embedded Option: {currency}%{{customdata:,.3f}}<extra></extra>"
            ),
        )
    )

    if call_price is not None:
        fig.add_hline(
            y=call_price,
            line_width=1.5,
            line_dash="dot",
            line_color=_AMBER,
            annotation_text=f"Call Strike = {currency}{call_price:.2f}",
            annotation_position="bottom left",
            annotation_font=dict(color=_AMBER, size=11),
        )

    fig.add_vline(
        x=coupon_rate * 100.0,
        line_width=1,
        line_dash="dot",
        line_color=_MUTED_TEXT,
        annotation_text=f"Coupon = {coupon_rate * 100:.2f}%",
        annotation_position="top right",
        annotation_font=dict(color=_MUTED_TEXT, size=11),
    )

    return _apply_terminal_layout(
        fig,
        title="Callable vs. Option-Free Price–Yield Curve (Price Compression)",
        xaxis_title="Market Yield (%)",
        yaxis_title=f"Clean Price ({currency})",
    )


def plot_effective_risk_shift(sweep_df: pd.DataFrame) -> go.Figure:
    """Plot Effective Duration and Effective Convexity shifts across yield regimes."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Effective Duration Shift",
            "Effective Convexity (Negative Zone Below Zero)",
        ),
    )
    x_pct = sweep_df["yield_pct"]

    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["option_free_duration"],
            mode="lines",
            name="Option-Free Duration",
            line=dict(color=_CYAN, width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["effective_duration"],
            mode="lines",
            name="Callable Effective Duration",
            line=dict(color=_AMBER, width=2.8),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["option_free_convexity"],
            mode="lines",
            name="Option-Free Convexity",
            line=dict(color=_EMERALD, width=2, dash="dash"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=sweep_df["effective_convexity"],
            mode="lines",
            name="Callable Effective Convexity",
            line=dict(color=_ROSE, width=2.8),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_width=1.2, line_color=_MUTED_TEXT, row=2, col=1)

    _apply_terminal_layout(
        fig,
        title="Effective Duration & Negative Convexity Regime Shift",
        xaxis_title="Market Yield (%)",
        yaxis_title="Duration (Yrs)",
        height=440,
    )
    fig.update_yaxes(title_text="Duration (Yrs)", row=1, col=1, gridcolor=_GRID_COLOR)
    fig.update_yaxes(title_text="Convexity", row=2, col=1, gridcolor=_GRID_COLOR)
    fig.update_xaxes(gridcolor=_GRID_COLOR)
    return fig


def plot_yield_curves(curve_df: pd.DataFrame, curve_title: str) -> go.Figure:
    """Plot Par Yield, Bootstrapped Zero Spot, and Forward Yield Curves."""
    fig = go.Figure()
    x_t = curve_df["tenor_years"]

    fig.add_trace(
        go.Scatter(
            x=x_t,
            y=curve_df["par_yield"] * 100.0,
            mode="lines+markers",
            name="Par Yield Curve",
            line=dict(color=_AMBER, width=2.2),
            marker=dict(size=6),
            hovertemplate="Par: %{y:.3f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_t,
            y=curve_df["zero_rate"] * 100.0,
            mode="lines+markers",
            name="Bootstrapped Zero (Spot) Curve",
            line=dict(color=_CYAN, width=2.8),
            marker=dict(size=6),
            hovertemplate="Zero Spot: %{y:.3f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_t,
            y=curve_df["forward_6m"] * 100.0,
            mode="lines",
            name="6M Implied Forward Curve",
            line=dict(color=_VIOLET, width=2.2, dash="dot"),
            hovertemplate="6M Fwd: %{y:.3f}%<extra></extra>",
        )
    )

    return _apply_terminal_layout(
        fig,
        title=f"{curve_title}: Par, Zero-Spot & Forward Term Structure",
        xaxis_title="Maturity Tenor (Years)",
        yaxis_title="Annualized Yield (%)",
    )


def plot_krd_profile(report: KeyRateDurationReport) -> go.Figure:
    """Plot Key Rate Duration exposure bars across benchmark curve pillars."""
    df = report.to_dataframe()
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=df["tenor_label"],
            y=df["krd"],
            name="Key Rate Duration",
            marker=dict(color=_CYAN, opacity=0.9),
            text=[f"{val:.3f}" for val in df["krd"]],
            textposition="outside",
            customdata=df["share_pct"],
            hovertemplate="Tenor: %{x}<br>KRD: %{y:.4f} (%{customdata:.1f}% share)<extra></extra>",
        )
    )

    fig.add_annotation(
        x=0.02,
        y=0.95,
        xref="paper",
        yref="paper",
        showarrow=False,
        align="left",
        bgcolor="rgba(15, 23, 42, 0.85)",
        bordercolor="rgba(56, 189, 248, 0.4)",
        borderwidth=1,
        text=(
            f"Σ KRD = {report.sum_krds:.4f}<br>"
            f"D_eff (Parallel) = {report.effective_duration_parallel:.4f}"
        ),
        font=dict(size=11, color=_TEXT_COLOR),
    )

    return _apply_terminal_layout(
        fig,
        title="Key Rate Duration (KRD) Exposure Profile",
        xaxis_title="Key Rate Tenor Pillar",
        yaxis_title="Key Rate Duration (Years)",
    )


def plot_barbell_vs_bullet(parallel_df: pd.DataFrame) -> go.Figure:
    """Plot duration-matched Barbell vs. Bullet return across parallel yield shifts."""
    fig = go.Figure()
    x_bps = parallel_df["shock_bps"]

    fig.add_trace(
        go.Scatter(
            x=x_bps,
            y=parallel_df["bullet_return_pct"],
            mode="lines",
            name="Bullet Portfolio Return (%)",
            line=dict(color=_AMBER, width=2.4, dash="dash"),
            hovertemplate="Shock: %{x:+.0f} bps<br>Bullet: %{y:+.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_bps,
            y=parallel_df["barbell_return_pct"],
            mode="lines",
            name="Barbell Portfolio Return (%) — Convexity Edge",
            line=dict(color=_EMERALD, width=3),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.15)",
            customdata=parallel_df["barbell_return_pct"] - parallel_df["bullet_return_pct"],
            hovertemplate=(
                "Barbell: %{y:+.2f}%<br>"
                "Convexity Outperformance: %{customdata:+.3f}%<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.0, line_width=1, line_color=_MUTED_TEXT)
    fig.add_vline(x=0.0, line_width=1, line_color=_MUTED_TEXT)

    return _apply_terminal_layout(
        fig,
        title="Duration-Matched Barbell vs. Bullet: Parallel Yield Shock P&L",
        xaxis_title="Parallel Yield Shift (bps)",
        yaxis_title="Total Return (%)",
    )


def plot_bullet_barbell_scenarios(scenarios_df: pd.DataFrame) -> go.Figure:
    """Plot grouped bar chart comparing Bullet and Barbell across curve twist scenarios."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=scenarios_df["scenario"],
            y=scenarios_df["bullet_return_pct"],
            name="Bullet",
            marker=dict(color=_AMBER),
            hovertemplate="Bullet: %{y:+.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=scenarios_df["scenario"],
            y=scenarios_df["barbell_return_pct"],
            name="Barbell",
            marker=dict(color=_EMERALD),
            hovertemplate="Barbell: %{y:+.2f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.add_hline(y=0.0, line_width=1, line_color=_MUTED_TEXT)

    fig = _apply_terminal_layout(
        fig,
        title="Curve Twist Scenario Stress Test (Steepeners, Flatteners & Parallel)",
        xaxis_title="Curve Scenario",
        yaxis_title="Portfolio Return (%)",
        height=400,
    )
    fig.update_xaxes(tickangle=-20)
    return fig


def plot_immunization_curves(profile: ImmunizationProfile) -> go.Figure:
    """Plot Annualized Horizon Return vs. Rate Shock proving lock-in at H = D_Mac."""
    fig = go.Figure()
    df = profile.multi_horizon_df
    palette = [_ROSE, _EMERALD, _CYAN, _VIOLET]

    for idx, (label, grp) in enumerate(df.groupby("horizon_label", sort=False)):
        is_imm = "Immunized" in str(label)
        fig.add_trace(
            go.Scatter(
                x=grp["shock_bps"],
                y=grp["annualized_return_pct"],
                mode="lines+markers" if is_imm else "lines",
                name=str(label),
                line=dict(
                    color=_EMERALD if is_imm else palette[idx % len(palette)],
                    width=3.2 if is_imm else 2.0,
                    dash="solid" if is_imm else "dash",
                ),
                marker=dict(size=6),
                hovertemplate=f"{label}: %{{y:.3f}}%<extra></extra>",
            )
        )

    fig.add_hline(
        y=profile.initial_ytm * 100.0,
        line_width=1.4,
        line_dash="dot",
        line_color=_AMBER,
        annotation_text=f"Target Locked YTM = {profile.initial_ytm * 100:.2f}%",
        annotation_position="bottom right",
        annotation_font=dict(color=_AMBER, size=11),
    )

    return _apply_terminal_layout(
        fig,
        title="Immunization Curve: Price Risk vs. Reinvestment Risk Across Horizons",
        xaxis_title="Immediate Parallel Rate Shift (bps)",
        yaxis_title="Annualized Horizon Return (%)",
    )


def plot_horizon_decomposition(
    single_df: pd.DataFrame,
    currency: str,
    initial_dirty_price: float,
    horizon_years: float,
) -> go.Figure:
    """Plot Price at Horizon + Reinvested Coupons decomposition across rate shocks."""
    fig = go.Figure()
    x_bps = single_df["shock_bps"]

    fig.add_trace(
        go.Bar(
            x=x_bps,
            y=single_df["horizon_price"],
            name="Bond Price at Horizon (Price Risk)",
            marker=dict(color=_CYAN),
            hovertemplate=f"Horizon Price: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_bps,
            y=single_df["reinvested_coupons"],
            name="Reinvested Coupons (Reinvestment Risk)",
            marker=dict(color=_AMBER),
            hovertemplate=f"Reinvested Coupons: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_bps,
            y=single_df["total_horizon_value"],
            mode="lines+markers",
            name="Total Terminal Value",
            line=dict(color=_EMERALD, width=2.5),
            hovertemplate=f"Total Value: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")

    title_str = (
        f"Horizon Value Decomposition (H = {horizon_years:.2f}Y, "
        f"Base = {currency}{initial_dirty_price:,.2f})"
    )
    return _apply_terminal_layout(
        fig,
        title=title_str,
        xaxis_title="Immediate Parallel Rate Shift (bps)",
        yaxis_title=f"Terminal Wealth ({currency})",
    )
