"""Leadership view — aggregate risk and business-capacity framing."""

from __future__ import annotations

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.views._shared import load


def _zoomed_bar(df, x_col: str, y_col: str, title: str):
    """Bar chart with y-axis zoomed to actual value range, so tight spreads are visible."""
    lo = float(df[y_col].min())
    hi = float(df[y_col].max())
    pad = max((hi - lo) * 0.15, 0.002)
    fig = px.bar(df, x=x_col, y=y_col, text_auto=".4f", title=title)
    fig.update_layout(
        height=320,
        yaxis=dict(range=[max(lo - pad, 0), hi + pad]),
        margin=dict(t=40, b=40, l=20, r=20),
        showlegend=False,
    )
    return fig


def render(artefacts: Path) -> None:
    scored = load(artefacts, "test_scored.parquet")
    capacity = load(artefacts, "capacity_curve.csv", required=False)

    st.subheader("Attrition risk at a glance")
    total = len(scored)
    flagged = int(scored.get("FLAG", 0).sum()) if "FLAG" in scored else 0
    # NOTE: assumes label_name == 'LABEL' (the default in Config).
    # If cfg.label_name is overridden (e.g. 'RESIGNED'), update this string to match.
    actual_resigners = int(scored.get("LABEL", 0).sum()) if "LABEL" in scored else 0
    col1, col2, col3 = st.columns(3)
    col1.metric("Employees scored", f"{total:,}")
    col2.metric("Flagged for review", f"{flagged:,}", f"{flagged / total:.1%}" if total else "")
    col3.metric("Actual resigners (horizon)", f"{actual_resigners:,}")

    if {"DEPARTMENT", "SCORE"} <= set(scored.columns):
        st.subheader("Risk by department")
        dept = (
            scored.groupby("DEPARTMENT")["SCORE"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_risk_score", "count": "headcount"})
            .sort_values("avg_risk_score", ascending=False)
            .reset_index()
        )
        st.dataframe(dept, use_container_width=True, hide_index=True)
        st.plotly_chart(
            _zoomed_bar(dept, "DEPARTMENT", "avg_risk_score", "Mean risk score by department"),
            use_container_width=True,
        )
        st.caption(
            "Y-axis is zoomed to the observed range. Differences across departments are small "
            "(~0.006 spread) in this synthetic run — department is not a strong injected signal."
        )

    if {"GRADE_BAND", "SCORE"} <= set(scored.columns):
        st.subheader("Risk by grade band")
        grade = (
            scored.groupby("GRADE_BAND")["SCORE"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_risk_score", "count": "headcount"})
            .sort_values("avg_risk_score", ascending=False)
            .reset_index()
        )
        st.dataframe(grade, use_container_width=True, hide_index=True)
        st.plotly_chart(
            _zoomed_bar(grade, "GRADE_BAND", "avg_risk_score", "Mean risk score by grade band"),
            use_container_width=True,
        )
        st.caption(
            "Grade band is a much stronger signal than department — Officer band is ~1.5x "
            "Leadership band. This drives the fairness findings on the Monitoring tab."
        )

    if not capacity.empty:
        st.subheader("Business-capacity trade-off")
        st.caption(
            "For each assumed HRBP review capacity: expected true positives captured, "
            "review cost, and estimated attrition cost avoided. Assumptions are editable "
            "in `hds.modeling.capacity`. "
            "Figures are from the v1 DGP (autocorr_alpha=0). "
            "See `artifacts/capacity_curve_v2.csv` for v2 (autocorr_alpha=0.8) figures "
            "— net value at 10% capacity rises from $669K (v1) to $1.21M (v2)."
        )
        st.dataframe(capacity, use_container_width=True, hide_index=True)

        # Dual-axis: review cost + attrition cost avoided (USD) on left, net_value on right
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=capacity["review_pct"], y=capacity["estimated_attrition_cost_avoided"],
            name="Attrition cost avoided", mode="lines+markers", line=dict(color="#2e7d32"),
        ))
        fig.add_trace(go.Scatter(
            x=capacity["review_pct"], y=capacity["estimated_review_cost"],
            name="Review cost", mode="lines+markers", line=dict(color="#c62828"),
        ))
        fig.add_trace(go.Scatter(
            x=capacity["review_pct"], y=capacity["net_value"],
            name="Net value", mode="lines+markers", line=dict(color="#1565c0", width=3),
        ))
        fig.update_layout(
            title="Net value by review capacity",
            xaxis=dict(title="Review capacity (% of headcount)", tickformat=".0%"),
            yaxis=dict(title="USD", tickprefix="$", tickformat=",.0f"),
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=60, b=40, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)
