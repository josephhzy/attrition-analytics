"""Monitoring view — performance stability, fairness, drift."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.views._shared import load


def render(artefacts: Path) -> None:
    st.subheader("Threshold sweep")
    sweep = load(artefacts, "threshold_sweep.csv")
    st.dataframe(sweep, use_container_width=True, hide_index=True)

    if not sweep.empty and {"flag_rate", "precision", "recall", "lift"} <= set(sweep.columns):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(x=sweep["flag_rate"], y=sweep["precision"], name="Precision",
                       mode="lines+markers", line=dict(color="#1565c0")),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=sweep["flag_rate"], y=sweep["recall"], name="Recall",
                       mode="lines+markers", line=dict(color="#2e7d32")),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=sweep["flag_rate"], y=sweep["lift"], name="Lift",
                       mode="lines+markers", line=dict(color="#f57f17", dash="dash")),
            secondary_y=True,
        )
        fig.update_layout(
            title="Precision / recall / lift across the percentile sweep",
            xaxis=dict(title="Flag rate (fraction of workforce flagged)", tickformat=".0%"),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=60, b=40, l=20, r=40),
        )
        fig.update_yaxes(title_text="Precision / Recall", range=[0, 1.0], secondary_y=False)
        fig.update_yaxes(title_text="Lift (×)", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly performance")
    monthly = load(artefacts, "monthly_performance.csv", required=False)
    if monthly.empty:
        st.info("Monthly performance table not yet available.")
    else:
        st.dataframe(monthly, use_container_width=True, hide_index=True)
        if {"precision", "recall", "lift"} <= set(monthly.columns):
            # Dual-axis: precision/recall (0-1 scale) on left, lift (≥1 scale) on right
            month_labels = monthly["month"].astype(str)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Scatter(x=month_labels, y=monthly["precision"], name="Precision",
                           mode="lines+markers", line=dict(color="#1565c0")),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(x=month_labels, y=monthly["recall"], name="Recall",
                           mode="lines+markers", line=dict(color="#2e7d32")),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(x=month_labels, y=monthly["lift"], name="Lift",
                           mode="lines+markers", line=dict(color="#f57f17", dash="dash")),
                secondary_y=True,
            )
            fig.update_layout(
                title="Monthly performance — precision/recall (left) vs lift (right)",
                xaxis=dict(title="Month", type="category"),
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(t=60, b=40, l=20, r=40),
            )
            fig.update_yaxes(title_text="Precision / Recall", range=[0, 1.0], secondary_y=False)
            fig.update_yaxes(title_text="Lift (×)", secondary_y=True)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fairness")
    fairness = load(artefacts, "fairness.csv", required=False)
    if fairness.empty:
        st.info("No subgroup metrics available for this run.")
    else:
        st.dataframe(fairness, use_container_width=True, hide_index=True)
        st.caption("`flag_ratio_vs_overall` outside the [0.8, 1.2] band warrants review.")

        if {"subgroup", "value", "flag_ratio_vs_overall"} <= set(fairness.columns):
            plot_df = fairness.copy()
            plot_df["label"] = plot_df["subgroup"] + ": " + plot_df["value"].astype(str)
            plot_df = plot_df.sort_values("flag_ratio_vs_overall")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=plot_df["flag_ratio_vs_overall"], y=plot_df["label"], orientation="h",
                marker=dict(color=plot_df["flag_ratio_vs_overall"].apply(
                    lambda v: "#c62828" if v > 1.2 or v < 0.8 else "#2e7d32"
                )),
            ))
            fig.add_vline(x=0.8, line_dash="dash", line_color="gray", annotation_text="0.8")
            fig.add_vline(x=1.0, line_color="gray")
            fig.add_vline(x=1.2, line_dash="dash", line_color="gray", annotation_text="1.2")
            fig.update_layout(
                title="Flag ratio by subgroup (within [0.8, 1.2] band = ok)",
                xaxis=dict(title="Flag ratio vs overall"),
                height=max(280, 30 * len(plot_df)),
                margin=dict(t=60, b=40, l=20, r=20),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature drift (PSI)")
    st.markdown(
        "Drift is computed at scoring time. Call "
        "`hds.monitoring.drift.psi_report(reference_frame, current_frame, columns)` "
        "to generate a per-feature PSI table; values above 0.10 warn, "
        "above 0.25 alert."
    )
