"""HRBP view — the flagged-employee review queue."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.views._shared import load


def render(artefacts: Path) -> None:
    scored = load(artefacts, "test_scored.parquet")

    st.subheader("Flagged employees this cycle")
    if "FLAG" not in scored.columns:
        st.info("Scored frame has no FLAG column.")
        return

    flagged = scored[scored["FLAG"] == 1].copy()
    st.caption(
        f"{len(flagged):,} of {len(scored):,} employees flagged "
        f"({len(flagged) / len(scored):.1%} of headcount)."
    )

    default_cols = [
        "EMPLOYEE_ID",
        "AS_OF_DATE",
        "DEPARTMENT",
        "GRADE_BAND",
        "TENURE_BAND",
        "SCORE",
    ]
    cols = [c for c in default_cols if c in flagged.columns]
    missing = [c for c in default_cols if c not in flagged.columns]
    if missing:
        st.caption(f"Columns not available in this artefact: {missing}")
    st.dataframe(
        flagged.sort_values("SCORE", ascending=False)[cols].head(200),
        use_container_width=True,
    )

    st.info(
        "Use the CLI to pull per-employee reason codes and intervention "
        "suggestions for a given snapshot:\n\n"
        "```bash\nhds predict --asof 2024-06-01\n```"
    )

    st.subheader("Intervention guidance")
    st.markdown(
        "* Scores are **decision support, not prescription** — HRBP and line "
        "manager review every case before outreach.\n"
        "* Suppression of recently-contacted employees (3-month lookback) "
        "is implemented in `serving/suppression.py` and would apply in a "
        "production integration once a contact-history data source is wired in.\n"
        "* Reason codes never surface protected attributes (gender, marital "
        "status, age cohort)."
    )
