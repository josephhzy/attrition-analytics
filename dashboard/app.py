"""Streamlit dashboard — role-based views on top of Attrition Analytics artefacts.

Launch with ``streamlit run dashboard/app.py`` after ``hds demo`` has
produced artefacts in ``./artifacts``.

The dashboard is organised around the three audiences who typically
consume a people-analytics output:

* **Leadership** — aggregate attrition risk by institution / grade /
  department, capacity-based expected value.
* **HRBP** — the monthly flagged-employee queue with reason codes and
  intervention suggestions.
* **Monitoring** — performance stability, fairness, drift.

Each view is a thin module so new audiences can be added without
touching the others.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make `dashboard` importable as a top-level package when this file is the
# entry point (streamlit run dashboard/app.py). Without this, the repo root
# is not on sys.path and `from dashboard.views import ...` fails.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dashboard.views import hrbp, leadership, monitoring  # noqa: E402

ARTEFACTS = _REPO_ROOT / "artifacts"


st.set_page_config(page_title="Attrition Analytics — Attrition Decision Support", layout="wide")
st.title("Attrition Analytics — Employee Attrition Decision Support")
st.caption(
    "Synthetic HR dataset pipeline — feature engineering, model comparison, "
    "SHAP explanations, and intervention ledger. Artefacts read from ./artifacts."
)

tab_leadership, tab_hrbp, tab_monitoring = st.tabs(
    ["Leadership view", "HRBP view", "Model monitoring"]
)


with tab_leadership:
    leadership.render(ARTEFACTS)

with tab_hrbp:
    hrbp.render(ARTEFACTS)

with tab_monitoring:
    monitoring.render(ARTEFACTS)
