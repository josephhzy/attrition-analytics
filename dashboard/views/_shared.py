"""Helpers shared across dashboard views."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


def load(artefacts: Path, name: str, *, required: bool = True) -> pd.DataFrame:
    """Load a CSV or parquet artefact, warning gracefully if absent."""
    path = artefacts / name
    if not path.exists():
        if required:
            st.warning(f"Missing `{path}` — run `hds demo` first.")
            st.stop()
        return pd.DataFrame()
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
