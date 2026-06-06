"""Data cleaning utilities.

Two classes of helpers live here:

* Low-level column normalisers — :func:`clean_employee_id`,
  :func:`clean_dates`. These fix the kinds of messy inputs that accumulate
  when data is sourced from multiple HRIS vendors (Excel serial dates,
  zero-stripped IDs, strings with stray whitespace).
* Table-level processors — :func:`preprocess_employee_table` and the
  :func:`preprocess_all` orchestrator which applies the cleaning rules
  consistently to the tables produced by :mod:`hds.data.synthetic`.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

# Excel stores dates as the number of days since this epoch.
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")
_ID_LEN = 6


def clean_employee_id(value: object, length: int = _ID_LEN) -> str | float:
    """Normalise an employee id to a zero-padded string.

    Accepts integers, floats (``123.0``), already-padded strings and dirty
    strings with whitespace. Returns ``NaN`` for blanks so pandas operations
    treat them uniformly.
    """
    if value is None:
        return np.nan
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return np.nan
    # Floats like "123.0" — strip trailing .0 before padding.
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit():
        return text.zfill(length)
    return text


def clean_id_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Apply :func:`clean_employee_id` to every column in ``columns``."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(clean_employee_id)
    return df


def clean_dates(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Standardise a set of date columns.

    Handles Excel serial numbers (days since 1899-12-30), ISO strings and
    ``DD/MM/YYYY`` strings. The sentinel value ``9999-12-31`` (used by some
    HRIS platforms to mean "unknown / open-ended") is converted to ``NaT``.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            df[col] = _excel_serial_to_datetime(series)
        else:
            df[col] = _parse_date_strings(series)
        df.loc[df[col] == pd.Timestamp("9999-12-31"), col] = pd.NaT
    return df


def _parse_date_strings(series: pd.Series) -> pd.Series:
    """Parse a heterogeneously-formatted date column best-effort."""
    # Fast path — ISO format is unambiguous.
    iso = pd.to_datetime(series, errors="coerce", format="%Y-%m-%d")
    # Fall back to DD/MM/YYYY for whatever couldn't be parsed as ISO.
    mask = iso.isna() & series.notna()
    if mask.any():
        fallback = pd.to_datetime(series[mask], errors="coerce", dayfirst=True)
        iso.loc[mask] = fallback
    return iso


def _excel_serial_to_datetime(series: pd.Series) -> pd.Series:
    valid = series.notna()
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    out.loc[valid] = _EXCEL_EPOCH + pd.to_timedelta(series[valid].astype(float), unit="D")
    return out


def bin_generation(birth_year: pd.Series) -> pd.Series:
    """Bucket a year-of-birth column into generation cohorts."""

    def _label(year: float) -> str:
        if pd.isna(year):
            return "Unknown"
        if year < 1965:
            return "Boomer"
        if year < 1981:
            return "GenX"
        if year < 1997:
            return "Millennial"
        return "GenZ"

    return birth_year.map(_label)


def bin_grade(grade: pd.Series) -> pd.Series:
    """Collapse fine-grained grades into four broad bands."""
    mapping = {
        "Leadership": "Leadership",
        "Mid Management": "Mid",
        "Analyst": "Analyst",
        "Officer": "Officer",
    }
    return grade.map(mapping).fillna("Other")


def bin_tenure(emp_length_years: pd.Series) -> pd.Series:
    """Bucket tenure into descriptive bands used for fairness checks."""
    bins = [-0.01, 1, 3, 7, 15, 100]
    labels = ["<1y", "1-3y", "3-7y", "7-15y", "15y+"]
    return pd.cut(emp_length_years, bins=bins, labels=labels).astype(object)


def preprocess_employee_table(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the standard cleaning to the main employee-month table.

    The function is idempotent and safe to call on an already-processed
    frame: operations only run on columns that exist and re-normalise
    anything they find.
    """
    df = clean_id_columns(df, ["EMPLOYEE_ID", "SUP_ID"])
    df = clean_dates(df, ["AS_OF_DATE", "HIRE_DATE", "TENDER_DATE", "TENDER_DATE_FINAL"])

    if "ASOF_MONTH" not in df.columns and "AS_OF_DATE" in df.columns:
        df["ASOF_MONTH"] = pd.to_datetime(df["AS_OF_DATE"]).dt.strftime("%Y%m")

    if "EMP_LENGTH_YRS" not in df.columns and {"AS_OF_DATE", "HIRE_DATE"} <= set(df.columns):
        df["EMP_LENGTH_YRS"] = ((df["AS_OF_DATE"] - df["HIRE_DATE"]).dt.days / 365.25).round(2)

    if "BIRTH_YEAR" in df.columns:
        df["GENERATION"] = bin_generation(df["BIRTH_YEAR"])

    if "GRADE" in df.columns:
        df["GRADE_BAND"] = bin_grade(df["GRADE"])

    if "EMP_LENGTH_YRS" in df.columns:
        df["TENURE_BAND"] = bin_tenure(df["EMP_LENGTH_YRS"])

    # Remove rows with a blank employee id — they cannot be joined or scored.
    df = df.dropna(subset=["EMPLOYEE_ID"]).reset_index(drop=True)
    return df


def preprocess_all(
    employees: pd.DataFrame,
    recognition: pd.DataFrame | None = None,
    intranet: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Clean the full bundle of tables at once."""
    out: dict[str, pd.DataFrame] = {"employees": preprocess_employee_table(employees)}
    if recognition is not None:
        recognition = clean_id_columns(recognition, ["SENDER_ID", "RECEIVER_ID"])
        recognition = clean_dates(recognition, ["EVENT_DATE"])
        out["recognition"] = recognition
    if intranet is not None:
        intranet = clean_id_columns(intranet, ["EMPLOYEE_ID"])
        intranet = clean_dates(intranet, ["AS_OF_DATE"])
        out["intranet"] = intranet
    return out
