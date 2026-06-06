"""Tests for the low-level cleaning helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hds.data.preprocess import (
    bin_generation,
    bin_grade,
    bin_tenure,
    clean_dates,
    clean_employee_id,
    clean_id_columns,
)


def test_clean_employee_id_zero_pads_digits():
    assert clean_employee_id(123) == "000123"
    assert clean_employee_id("123") == "000123"
    assert clean_employee_id("123.0") == "000123"


def test_clean_employee_id_handles_blanks():
    for value in ("", "   ", None, float("nan"), "nan"):
        assert pd.isna(clean_employee_id(value))


def test_clean_id_columns_only_touches_existing_columns():
    df = pd.DataFrame({"EMPLOYEE_ID": [1, 2], "SUP_ID": ["1", "2"]})
    out = clean_id_columns(df, ["EMPLOYEE_ID", "SUP_ID", "MISSING"])
    assert list(out["EMPLOYEE_ID"]) == ["000001", "000002"]
    assert list(out["SUP_ID"]) == ["000001", "000002"]


def test_clean_dates_converts_excel_serials():
    df = pd.DataFrame({"D": [44927.0, 44986.0]})  # 2023-01-01, 2023-03-01
    out = clean_dates(df, ["D"])
    assert out["D"].iloc[0] == pd.Timestamp("2023-01-01")
    assert out["D"].iloc[1] == pd.Timestamp("2023-03-01")


def test_clean_dates_parses_iso_and_ddmmyyyy_strings():
    df = pd.DataFrame({"D": ["2023-03-15", "15/04/2023"]})
    out = clean_dates(df, ["D"])
    assert out["D"].iloc[0] == pd.Timestamp("2023-03-15")
    assert out["D"].iloc[1] == pd.Timestamp("2023-04-15")


def test_clean_dates_treats_9999_sentinel_as_nat():
    df = pd.DataFrame({"D": ["9999-12-31", "2023-01-01"]})
    out = clean_dates(df, ["D"])
    assert pd.isna(out["D"].iloc[0])
    assert out["D"].iloc[1] == pd.Timestamp("2023-01-01")


def test_bin_generation_buckets_correctly():
    s = pd.Series([1960, 1975, 1990, 2000, np.nan])
    bins = bin_generation(s)
    assert list(bins) == ["Boomer", "GenX", "Millennial", "GenZ", "Unknown"]


def test_bin_grade_and_tenure():
    assert list(bin_grade(pd.Series(["Leadership", "Analyst", "Foo"]))) == [
        "Leadership",
        "Analyst",
        "Other",
    ]
    bands = bin_tenure(pd.Series([0.5, 2.0, 5.0, 10.0, 20.0]))
    assert list(bands) == ["<1y", "1-3y", "3-7y", "7-15y", "15y+"]
