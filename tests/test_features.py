"""Tests for feature-engineering patterns."""

from __future__ import annotations

import pandas as pd

from hds.features.momentum import add_momentum_ratios
from hds.features.peer_compare import add_peer_ratios
from hds.features.rolling import add_rolling_sums


def test_momentum_ratios_respect_epsilon_denominator():
    df = pd.DataFrame({"SICK_LEAVE_3M": [1.0, 2.0], "SICK_LEAVE_6M": [4.0, 0.0]})
    out = add_momentum_ratios(df, pairs=[("SICK_LEAVE_3M", "SICK_LEAVE_6M")])
    assert "SICK_LEAVE_3M_OVER_SICK_LEAVE_6M" in out.columns
    assert abs(out["SICK_LEAVE_3M_OVER_SICK_LEAVE_6M"].iloc[0] - 0.25) < 1e-6
    # zero denominator still yields a finite number
    assert out["SICK_LEAVE_3M_OVER_SICK_LEAVE_6M"].iloc[1] > 0


def test_peer_ratios_centre_on_one():
    df = pd.DataFrame(
        {
            "AS_OF_DATE": pd.to_datetime(["2023-01-01"] * 4),
            "DEPARTMENT": ["HR"] * 4,
            "GRADE_BAND": ["Analyst"] * 4,
            "BASE_SALARY": [100, 200, 300, 400],
        }
    )
    out = add_peer_ratios(df, metrics=["BASE_SALARY"])
    ratios = out["BASE_SALARY_VS_PEER"]
    assert abs(ratios.mean() - 1.0) < 1e-6
    assert ratios.iloc[0] < ratios.iloc[-1]


def test_rolling_sums_preserve_row_count_and_respect_groups():
    df = pd.DataFrame(
        {
            "EMPLOYEE_ID": ["A"] * 4 + ["B"] * 3,
            "AS_OF_DATE": pd.to_datetime(
                [
                    "2023-01-01",
                    "2023-02-01",
                    "2023-03-01",
                    "2023-04-01",
                    "2023-01-01",
                    "2023-02-01",
                    "2023-03-01",
                ]
            ),
            "INTRANET_SEARCHES": [1, 2, 3, 4, 10, 20, 30],
        }
    )
    out = add_rolling_sums(df, columns=["INTRANET_SEARCHES"], windows=(3,))
    assert len(out) == len(df)
    last_a = out[out["EMPLOYEE_ID"] == "A"].sort_values("AS_OF_DATE").iloc[-1]
    # 2 + 3 + 4 = 9 — the window does not bleed from B into A
    assert last_a["INTRANET_SEARCHES_R3M"] == 9
