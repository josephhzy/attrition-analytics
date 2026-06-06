"""Contact-history-based suppression.

HR cannot call every flagged employee every month — doing so would erode
trust in the programme and exhaust the team. The suppression layer keeps
a log of previous contacts and, for each new batch of flags, removes any
employee who was already contacted in the last ``lookback_months``.

The suppression scope is configurable. The default,
``employee_supervisor``, suppresses per ``(employee, supervisor)`` pair so
that if an employee gets a new manager the new manager is still allowed
to reach out.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def apply_suppression(
    scored: pd.DataFrame,
    contact_history: pd.DataFrame,
    asof: pd.Timestamp,
    lookback_months: int = 3,
    scope: str = "employee_supervisor",
) -> pd.DataFrame:
    """Mark each flagged row with whether it should actually be contacted.

    Returns a copy of ``scored`` with an extra ``CONTACT_DECISION`` column
    taking the values ``"contact"``, ``"suppress_recent_contact"`` or
    ``"not_flagged"``.
    """
    if "FLAG" not in scored.columns:
        raise KeyError("expected 'FLAG' column on the scored frame")
    out = scored.copy()

    if contact_history.empty:
        out["CONTACT_DECISION"] = _initial_decision(out["FLAG"])
        return out

    window_start = asof - pd.DateOffset(months=lookback_months)
    recent = contact_history[
        (contact_history["CONTACT_DATE"] >= window_start) & (contact_history["CONTACT_DATE"] < asof)
    ]
    recent_keys = _build_keys(recent, scope)
    current_keys = _build_keys(out, scope)

    already_contacted = current_keys.isin(recent_keys)
    decision = _initial_decision(out["FLAG"])
    decision = decision.mask((out["FLAG"] == 1) & already_contacted, "suppress_recent_contact")
    out["CONTACT_DECISION"] = decision
    return out


def append_contact_log(
    contact_history: pd.DataFrame,
    scored: pd.DataFrame,
    today: date | None = None,
) -> pd.DataFrame:
    """Append rows for each employee actually contacted to the history log."""
    cols = [c for c in ["EMPLOYEE_ID", "SUP_ID"] if c in scored.columns]
    new_rows = scored[scored["CONTACT_DECISION"] == "contact"][cols].copy()
    if "SUP_ID" not in new_rows.columns:
        new_rows["SUP_ID"] = ""
    if new_rows.empty:
        return contact_history
    new_rows["CONTACT_DATE"] = pd.Timestamp(today or date.today())
    return pd.concat([contact_history, new_rows], ignore_index=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_keys(df: pd.DataFrame, scope: str) -> pd.Series:
    if scope == "employee":
        return df["EMPLOYEE_ID"].astype(str)
    if scope == "employee_supervisor":
        sup = df.get("SUP_ID", pd.Series("", index=df.index)).fillna("").astype(str)
        return df["EMPLOYEE_ID"].astype(str) + "|" + sup
    raise ValueError(f"unknown suppression scope: {scope!r}")


def _initial_decision(flag: pd.Series) -> pd.Series:
    return pd.Series(
        ["contact" if f == 1 else "not_flagged" for f in flag],
        index=flag.index,
        dtype=object,
    )
