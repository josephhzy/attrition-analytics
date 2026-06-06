"""Intervention outcome logging.

Every flag raised by the model is only useful if HR actually does
something about it, and every action is only worth something if we learn
whether it worked. This module provides a tiny append-only ledger that
records:

* which employees were flagged on which snapshot date,
* what intervention was recommended and which one was actually taken,
* who owned the intervention,
* the observed retention outcome once enough time has elapsed.

The ledger lives on disk as a CSV so a non-technical HRBP can inspect it
with Excel if needed. In production it would be backed by a proper
database — the interface here is deliberately agnostic so swapping the
backend later is a one-file change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd

InterventionStatus = Literal["open", "in_progress", "closed_retained", "closed_resigned"]


# The columns of the ledger. Keeping this list explicit makes schema
# evolution obvious in diffs.
LEDGER_COLUMNS: list[str] = [
    "LOG_ID",
    "EMPLOYEE_ID",
    "AS_OF_DATE",
    "SCORE",
    "FLAG",
    "SUGGESTED_INTERVENTION",
    "ASSIGNED_INTERVENTION",
    "OWNER",
    "ASSIGNED_DATE",
    "FOLLOWUP_DATE",
    "STATUS",
    "OUTCOME_DATE",
    "NOTES",
]


@dataclass
class InterventionLog:
    """Thin wrapper around a CSV-backed ledger."""

    path: Path

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # ------------------------------------------------------------------
    # Read / write
    # ------------------------------------------------------------------
    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=LEDGER_COLUMNS)
        df = pd.read_csv(self.path)
        for missing in set(LEDGER_COLUMNS) - set(df.columns):
            df[missing] = pd.NA
        return df[LEDGER_COLUMNS]

    def write(self, df: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df[LEDGER_COLUMNS].to_csv(self.path, index=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def record_flags(
        self,
        scored: pd.DataFrame,
        owner: str = "unassigned",
        today: date | None = None,
    ) -> pd.DataFrame:
        """Append a row to the ledger for each newly flagged employee."""
        today_ts = pd.Timestamp(today or date.today())
        flagged = scored[scored.get("FLAG", 0) == 1].copy()
        if flagged.empty:
            return self.read()
        ledger = self.read()
        max_id = ledger["LOG_ID"].max()
        next_id = int(max_id) + 1 if pd.notna(max_id) else 1

        records: list[dict] = []
        for i, row in enumerate(flagged.itertuples(index=False)):
            records.append(
                {
                    "LOG_ID": next_id + i,
                    "EMPLOYEE_ID": row.EMPLOYEE_ID,
                    "AS_OF_DATE": getattr(row, "AS_OF_DATE", today_ts),
                    "SCORE": getattr(row, "SCORE", pd.NA),
                    "FLAG": 1,
                    "SUGGESTED_INTERVENTION": getattr(row, "SUGGESTED_INTERVENTION", pd.NA),
                    "ASSIGNED_INTERVENTION": pd.NA,
                    "OWNER": owner,
                    "ASSIGNED_DATE": today_ts,
                    "FOLLOWUP_DATE": today_ts + pd.DateOffset(months=1),
                    "STATUS": "open",
                    "OUTCOME_DATE": pd.NaT,
                    "NOTES": pd.NA,
                }
            )
        combined = pd.concat([ledger, pd.DataFrame(records)], ignore_index=True)
        self.write(combined)
        return combined

    def update_intervention(
        self,
        log_id: int,
        assigned_intervention: str,
        owner: str | None = None,
        notes: str | None = None,
    ) -> None:
        ledger = self.read()
        idx = ledger.index[ledger["LOG_ID"] == log_id]
        if idx.empty:
            raise KeyError(f"no ledger row with LOG_ID={log_id}")
        ledger.loc[idx, "ASSIGNED_INTERVENTION"] = assigned_intervention
        ledger.loc[idx, "STATUS"] = "in_progress"
        if owner is not None:
            ledger.loc[idx, "OWNER"] = owner
        if notes is not None:
            ledger.loc[idx, "NOTES"] = notes
        self.write(ledger)

    def close_outcome(
        self,
        log_id: int,
        retained: bool,
        outcome_date: date | None = None,
        notes: str | None = None,
    ) -> None:
        ledger = self.read()
        idx = ledger.index[ledger["LOG_ID"] == log_id]
        if idx.empty:
            raise KeyError(f"no ledger row with LOG_ID={log_id}")
        ledger.loc[idx, "STATUS"] = "closed_retained" if retained else "closed_resigned"
        ledger.loc[idx, "OUTCOME_DATE"] = pd.Timestamp(outcome_date or date.today())
        if notes is not None:
            ledger.loc[idx, "NOTES"] = notes
        self.write(ledger)

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    def outcome_summary(self) -> pd.DataFrame:
        """Aggregate retention rates by recommendation category.

        Only closed cases are counted — open and in-progress interventions
        contribute to the ``open_count`` column but not to the retention
        rate, so the summary stays honest.
        """
        ledger = self.read()
        if ledger.empty:
            return pd.DataFrame(
                columns=[
                    "category",
                    "open_count",
                    "closed_count",
                    "retained_count",
                    "retention_rate",
                ]
            )
        category = ledger["ASSIGNED_INTERVENTION"].fillna(
            ledger["SUGGESTED_INTERVENTION"].fillna("unassigned")
        )
        df = ledger.assign(_category=category)
        rows = []
        for cat, sub in df.groupby("_category"):
            closed = sub[sub["STATUS"].isin(["closed_retained", "closed_resigned"])]
            retained = (closed["STATUS"] == "closed_retained").sum()
            rows.append(
                {
                    "category": cat,
                    "open_count": int((sub["STATUS"].isin(["open", "in_progress"])).sum()),
                    "closed_count": int(len(closed)),
                    "retained_count": int(retained),
                    "retention_rate": (retained / len(closed)) if len(closed) else float("nan"),
                }
            )
        return pd.DataFrame(rows).sort_values("closed_count", ascending=False, ignore_index=True)
