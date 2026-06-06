"""Synthetic HR dataset generator.

Produces monthly snapshots for a fictional employer so that the rest of the
pipeline can be run end-to-end without any real personnel data. The
generator deliberately introduces realistic signal (e.g. employees with a
spiking sick-leave ratio and falling training hours are more likely to
resign) so that a model trained on it reaches a non-trivial AUC.

The output is a :class:`HRDataset` that bundles the main employee-month
table together with the auxiliary contact history, intranet activity and
peer-recognition records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Final

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants — chosen to mirror typical HR data shapes without being specific
# to any real institution.
# ---------------------------------------------------------------------------
GRADES: Final = ["Leadership", "Mid Management", "Analyst", "Officer"]
DEPARTMENTS: Final = ["Clinical", "Research", "HR", "Finance", "IT", "Operations"]
GENDERS: Final = ["F", "M"]
MARITAL: Final = ["S", "M", "D"]
# The shipped scenario is Singapore only. Multi-country generation is a
# documented next step (see README). The ``country`` argument to
# :func:`generate` is kept so a caller can still stamp a different code,
# but only ``SG`` is exercised end-to-end.


@dataclass
class HRDataset:
    """Container bundling the tables produced by the generator."""

    employees: pd.DataFrame
    """One row per ``(EMPLOYEE_ID, AS_OF_DATE)`` with core HR signals."""

    recognition: pd.DataFrame
    """Peer-recognition events — (sender, receiver, event_date)."""

    intranet: pd.DataFrame
    """Per-month intranet activity counts."""

    contact_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    """Historic HR contacts — populated during a production cycle."""

    def __len__(self) -> int:  # convenience
        return len(self.employees)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate(
    n_employees: int = 4_000,
    start: str | date = "2023-01-01",
    months: int = 18,
    country: str = "SG",
    base_attrition_rate: float = 0.04,
    seed: int = 42,
    autocorr_alpha: float = 0.0,
) -> HRDataset:
    """Generate a synthetic HR dataset.

    Parameters
    ----------
    n_employees
        Approximate initial headcount. Real headcount drifts slightly each
        month as employees resign and new employees join.
    start
        First snapshot date (``AS_OF_DATE``).
    months
        Number of monthly snapshots to generate.
    country
        Market code stamped on every row. Only ``SG`` is wired through
        the end-to-end pipeline; multi-country runs are a documented
        next step.
    base_attrition_rate
        Expected fraction of employees resigning within the 3-month horizon
        at an *average* risk profile. Actual per-employee rates are modulated
        by the simulated risk drivers below.
    seed
        RNG seed for reproducibility.
    autocorr_alpha
        Month-to-month persistence for transient drivers (``SICK_LEAVE_3M``,
        ``TRAINING_HRS_3M``, ``INTERNAL_JOB_APPS_6M``). Each driver is
        represented by a latent Gaussian ``z`` per employee that evolves as
        ``z_t = alpha * z_{t-1} + sqrt(1 - alpha^2) * epsilon_t`` and is
        transformed back to the original gamma / Poisson marginal via a
        normal-to-gamma copula. ``alpha = 0.0`` (the code default) produces
        i.i.d. transient draws per month — the v1 configuration used by
        unit tests. ``alpha = 0.8`` (the production ``configs/model.yaml``
        setting) gives moderate persistence so that a month-*t* feature
        reading meaningfully predicts the month-*t+1* and *t+2* draws
        that also contribute to the 3-month forward label, which raises
        the oracle AUC ceiling on this generator.
    """

    if not 0.0 <= autocorr_alpha < 1.0:
        raise ValueError("autocorr_alpha must be in [0, 1)")

    rng = np.random.default_rng(seed)
    snapshot_dates = pd.date_range(start, periods=months, freq="MS")

    people = _generate_people(n_employees, country, rng)
    employees = _simulate_monthly_snapshots(
        people, snapshot_dates, base_attrition_rate, rng, autocorr_alpha=autocorr_alpha
    )
    recognition = _generate_recognition(people, snapshot_dates, rng)
    intranet = _generate_intranet(employees, rng)

    return HRDataset(employees=employees, recognition=recognition, intranet=intranet)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _generate_people(n: int, country: str, rng: np.random.Generator) -> pd.DataFrame:
    """Generate the static per-employee attributes."""
    ids = [f"{i:06d}" for i in rng.choice(900_000, size=n, replace=False) + 100_000]
    hire_years = rng.integers(2005, 2024, size=n)
    hire_dates = pd.to_datetime(
        [f"{y}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}" for y in hire_years]
    )
    grades = rng.choice(GRADES, size=n, p=[0.05, 0.20, 0.45, 0.30])
    departments = rng.choice(DEPARTMENTS, size=n)
    genders = rng.choice(GENDERS, size=n, p=[0.58, 0.42])
    marital = rng.choice(MARITAL, size=n, p=[0.45, 0.50, 0.05])
    birth_years = rng.integers(1960, 2002, size=n)

    # Supervisor graph — each employee gets a manager drawn from the
    # leadership/mid-management population of their department.
    df = pd.DataFrame(
        {
            "EMPLOYEE_ID": ids,
            "HIRE_DATE": hire_dates,
            "GRADE": grades,
            "DEPARTMENT": departments,
            "GENDER": genders,
            "MARITAL_STATUS": marital,
            "BIRTH_YEAR": birth_years,
            "COUNTRY": country,
        }
    )
    df["SUP_ID"] = _assign_supervisors(df, rng)
    # Base salary driven by grade + tenure in years.
    tenure_yrs = (pd.Timestamp("2024-01-01") - df["HIRE_DATE"]).dt.days / 365.25
    grade_base = df["GRADE"].map(
        {"Leadership": 18_000, "Mid Management": 10_000, "Analyst": 6_000, "Officer": 4_000}
    )
    df["BASE_SALARY"] = (
        (grade_base + tenure_yrs * 120 + rng.normal(0, 600, size=n)).round(-1).clip(lower=2_800)
    )
    return df


def _assign_supervisors(people: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Assign each non-leader a supervisor from their department's leadership."""
    sup = pd.Series(index=people.index, dtype="object")
    for _dept, sub in people.groupby("DEPARTMENT"):
        leaders = sub[sub["GRADE"].isin(["Leadership", "Mid Management"])]
        candidates = leaders["EMPLOYEE_ID"].tolist() or sub["EMPLOYEE_ID"].tolist()
        for idx in sub.index:
            if sub.loc[idx, "GRADE"] == "Leadership":
                sup.at[idx] = pd.NA
            else:
                sup.at[idx] = rng.choice(candidates)
    return sup


def _simulate_monthly_snapshots(
    people: pd.DataFrame,
    snapshot_dates: pd.DatetimeIndex,
    base_rate: float,
    rng: np.random.Generator,
    autocorr_alpha: float = 0.0,
) -> pd.DataFrame:
    """Roll forward each employee month-by-month, simulating resignations.

    When ``autocorr_alpha > 0`` the transient behavioural drivers
    (``SICK_LEAVE_3M``, ``TRAINING_HRS_3M``, ``INTERNAL_JOB_APPS_6M``)
    are given month-to-month persistence via a Gaussian AR(1) latent that
    is mapped back to the original marginal distribution using a
    normal-to-gamma / normal-to-Poisson copula. This lifts the oracle AUC
    ceiling: on the v1 generator the transient drivers had measured
    lag-1 autocorrelation of ~−0.006, which capped oracle AUC at 0.606.
    With ``alpha = 0.8`` a month-*t* feature predicts a meaningful share
    of the months-*t+1* and *t+2* Bernoulli draws that also contribute to
    the 3-month forward label.
    """
    active = people.copy()
    rows: list[pd.DataFrame] = []
    tender: dict[str, pd.Timestamp] = {}
    # AR(1) latents keyed by EMPLOYEE_ID. Populated lazily on first
    # appearance. Only consulted when autocorr_alpha > 0. Five latents:
    # sick_3m, sick_inc (6M - 3M increment), training_3m, training_inc,
    # jobs. Making both the 3M level *and* the (6M - 3M) increment
    # persistent keeps the ratio SICK_LEAVE_3M / SICK_LEAVE_6M meaningful
    # across months — an employee with a persistently high recent-share
    # keeps that share, rather than having it washed out by a fresh
    # i.i.d. 6M-increment every snapshot.
    z_state: dict[str, dict[str, float]] = {}
    innov_scale = float(np.sqrt(max(1.0 - autocorr_alpha * autocorr_alpha, 0.0)))
    # Gamma shape / scale used for the transient-driver marginals.
    sick3_shape, sick3_scale = 1.2, 0.8
    sick_inc_shape, sick_inc_scale = 1.2, 0.8  # 6M = 3M + increment
    train3_shape, train3_scale = 2.5, 4.0
    # INTERNAL_JOB_APPS_6M is Poisson(0.15) in v1.
    jobapps_lambda = 0.15

    for asof in snapshot_dates:
        snap = active.copy()
        snap["AS_OF_DATE"] = asof
        snap["ASOF_MONTH"] = asof.strftime("%Y%m")
        snap["EMP_LENGTH_YRS"] = ((asof - snap["HIRE_DATE"]).dt.days / 365.25).round(2)
        # Monthly behaviour signals.
        snap["ANNUAL_LEAVE_3M"] = rng.gamma(2.0, 1.5, size=len(snap)).round(2)
        snap["ANNUAL_LEAVE_6M"] = snap["ANNUAL_LEAVE_3M"] + rng.gamma(2.0, 1.5, size=len(snap))

        if autocorr_alpha <= 0.0:
            snap["SICK_LEAVE_3M"] = rng.gamma(sick3_shape, sick3_scale, size=len(snap)).round(2)
            snap["SICK_LEAVE_6M"] = snap["SICK_LEAVE_3M"] + rng.gamma(
                sick_inc_shape, sick_inc_scale, size=len(snap)
            )
            snap["TRAINING_HRS_3M"] = rng.gamma(train3_shape, train3_scale, size=len(snap)).round(1)
            snap["TRAINING_HRS_6M"] = snap["TRAINING_HRS_3M"] + rng.gamma(
                train3_shape, train3_scale, size=len(snap)
            )
            snap["INTERNAL_JOB_APPS_6M"] = rng.poisson(jobapps_lambda, size=len(snap))
        else:
            # AR(1) on standard-normal latents, then map back to the
            # original marginals with a copula transform.
            ids = snap["EMPLOYEE_ID"].to_numpy()
            n = len(ids)
            # Anti-correlate 3M and (6M - 3M) increment latents for each
            # transient driver: an employee with persistently high recent
            # sick leave share (high z_sick_3m) tends to have a low
            # increment relative to their recent share (z_sick_inc slightly
            # suppressed). We implement this as: use a *shared* anchor
            # latent with opposite sign on the increment. See comment at
            # copula transform below for the motivation.
            z_sick_3m_prev = np.empty(n, dtype=float)
            z_sick_inc_prev = np.empty(n, dtype=float)
            z_train_3m_prev = np.empty(n, dtype=float)
            z_train_inc_prev = np.empty(n, dtype=float)
            z_jobs_prev = np.empty(n, dtype=float)
            first_appearance = np.empty(n, dtype=bool)
            for i, eid in enumerate(ids):
                st = z_state.get(eid)
                if st is None:
                    z_sick_3m_prev[i] = 0.0
                    z_sick_inc_prev[i] = 0.0
                    z_train_3m_prev[i] = 0.0
                    z_train_inc_prev[i] = 0.0
                    z_jobs_prev[i] = 0.0
                    first_appearance[i] = True
                else:
                    z_sick_3m_prev[i] = st["sick_3m"]
                    z_sick_inc_prev[i] = st["sick_inc"]
                    z_train_3m_prev[i] = st["train_3m"]
                    z_train_inc_prev[i] = st["train_inc"]
                    z_jobs_prev[i] = st["jobs"]
                    first_appearance[i] = False

            # Fresh innovations. On first appearance, draw a stationary
            # value (pure N(0,1)) so the series doesn't start pinned at 0.
            eps_sick_3m = rng.standard_normal(n)
            eps_sick_inc = rng.standard_normal(n)
            eps_train_3m = rng.standard_normal(n)
            eps_train_inc = rng.standard_normal(n)
            eps_jobs = rng.standard_normal(n)
            z_sick_3m = np.where(
                first_appearance,
                eps_sick_3m,
                autocorr_alpha * z_sick_3m_prev + innov_scale * eps_sick_3m,
            )
            z_sick_inc = np.where(
                first_appearance,
                eps_sick_inc,
                autocorr_alpha * z_sick_inc_prev + innov_scale * eps_sick_inc,
            )
            z_train_3m = np.where(
                first_appearance,
                eps_train_3m,
                autocorr_alpha * z_train_3m_prev + innov_scale * eps_train_3m,
            )
            z_train_inc = np.where(
                first_appearance,
                eps_train_inc,
                autocorr_alpha * z_train_inc_prev + innov_scale * eps_train_inc,
            )
            z_jobs = np.where(
                first_appearance,
                eps_jobs,
                autocorr_alpha * z_jobs_prev + innov_scale * eps_jobs,
            )

            # Persist state for next month.
            for i, eid in enumerate(ids):
                z_state[eid] = {
                    "sick_3m": float(z_sick_3m[i]),
                    "sick_inc": float(z_sick_inc[i]),
                    "train_3m": float(z_train_3m[i]),
                    "train_inc": float(z_train_inc[i]),
                    "jobs": float(z_jobs[i]),
                }

            # Copula transform N(0,1) → uniform → gamma / Poisson.
            # Anti-correlate the 3M and increment draws so that an employee
            # whose persistent 3M is high tends to have a relatively *low*
            # 6M increment — this gives the ratio SICK_LEAVE_3M /
            # SICK_LEAVE_6M a meaningful spread across employees and
            # preserves its persistence. Without the negative coupling the
            # increment noise would wash out the ratio even when the 3M
            # carries an AR(1). Coupling coefficient 0.5 picked so that
            # the increment retains some independent variance.
            u_sick_3m = np.clip(stats.norm.cdf(z_sick_3m), 1e-9, 1.0 - 1e-9)
            z_sick_inc_adj = -0.5 * z_sick_3m + np.sqrt(1.0 - 0.25) * z_sick_inc
            u_sick_inc = np.clip(stats.norm.cdf(z_sick_inc_adj), 1e-9, 1.0 - 1e-9)
            u_train_3m = np.clip(stats.norm.cdf(z_train_3m), 1e-9, 1.0 - 1e-9)
            z_train_inc_adj = -0.5 * z_train_3m + np.sqrt(1.0 - 0.25) * z_train_inc
            u_train_inc = np.clip(stats.norm.cdf(z_train_inc_adj), 1e-9, 1.0 - 1e-9)
            u_jobs = np.clip(stats.norm.cdf(z_jobs), 1e-9, 1.0 - 1e-9)

            snap["SICK_LEAVE_3M"] = np.round(
                stats.gamma.ppf(u_sick_3m, a=sick3_shape, scale=sick3_scale), 2
            )
            snap["SICK_LEAVE_6M"] = snap["SICK_LEAVE_3M"] + stats.gamma.ppf(
                u_sick_inc, a=sick_inc_shape, scale=sick_inc_scale
            )
            snap["TRAINING_HRS_3M"] = np.round(
                stats.gamma.ppf(u_train_3m, a=train3_shape, scale=train3_scale), 1
            )
            snap["TRAINING_HRS_6M"] = snap["TRAINING_HRS_3M"] + stats.gamma.ppf(
                u_train_inc, a=train3_shape, scale=train3_scale
            )
            snap["INTERNAL_JOB_APPS_6M"] = stats.poisson.ppf(u_jobs, mu=jobapps_lambda).astype(int)

        snap["PROMO_COUNT_24M"] = rng.binomial(1, 0.08, size=len(snap))
        snap["PERF_BAND"] = rng.choice(
            [1, 2, 3, 4, 5], size=len(snap), p=[0.05, 0.15, 0.55, 0.20, 0.05]
        )
        # Salary movement: 0.5% of employees get a raise each month.
        raise_mask = rng.random(len(snap)) < 0.005
        snap.loc[raise_mask, "BASE_SALARY"] *= rng.uniform(1.02, 1.08, size=raise_mask.sum())
        active.loc[snap.index, "BASE_SALARY"] = snap["BASE_SALARY"].values

        # Risk score → monthly resignation probability.
        monthly_rate = base_rate / 3  # horizon is 3 months, per-month hazard
        logit = _risk_logit(snap, monthly_rate)
        p = _sigmoid(logit)
        resigns = rng.random(len(snap)) < p
        resigned_ids = snap.loc[resigns, "EMPLOYEE_ID"].tolist()

        snap["TENDER_DATE"] = pd.NaT
        snap.loc[resigns, "TENDER_DATE"] = asof
        for eid in resigned_ids:
            tender[eid] = asof
        # Drop resigned employees from subsequent snapshots.
        active = active[~active["EMPLOYEE_ID"].isin(resigned_ids)].copy()
        # Drop persistent state for resigned employees too, to keep the
        # dict bounded on long runs.
        if autocorr_alpha > 0.0:
            for eid in resigned_ids:
                z_state.pop(eid, None)

        rows.append(snap)

    df = pd.concat(rows, ignore_index=True)
    df["TENDER_DATE_FINAL"] = df["EMPLOYEE_ID"].map(tender)
    df = _attach_labels(df, lookahead_months=3)
    return df


def _risk_logit(snap: pd.DataFrame, monthly_rate: float) -> np.ndarray:
    """Produce a logit score blending realistic attrition drivers."""
    baseline = float(np.log(monthly_rate / (1 - monthly_rate)))
    sick_ratio = snap["SICK_LEAVE_3M"] / (snap["SICK_LEAVE_6M"].replace(0, np.nan) + 1e-6)
    training_ratio = snap["TRAINING_HRS_3M"] / (snap["TRAINING_HRS_6M"].replace(0, np.nan) + 1e-6)
    grade_shift = snap["GRADE"].map(
        {"Leadership": -0.3, "Mid Management": -0.1, "Analyst": 0.1, "Officer": 0.2}
    )
    tenure_shift = np.where(snap["EMP_LENGTH_YRS"] < 2, 0.4, 0.0) + np.where(
        snap["EMP_LENGTH_YRS"] > 15, -0.3, 0.0
    )
    perf_shift = (3 - snap["PERF_BAND"]) * 0.225  # effective weight: 0.15 * 1.5
    job_app_shift = snap["INTERNAL_JOB_APPS_6M"] * 0.35
    logit = (
        baseline
        + (sick_ratio.fillna(0.5) - 0.5) * 3.5
        + (0.5 - training_ratio.fillna(0.5)) * 2.5
        + grade_shift
        + tenure_shift
        + perf_shift
        + job_app_shift * 2.0
    )
    return logit.to_numpy()


def _attach_labels(df: pd.DataFrame, lookahead_months: int) -> pd.DataFrame:
    """Label 1 if the employee tenders resignation within the next N months."""
    tender = pd.to_datetime(df["TENDER_DATE_FINAL"])
    asof = pd.to_datetime(df["AS_OF_DATE"])
    delta_months = (tender.dt.year - asof.dt.year) * 12 + (tender.dt.month - asof.dt.month)
    df["LABEL"] = delta_months.fillna(1e6).between(0, lookahead_months - 1).astype(int)
    # Remove snapshots after an employee has already tendered.
    mask = tender.isna() | (asof <= tender)
    return df.loc[mask].reset_index(drop=True)


def _generate_recognition(
    people: pd.DataFrame, snapshot_dates: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate peer-recognition events (one row per thank-you message)."""
    senders = rng.choice(people["EMPLOYEE_ID"], size=len(people) * 12)
    receivers = rng.choice(people["EMPLOYEE_ID"], size=len(senders))
    # Drop self-loops.
    keep = senders != receivers
    senders, receivers = senders[keep], receivers[keep]
    event_dates = rng.choice(
        pd.date_range(snapshot_dates[0], snapshot_dates[-1]).values, size=len(senders)
    )
    return pd.DataFrame({"SENDER_ID": senders, "RECEIVER_ID": receivers, "EVENT_DATE": event_dates})


def _generate_intranet(employees: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Per-(employee, month) intranet activity counts."""
    out = employees[["EMPLOYEE_ID", "AS_OF_DATE"]].copy()
    out["INTRANET_SEARCHES"] = rng.poisson(6, size=len(out))
    out["INTRANET_PAGE_VIEWS"] = rng.poisson(30, size=len(out))
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
