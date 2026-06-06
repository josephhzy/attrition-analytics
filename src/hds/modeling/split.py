"""Leakage-safe cross-validation splits.

The problem this module solves
------------------------------
Monthly HR snapshots produce many rows per employee. A naive random
``KFold`` will almost always place the same employee in both training and
test folds, so the model learns to recognise individuals rather than
general behavioural signals. Standard ``GroupKFold`` prevents that leakage
but ignores class balance — so at a ~7 % base rate a fold can easily end up
with too few positive examples to evaluate meaningfully.

:class:`StratifiedGroupKFold` combines both requirements. It assigns whole
groups (employees) to folds using a greedy heuristic that keeps the
positive rate close to the global rate in every fold.

The algorithm is deterministic given ``random_state``. It is the same
approach used as a reference implementation for scikit-learn's
experimental ``StratifiedGroupKFold`` but written from scratch here so the
repository has no awkward version pin.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator


class StratifiedGroupKFold(BaseCrossValidator):
    """K-fold that is both group-aware and stratified.

    Parameters
    ----------
    n_splits
        Number of folds. Must be at least 2.
    shuffle
        Whether to randomise the order in which groups are processed.
    random_state
        RNG seed used when ``shuffle`` is true.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: D401 — sklearn contract
        return self.n_splits

    def split(self, X, y, groups) -> Iterator[tuple[np.ndarray, np.ndarray]]:  # noqa: D401
        if groups is None:
            raise ValueError("groups is required")
        indices = np.arange(len(y))
        fold_assignments = self._assign_groups_to_folds(np.asarray(y), np.asarray(groups))
        for fold in range(self.n_splits):
            test_mask = fold_assignments == fold
            yield indices[~test_mask], indices[test_mask]

    # ------------------------------------------------------------------
    # Core heuristic
    # ------------------------------------------------------------------
    def _assign_groups_to_folds(self, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
        """Greedy class-balanced group assignment.

        For each group we know how many positives and negatives it contains.
        When ``shuffle=False``, groups are visited in decreasing order of size
        (biggest groups have the most leverage on fold balance); when
        ``shuffle=True`` (the default), groups are visited in random order.
        For each group we pick
        the fold that, after placing the group there, minimises the
        variance of the per-fold positive rate.
        """
        y = y.astype(int)
        g_series = pd.Series(groups)
        tallies = (
            pd.DataFrame({"y": y, "g": g_series.to_numpy()})
            .groupby("g")["y"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "pos", "count": "n"})
        )
        tallies["neg"] = tallies["n"] - tallies["pos"]
        order = tallies.index.to_numpy().copy()

        rng = np.random.default_rng(self.random_state)
        if self.shuffle:
            rng.shuffle(order)
        else:
            order = tallies.sort_values(["n", "pos"], ascending=False).index.to_numpy().copy()

        fold_pos = np.zeros(self.n_splits, dtype=int)
        fold_neg = np.zeros(self.n_splits, dtype=int)
        group_to_fold: dict[object, int] = {}

        for g in order:
            pos = int(tallies.at[g, "pos"])
            neg = int(tallies.at[g, "neg"])
            best_fold, best_score = 0, float("inf")
            for f in range(self.n_splits):
                fold_pos[f] += pos
                fold_neg[f] += neg
                score = _imbalance_score(fold_pos, fold_neg)
                fold_pos[f] -= pos
                fold_neg[f] -= neg
                if score < best_score:
                    best_score, best_fold = score, f
            group_to_fold[g] = best_fold
            fold_pos[best_fold] += pos
            fold_neg[best_fold] += neg

        return g_series.map(group_to_fold).to_numpy()


def _imbalance_score(pos: np.ndarray, neg: np.ndarray) -> float:
    """Variance of per-fold positive rates plus normalised fold-size variance.

    The size term is required: with rate-variance alone, the score function is
    minimised by piling every group into a single fold (because rates of
    ``[r, 0, 0, 0, 0]`` have lower variance than ``[r, r, 0, 0, 0]``). On
    heterogeneous real data this rarely manifests, but on uniform-rate uniform-
    size synthetic groups it leaves four folds empty. Adding the normalised
    size term tilts the score toward filling all folds before any concentration.
    """
    totals = pos + neg
    safe = np.where(totals == 0, 1, totals)
    rates = pos / safe
    rate_var = float(np.var(rates))
    mean_total = max(float(totals.mean()), 1.0)
    size_var = float(np.var(totals / mean_total))
    return rate_var + size_var


# ---------------------------------------------------------------------------
# Time-based split helpers
# ---------------------------------------------------------------------------
def time_based_split(
    df: pd.DataFrame,
    date_column: str,
    train_range: tuple,
    test_months: int,
    out_of_time_range: tuple,
    id_column: str = "EMPLOYEE_ID",
    remove_overlap_employees: bool = True,
) -> dict[str, pd.DataFrame]:
    """Split a frame into train / test / out-of-time partitions by date.

    Parameters
    ----------
    df
        The full employee-month frame.
    date_column
        Column containing ``AS_OF_DATE``.
    train_range
        ``(start, end)`` — inclusive start, exclusive end.
    test_months
        Number of months immediately after the train window used for
        in-time validation.
    out_of_time_range
        ``(start, end)`` — the held-out evaluation window.
    id_column
        Grouping column (employee id).
    remove_overlap_employees
        If true, drop from the training set any employee who also appears in
        the test or out-of-time sets. This is an aggressive guard against
        per-employee memorisation.
    """
    dates = pd.to_datetime(df[date_column])
    t_start, t_end = pd.Timestamp(train_range[0]), pd.Timestamp(train_range[1])
    oot_start, oot_end = (
        pd.Timestamp(out_of_time_range[0]),
        pd.Timestamp(out_of_time_range[1]),
    )
    test_start = t_end
    test_end = test_start + pd.DateOffset(months=test_months)

    train = df[(dates >= t_start) & (dates < t_end)].copy()
    test = df[(dates >= test_start) & (dates < test_end)].copy()
    oot = df[(dates >= oot_start) & (dates < oot_end)].copy()

    if remove_overlap_employees:
        overlap = set(test[id_column]).union(oot[id_column])
        train = train[~train[id_column].isin(overlap)].copy()

    return {"train": train, "test": test, "out_of_time": oot}
