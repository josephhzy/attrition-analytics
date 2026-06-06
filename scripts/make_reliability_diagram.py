"""Render the reliability diagram from the scored test parquet.

Follows the methodology described in ``evaluation/CALIBRATION.md``.
Saves ``docs/img/reliability_diagram.png``.

Run with:
    py scripts/make_reliability_diagram.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORED_PATH = REPO_ROOT / "artifacts" / "test_scored.parquet"
OUT_PATH = REPO_ROOT / "docs" / "img" / "reliability_diagram.png"

N_BINS = 10


def reliability_table(y_true: np.ndarray, scores: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Decile-binned reliability table (mean predicted vs observed rate)."""
    df = pd.DataFrame({"y": y_true, "p": scores})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    out = (
        df.groupby("bin", observed=True)
        .agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean"))
        .reset_index(drop=True)
    )
    out["gap"] = out["obs_rate"] - out["mean_pred"]
    return out


def main() -> None:
    if not SCORED_PATH.exists():
        raise FileNotFoundError(
            f"Missing {SCORED_PATH}. Run `hds demo` or `hds train` to produce it."
        )
    df = pd.read_parquet(SCORED_PATH)
    y = df["LABEL"].to_numpy().astype(int)
    p = df["SCORE"].to_numpy()

    table = reliability_table(y, p, N_BINS)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.plot(table["mean_pred"], table["obs_rate"], marker="o", color="C0", label="LogReg (default)")
    # Decile width as a rug along the x-axis.
    ax.scatter(table["mean_pred"], [-0.01] * len(table), marker="|", color="C0", alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1)
    ax.set_xlabel("Mean predicted probability (per decile)")
    ax.set_ylabel("Observed positive rate")
    ax.set_title("Reliability diagram — default LogReg (synthetic test set)")
    ax.grid(alpha=0.3)

    # Annotate base rate for context.
    base = y.mean()
    ax.axhline(base, color="C3", linestyle=":", alpha=0.6, label=f"Base rate {base:.3f}")
    ax.legend(loc="upper left")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("=== Reliability table ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print(f"Saved: {OUT_PATH}")
    print(f"Base rate: {base:.4f}")
    print(
        f"Max |gap|: {table['gap'].abs().max():.4f} "
        f"(positive = model under-predicts, negative = over-predicts)"
    )


if __name__ == "__main__":
    main()
