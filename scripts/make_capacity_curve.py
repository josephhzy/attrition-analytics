"""Render the capacity curve PNG from ``artifacts/capacity_curve.csv``.

The chart is the single most stakeholder-facing plot in the project —
it translates the model into HRBP hours and net dollars. Two panels:
    1. Net value by review capacity with review cost / avoided cost
       stacked as context.
    2. Marginal $ per extra review between successive capacity points.

Saves ``docs/img/capacity_curve.png``.

Run with:
    py scripts/make_capacity_curve.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "artifacts" / "capacity_curve.csv"
OUT_PATH = REPO_ROOT / "docs" / "img" / "capacity_curve.png"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run `hds demo` first.")
    df = pd.read_csv(CSV_PATH).sort_values("review_pct").reset_index(drop=True)

    fig, (ax_net, ax_marg) = plt.subplots(1, 2, figsize=(12, 5))

    # ---- Panel 1: net value, review cost, avoided cost ----
    pct_labels = [f"{int(p * 100)}%" for p in df["review_pct"]]
    ax_net.plot(pct_labels, df["net_value"] / 1e3, marker="o", color="C2", label="Net value")
    ax_net.plot(
        pct_labels,
        df["estimated_attrition_cost_avoided"] / 1e3,
        marker="s",
        color="C0",
        linestyle="--",
        label="Attrition cost avoided",
    )
    ax_net.plot(
        pct_labels,
        df["estimated_review_cost"] / 1e3,
        marker="^",
        color="C3",
        linestyle=":",
        label="Review cost",
    )
    ax_net.set_xlabel("HRBP review capacity")
    ax_net.set_ylabel("Value ($thousand)")
    ax_net.set_title("Capacity curve — net value vs review capacity")
    ax_net.grid(alpha=0.3)
    ax_net.legend(loc="upper left")

    # ---- Panel 2: marginal net value per extra reviewer ----
    review_capacity = df["review_capacity"].to_numpy()
    net_value = df["net_value"].to_numpy()
    delta_capacity = review_capacity[1:] - review_capacity[:-1]
    delta_net = net_value[1:] - net_value[:-1]
    marginal_per_review = delta_net / delta_capacity
    segments = [
        f"{int(df['review_pct'].iloc[i] * 100)}% -> {int(df['review_pct'].iloc[i + 1] * 100)}%"
        for i in range(len(df) - 1)
    ]
    bars = ax_marg.bar(segments, marginal_per_review, color="C4")
    for bar, value in zip(bars, marginal_per_review):
        ax_marg.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"${value:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax_marg.set_xlabel("Capacity segment")
    ax_marg.set_ylabel("Net value per extra review ($)")
    ax_marg.set_title("Marginal net value per extra reviewer")
    ax_marg.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Capacity curve — synthetic benchmark "
        "($150/review, $30K/attrition, 25% intervention success)",
        fontsize=11,
    )
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {OUT_PATH}")
    print()
    print("Marginal net value per extra review:")
    for segment, value in zip(segments, marginal_per_review):
        print(f"  {segment}: ${value:.0f}")


if __name__ == "__main__":
    main()
