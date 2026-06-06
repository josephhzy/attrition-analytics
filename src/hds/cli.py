"""Command-line interface.

Five commands:

* ``hds demo`` — end-to-end run on synthetic data, writes artefacts.
* ``hds train`` — train a model and save it.
* ``hds predict`` — score a single month.
* ``hds compare`` — train every candidate estimator and write a side-by-side report.
* ``hds report`` — print the summary table for a saved model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from hds.config import load_config
from hds.data.preprocess import preprocess_all
from hds.data.synthetic import generate
from hds.features.engineer import default_feature_columns, engineer_features
from hds.modeling.compare import compare_estimators
from hds.modeling.pipeline import FittedModel
from hds.modeling.split import time_based_split
from hds.orchestrator import (
    TrainingResult,
    artefacts_dir,
    run_scoring,
    run_training,
)

app = typer.Typer(add_completion=False, help="Attrition Analytics — HR attrition decision support.")
console = Console()


DEFAULT_CONFIG = "configs/model.yaml"


def _render_metrics(title: str, metrics: dict[str, float]) -> None:
    table = Table(title=title, show_lines=False)
    table.add_column("metric", style="cyan")
    table.add_column("value", justify="right")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(table)


def _save_artefacts(result: TrainingResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result.model.save(out / "model.joblib")
    result.threshold_sweep.to_csv(out / "threshold_sweep.csv", index=False)
    result.fairness.to_csv(out / "fairness.csv", index=False)
    result.monthly.to_csv(out / "monthly_performance.csv", index=False)
    result.capacity_curve.to_csv(out / "capacity_curve.csv", index=False)
    result.test_frame.to_parquet(out / "test_scored.parquet", index=False)
    if result.oot_frame is not None:
        result.oot_frame.to_parquet(out / "oot_scored.parquet", index=False)


@app.command()
def demo(
    config: str = typer.Option(DEFAULT_CONFIG, help="Path to YAML config."),
    output: str = typer.Option("artifacts", help="Artefacts directory."),
) -> None:
    """Run the full pipeline on synthetic data and write artefacts."""
    cfg = load_config(config)
    result = run_training(cfg)
    _render_metrics("Test-set performance", result.metrics_test)
    if result.metrics_oot is not None:
        _render_metrics("Out-of-time performance", result.metrics_oot)
    out = artefacts_dir(output)
    _save_artefacts(result, out)
    console.print(f"[green]Artefacts written to {out.resolve()}[/green]")


@app.command()
def train(
    config: str = typer.Option(DEFAULT_CONFIG),
    output: str = typer.Option("artifacts"),
) -> None:
    """Train a model using synthetic data and save it."""
    cfg = load_config(config)
    result = run_training(cfg)
    out = artefacts_dir(output)
    _save_artefacts(result, out)
    _render_metrics("Test-set performance", result.metrics_test)


@app.command()
def predict(
    asof: str = typer.Option(..., help="Snapshot date to score (YYYY-MM-DD)."),
    config: str = typer.Option(DEFAULT_CONFIG),
    model_path: str = typer.Option("artifacts/model.joblib"),
    output: str = typer.Option("artifacts/predictions.csv"),
) -> None:
    """Score a single month using a saved model."""
    cfg = load_config(config)
    model = FittedModel.load(model_path)
    scored = run_scoring(cfg, model, asof=asof)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False)
    flagged = int(scored["FLAG"].sum())
    console.print(
        f"[green]Scored {len(scored)} employees, flagged {flagged}. Wrote {output}[/green]"
    )


@app.command()
def compare(
    config: str = typer.Option(DEFAULT_CONFIG),
    output: str = typer.Option("artifacts/compare_estimators.csv"),
) -> None:
    """Train every candidate estimator and write a side-by-side report.

    Trains each estimator family on the same train/test split so the
    choice of the default model is traceable to empirical evidence rather
    than preference.
    """
    cfg = load_config(config)
    dataset = generate(country=cfg.data_filter.get("COUNTRY", "SG"), seed=cfg.random_state)
    cleaned = preprocess_all(dataset.employees, recognition=dataset.recognition, intranet=dataset.intranet)
    engineered = engineer_features(
        cleaned["employees"], recognition=cleaned.get("recognition"), intranet=cleaned.get("intranet")
    )
    split = time_based_split(
        engineered,
        date_column="AS_OF_DATE",
        train_range=(cfg.split.train_range[0], cfg.split.train_range[1]),
        test_months=cfg.split.test_months,
        out_of_time_range=(cfg.split.out_of_time_range[0], cfg.split.out_of_time_range[1]),
        remove_overlap_employees=cfg.split.remove_overlap_employees,
    )
    features = default_feature_columns(engineered)
    table = compare_estimators(split["train"], split["test"], features, cfg)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    summary = Table(title="Estimator comparison", show_lines=False)
    for col in ["estimator", "family", "auc", "brier", "lift", "fit_seconds"]:
        summary.add_column(col, justify="right" if col not in {"estimator", "family"} else "left")
    for _, row in table.iterrows():
        summary.add_row(
            str(row.get("estimator", "")),
            str(row.get("family", "")),
            f"{row.get('auc', float('nan')):.3f}",
            f"{row.get('brier', float('nan')):.3f}",
            f"{row.get('lift', float('nan')):.2f}x",
            f"{row.get('fit_seconds', float('nan')):.1f}s",
        )
    console.print(summary)
    console.print(f"[green]Wrote {output}[/green]")


@app.command()
def report(
    artefacts: str = typer.Option("artifacts"),
) -> None:
    """Pretty-print the saved monthly and fairness tables."""
    root = Path(artefacts)
    monthly = root / "monthly_performance.csv"
    fairness = root / "fairness.csv"
    if monthly.exists():
        console.rule("Monthly performance")
        console.print(pd.read_csv(monthly).to_string(index=False))
    if fairness.exists():
        console.rule("Fairness")
        console.print(pd.read_csv(fairness).to_string(index=False))


if __name__ == "__main__":
    app()
