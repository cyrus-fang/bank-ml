"""Bootstrap-based A/B testing framework for credit scoring model comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.etl.feature_engine import FeaturePreprocessorWrapper
from src.evaluation.evaluator import ModelEvaluator, save_markdown_report
from src.models.credit_scoring import LABEL_COL, load_credit_data, split_train_val_test
from src.utils.config import Config, config


@dataclass
class ABTestResult:
  """Container for A/B test aggregate outputs."""

  model_a_metrics: dict[str, float]
  model_b_metrics: dict[str, float]
  confidence_interval: tuple[float, float]
  significant: bool
  winner: str


def _metric_diff_bootstrap(
  y_true: np.ndarray,
  prob_a: np.ndarray,
  prob_b: np.ndarray,
  n_bootstrap: int = 1000,
  random_seed: int = 42,
) -> tuple[float, float]:
  """Bootstrap CI for AUC difference: model_b - model_a."""
  rng = np.random.default_rng(random_seed)
  diffs: list[float] = []
  n: int = len(y_true)
  for _ in range(n_bootstrap):
    idx = rng.integers(0, n, n)
    y_s = y_true[idx]
    if len(np.unique(y_s)) < 2:
      continue
    diffs.append(roc_auc_score(y_s, prob_b[idx]) - roc_auc_score(y_s, prob_a[idx]))
  if not diffs:
    return (0.0, 0.0)
  return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def _build_challenger_rf() -> Pipeline:
  """Build challenger RandomForest on same credit task for A/B."""
  return Pipeline([
    ("preprocessor", FeaturePreprocessorWrapper("credit")),
    (
      "classifier",
      RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
      ),
    ),
  ])


def run_ab_test(cfg: Config | None = None) -> ABTestResult:
  """Run baseline-vs-challenger A/B test on same credit test set."""
  if cfg is None:
    cfg = config

  df: pd.DataFrame = load_credit_data(cfg)
  X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, LABEL_COL, cfg.data.random_seed)

  baseline: Pipeline = joblib.load(cfg.credit_model_path)
  challenger: Pipeline = _build_challenger_rf()
  challenger.fit(pd.concat([X_train, X_val], axis=0), pd.concat([y_train, y_val], axis=0))

  y_prob_a: np.ndarray = baseline.predict_proba(X_test)[:, 1]
  y_pred_a: np.ndarray = baseline.predict(X_test)
  y_prob_b: np.ndarray = challenger.predict_proba(X_test)[:, 1]
  y_pred_b: np.ndarray = challenger.predict(X_test)

  metrics_a: dict[str, float] = {
    "accuracy": float(accuracy_score(y_test, y_pred_a)),
    "precision": float(precision_score(y_test, y_pred_a, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred_a, zero_division=0)),
    "f1": float(f1_score(y_test, y_pred_a, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, y_prob_a)),
  }
  metrics_b: dict[str, float] = {
    "accuracy": float(accuracy_score(y_test, y_pred_b)),
    "precision": float(precision_score(y_test, y_pred_b, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred_b, zero_division=0)),
    "f1": float(f1_score(y_test, y_pred_b, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, y_prob_b)),
  }

  ci_low, ci_high = _metric_diff_bootstrap(y_test.to_numpy(), y_prob_a, y_prob_b)
  significant: bool = not (ci_low <= 0.0 <= ci_high)
  winner: str = "RandomForest (B)" if metrics_b["roc_auc"] >= metrics_a["roc_auc"] else "LightGBM (A)"

  lines: list[str] = [
    "# A/B Test Report",
    "",
    "- Model A (baseline): LightGBM",
    "- Model B (challenger): Random Forest",
    "",
    "## Metrics",
    "",
    "| Metric | A | B |",
    "|---|---:|---:|",
  ]
  for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    lines.append(f"| {k} | {metrics_a[k]:.4f} | {metrics_b[k]:.4f} |")
  lines.extend(
    [
      "",
      "## Bootstrap CI (B - A on ROC-AUC)",
      "",
      f"- 95% CI: [{ci_low:.4f}, {ci_high:.4f}]",
      f"- Statistically significant: **{'Yes' if significant else 'No'}**",
      f"- Winner: **{winner}**",
    ]
  )

  save_markdown_report("\n".join(lines), Path("models/reports/ab_test_report.md"))

  evaluator = ModelEvaluator()
  income_bins = pd.cut(X_test["income"], bins=[0, 50000, 90000, 300000], labels=["low", "mid", "high"])
  res_a = evaluator.evaluate(baseline, X_test, y_test, "LightGBM (A)", subgroup_series=income_bins)
  res_b = evaluator.evaluate(challenger, X_test, y_test, "RandomForest (B)", subgroup_series=income_bins)
  comp = evaluator.compare_models(res_a, res_b)
  save_markdown_report(comp, Path("models/reports/ab_model_comparison.md"))

  return ABTestResult(metrics_a, metrics_b, (ci_low, ci_high), significant, winner)


if __name__ == "__main__":
  """Run A/B test and print key summary."""
  result = run_ab_test()
  print("A metrics:", result.model_a_metrics)
  print("B metrics:", result.model_b_metrics)
  print("95% CI:", result.confidence_interval)
  print("Significant:", result.significant)
  print("Winner:", result.winner)
