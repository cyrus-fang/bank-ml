"""Unified evaluation framework for model metrics, subgroup analysis, and markdown reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
  accuracy_score,
  average_precision_score,
  f1_score,
  precision_score,
  recall_score,
  roc_auc_score,
)


@dataclass
class EvaluationResult:
  """Container for model evaluation outputs."""

  model_name: str
  metrics: dict[str, float]
  subgroup_metrics: dict[str, dict[str, float]]
  report_markdown: str


class ModelEvaluator:
  """Evaluator with a unified interface for binary classification models."""

  def evaluate(
    self,
    model: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    model_name: str,
    subgroup_series: pd.Series | None = None,
    subgroup_name: str = "income_segment",
    shap_section: str | None = None,
  ) -> EvaluationResult:
    """Evaluate one model and return metrics plus markdown report."""
    y_true: np.ndarray = np.asarray(y_test)
    y_prob: np.ndarray = model.predict_proba(X_test)[:, 1]
    y_pred: np.ndarray = model.predict(X_test)

    metrics: dict[str, float] = {
      "accuracy": float(accuracy_score(y_true, y_pred)),
      "precision": float(precision_score(y_true, y_pred, zero_division=0)),
      "recall": float(recall_score(y_true, y_pred, zero_division=0)),
      "f1": float(f1_score(y_true, y_pred, zero_division=0)),
      "roc_auc": float(roc_auc_score(y_true, y_prob)),
      "pr_auc": float(average_precision_score(y_true, y_prob)),
    }

    subgroup_metrics: dict[str, dict[str, float]] = {}
    if subgroup_series is not None:
      subgroup_metrics = self._evaluate_subgroups(y_true, y_pred, y_prob, subgroup_series, subgroup_name)

    report_markdown: str = self._build_markdown_report(model_name, metrics, subgroup_metrics, shap_section)
    return EvaluationResult(model_name, metrics, subgroup_metrics, report_markdown)

  def compare_models(self, a: EvaluationResult, b: EvaluationResult) -> str:
    """Compare two evaluation results and return markdown summary."""
    lines: list[str] = [
      "## Model Comparison",
      "",
      f"- Model A: `{a.model_name}`",
      f"- Model B: `{b.model_name}`",
      "",
      "| Metric | Model A | Model B | Better |",
      "|---|---:|---:|---|",
    ]

    higher_is_better: list[str] = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    for metric in higher_is_better:
      a_val: float = a.metrics.get(metric, float("nan"))
      b_val: float = b.metrics.get(metric, float("nan"))
      better: str = a.model_name if a_val >= b_val else b.model_name
      lines.append(f"| {metric} | {a_val:.4f} | {b_val:.4f} | {better} |")

    a_wins: int = sum(1 for m in higher_is_better if a.metrics[m] >= b.metrics[m])
    b_wins: int = len(higher_is_better) - a_wins
    winner: str = a.model_name if a_wins >= b_wins else b.model_name
    lines.extend(["", f"**Overall better model on this test set: `{winner}`**"])
    return "\n".join(lines)

  def _evaluate_subgroups(
    self,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    subgroup_series: pd.Series,
    subgroup_name: str,
  ) -> dict[str, dict[str, float]]:
    """Compute metrics per subgroup (e.g., income buckets)."""
    result: dict[str, dict[str, float]] = {}
    group_array: np.ndarray = np.asarray(subgroup_series.astype(str))
    for group in sorted(np.unique(group_array)):
      mask: np.ndarray = (group_array == group)
      if mask.sum() < 5:
        continue
      yt: np.ndarray = y_true[mask]
      yp: np.ndarray = y_pred[mask]
      ypr: np.ndarray = y_prob[mask]
      if len(np.unique(yt)) < 2:
        continue
      result[f"{subgroup_name}:{group}"] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "roc_auc": float(roc_auc_score(yt, ypr)),
        "pr_auc": float(average_precision_score(yt, ypr)),
      }
    return result

  def _build_markdown_report(
    self,
    model_name: str,
    metrics: dict[str, float],
    subgroup_metrics: dict[str, dict[str, float]],
    shap_section: str | None,
  ) -> str:
    """Build markdown evaluation report string."""
    lines: list[str] = [
      f"# Evaluation Report - {model_name}",
      "",
      "## Overall Metrics",
      "",
      "| Metric | Value |",
      "|---|---:|",
    ]
    for k, v in metrics.items():
      lines.append(f"| {k} | {v:.4f} |")

    lines.extend(["", "## Subgroup Analysis"])
    if not subgroup_metrics:
      lines.append("\nNo subgroup metrics available.")
    else:
      lines.extend(["", "| Group | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |", "|---|---:|---:|---:|---:|---:|---:|"])
      for group, vals in subgroup_metrics.items():
        lines.append(
          f"| {group} | {vals['accuracy']:.4f} | {vals['precision']:.4f} | {vals['recall']:.4f} | {vals['f1']:.4f} | {vals['roc_auc']:.4f} | {vals['pr_auc']:.4f} |"
        )

    lines.extend(["", "## SHAP Analysis"])
    lines.append(shap_section if shap_section else "SHAP analysis not provided.")
    return "\n".join(lines)


def save_markdown_report(report: str, path: Path) -> None:
  """Save markdown report to disk."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
  """Simple smoke test for evaluator markdown generation."""
  rng = np.random.default_rng(42)
  y = rng.integers(0, 2, size=200)

  class DummyModel:
    def predict_proba(self, X):
      p = np.clip(0.2 + 0.6 * rng.random(len(X)), 0, 1)
      return np.column_stack([1 - p, p])

    def predict(self, X):
      return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

  evaluator = ModelEvaluator()
  X = pd.DataFrame({"a": rng.normal(size=200)})
  income_bins = pd.cut(rng.normal(80000, 20000, 200), bins=[0, 50000, 90000, 200000], labels=["low", "mid", "high"])
  res = evaluator.evaluate(DummyModel(), X, y, "dummy", subgroup_series=income_bins, shap_section="SHAP summary placeholder")
  save_markdown_report(res.report_markdown, Path("models/reports/dummy_eval.md"))
  print("Saved:", Path("models/reports/dummy_eval.md"))
