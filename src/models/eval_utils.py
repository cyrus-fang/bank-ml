"""Shared evaluation metrics and plotting utilities for model training."""

from __future__ import annotations  # Enable postponed evaluation of type hints

from pathlib import Path  # File path handling
from typing import Any  # Generic dict value type

import matplotlib.pyplot as plt  # Plotting library
import numpy as np  # Numerical arrays for metrics
import seaborn as sns  # Statistical visualization
from sklearn.metrics import (  # Classification metrics
  accuracy_score,
  classification_report,
  confusion_matrix,
  f1_score,
  precision_score,
  recall_score,
  roc_auc_score,
  roc_curve,
)
from sklearn.preprocessing import label_binarize  # One-hot encode labels for multi-class ROC


def compute_binary_metrics(
  y_true: np.ndarray,
  y_pred: np.ndarray,
  y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
  """
  Compute standard binary classification evaluation metrics.

  Args:
    y_true: Ground-truth binary labels.
    y_pred: Predicted binary labels.
    y_prob: Predicted positive-class probabilities (optional, for ROC-AUC).

  Returns:
    Dictionary with accuracy, precision, recall, f1, roc_auc, and confusion_matrix.
  """
  metrics: dict[str, Any] = {  # Initialize metrics dictionary
    "accuracy": accuracy_score(y_true, y_pred),  # Overall accuracy
    "precision": precision_score(y_true, y_pred, zero_division=0),  # Positive precision
    "recall": recall_score(y_true, y_pred, zero_division=0),  # Positive recall
    "f1": f1_score(y_true, y_pred, zero_division=0),  # F1 score
    "confusion_matrix": confusion_matrix(y_true, y_pred),  # Confusion matrix array
  }  # End metrics dict
  if y_prob is not None:  # Compute ROC-AUC when probabilities are provided
    metrics["roc_auc"] = roc_auc_score(y_true, y_prob)  # Area under ROC curve
  return metrics  # Return computed metrics


def print_binary_metrics(metrics: dict[str, Any], title: str = "Evaluation Metrics") -> None:
  """
  Print binary classification metrics to stdout.

  Args:
    metrics: Metrics dictionary from compute_binary_metrics.
    title: Section header string.
  """
  print(f"\n=== {title} ===")  # Print section header
  print(f"Accuracy:  {metrics['accuracy']:.4f}")  # Print accuracy
  print(f"Precision: {metrics['precision']:.4f}")  # Print precision
  print(f"Recall:    {metrics['recall']:.4f}")  # Print recall
  print(f"F1:        {metrics['f1']:.4f}")  # Print F1 score
  if "roc_auc" in metrics:  # Print ROC-AUC when available
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")  # Print ROC-AUC
  print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")  # Print confusion matrix


def plot_confusion_matrix(
  cm: np.ndarray,
  labels: list[str],
  title: str,
  save_path: Path,
) -> None:
  """
  Plot and save a confusion matrix heatmap.

  Args:
    cm: Confusion matrix array.
    labels: Class label names for axes.
    title: Plot title.
    save_path: Output file path for the figure.
  """
  fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axes
  sns.heatmap(  # Draw heatmap
    cm,  # Confusion matrix values
    annot=True,  # Show cell values
    fmt="d",  # Integer format
    cmap="Blues",  # Color palette
    xticklabels=labels,  # X-axis class labels
    yticklabels=labels,  # Y-axis class labels
    ax=ax,  # Target axes
  )  # End heatmap
  ax.set_xlabel("Predicted")  # X-axis label
  ax.set_ylabel("Actual")  # Y-axis label
  ax.set_title(title)  # Plot title
  plt.tight_layout()  # Adjust layout
  save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
  fig.savefig(save_path, dpi=150)  # Save figure to disk
  plt.close(fig)  # Close figure to free memory


def plot_roc_curve(
  y_true: np.ndarray,
  y_prob: np.ndarray,
  title: str,
  save_path: Path,
) -> None:
  """
  Plot and save a binary ROC curve.

  Args:
    y_true: Ground-truth binary labels.
    y_prob: Predicted positive-class probabilities.
    title: Plot title.
    save_path: Output file path for the figure.
  """
  fpr, tpr, _ = roc_curve(y_true, y_prob)  # Compute ROC curve points
  auc_val: float = roc_auc_score(y_true, y_prob)  # Compute AUC score
  fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axes
  ax.plot(fpr, tpr, label=f"ROC-AUC = {auc_val:.4f}", linewidth=2)  # Plot ROC curve
  ax.plot([0, 1], [0, 1], "k--", label="Random", linewidth=1)  # Plot diagonal baseline
  ax.set_xlabel("False Positive Rate")  # X-axis label
  ax.set_ylabel("True Positive Rate")  # Y-axis label
  ax.set_title(title)  # Plot title
  ax.legend(loc="lower right")  # Show legend
  plt.tight_layout()  # Adjust layout
  save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
  fig.savefig(save_path, dpi=150)  # Save figure to disk
  plt.close(fig)  # Close figure to free memory


def plot_precision_recall_curve(
  y_true: np.ndarray,
  y_prob: np.ndarray,
  title: str,
  save_path: Path,
) -> None:
  """
  Plot and save a Precision-Recall curve (preferred for imbalanced data).

  Args:
    y_true: Ground-truth binary labels.
    y_prob: Predicted positive-class probabilities.
    title: Plot title.
    save_path: Output file path for the figure.
  """
  from sklearn.metrics import average_precision_score, precision_recall_curve  # PR curve metrics

  precision, recall, _ = precision_recall_curve(y_true, y_prob)  # Compute PR curve points
  ap_score: float = average_precision_score(y_true, y_prob)  # Compute average precision
  fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axes
  ax.plot(recall, precision, label=f"AP = {ap_score:.4f}", linewidth=2)  # Plot PR curve
  ax.set_xlabel("Recall")  # X-axis label
  ax.set_ylabel("Precision")  # Y-axis label
  ax.set_title(title)  # Plot title
  ax.legend(loc="upper right")  # Show legend
  plt.tight_layout()  # Adjust layout
  save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
  fig.savefig(save_path, dpi=150)  # Save figure to disk
  plt.close(fig)  # Close figure to free memory


def plot_feature_importance(
  importances: np.ndarray,
  feature_names: list[str],
  title: str,
  save_path: Path,
  top_k: int = 10,
) -> None:
  """
  Plot and save a horizontal bar chart of top-K feature importances.

  Args:
    importances: Feature importance values.
    feature_names: Names corresponding to each importance value.
    title: Plot title.
    save_path: Output file path for the figure.
    top_k: Number of top features to display.
  """
  sorted_idx: np.ndarray = np.argsort(importances)[::-1][:top_k]  # Indices of top-K features
  top_names: list[str] = [feature_names[i] for i in sorted_idx]  # Top feature names
  top_values: np.ndarray = importances[sorted_idx]  # Top importance values
  fig, ax = plt.subplots(figsize=(10, 6))  # Create figure and axes
  ax.barh(range(len(top_names)), top_values, color="steelblue")  # Draw horizontal bars
  ax.set_yticks(range(len(top_names)))  # Set y-tick positions
  ax.set_yticklabels(top_names)  # Set y-tick labels
  ax.invert_yaxis()  # Highest importance at top
  ax.set_xlabel("Importance")  # X-axis label
  ax.set_title(title)  # Plot title
  plt.tight_layout()  # Adjust layout
  save_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
  fig.savefig(save_path, dpi=150)  # Save figure to disk
  plt.close(fig)  # Close figure to free memory


def get_pipeline_feature_names(preprocessor) -> list[str]:  # noqa: ANN001
  """
  Extract output feature names from a fitted feature-engineering pipeline.

  Args:
    preprocessor: Fitted sklearn Pipeline with derived_features and column_transformer steps.

  Returns:
    List of feature names after preprocessing.
  """
  ct = preprocessor.named_steps["column_transformer"]  # Get fitted ColumnTransformer
  names: list[str] = []  # Accumulate feature names
  for step_name, transformer, columns in ct.transformers_:  # Iterate transformer groups
    if step_name == "numeric":  # Numeric feature group
      names.extend(columns)  # Use original numeric column names
    elif step_name == "categorical":  # Categorical feature group
      ohe = transformer.named_steps["onehot"]  # Get fitted OneHotEncoder
      names.extend(ohe.get_feature_names_out(columns).tolist())  # Expand one-hot names
  return names  # Return full feature name list
