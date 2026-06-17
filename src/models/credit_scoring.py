"""LightGBM credit scoring model with sklearn Pipeline."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths
from typing import Any  # Generic dict value type

import joblib  # Serialize trained pipeline to disk
import lightgbm as lgb  # LightGBM gradient boosting library
import numpy as np  # Numerical arrays
import pandas as pd  # Tabular data loading
import shap  # SHAP explainability for tree models
import matplotlib.pyplot as plt  # Plot SHAP figures
from lightgbm import LGBMClassifier, early_stopping  # LightGBM classifier and callback
from sklearn.metrics import precision_recall_curve  # PR curve for threshold tuning
from sklearn.model_selection import train_test_split  # Train/val/test splitting
from sklearn.pipeline import Pipeline  # Chain preprocessing and model steps
from tqdm import tqdm  # Progress bar for training workflow

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.etl.feature_engine import FeaturePreprocessorWrapper  # Imblearn-compatible preprocessor wrapper
from src.models.eval_utils import (  # Shared evaluation utilities
  compute_binary_metrics,
  get_pipeline_feature_names,
  plot_confusion_matrix,
  plot_feature_importance,
  plot_roc_curve,
  print_binary_metrics,
)
from src.utils.config import Config, config  # Project configuration


LABEL_COL: str = "has_defaulted"  # Binary target column name for credit scoring


def load_credit_data(cfg: Config) -> pd.DataFrame:
  """
  Load cleaned credit customer data from the processed directory.

  Args:
    cfg: Project configuration with data paths.

  Returns:
    Cleaned credit DataFrame.
  """
  if not cfg.credit_processed_path.exists():  # Check if processed data exists
    from src.etl.cleaner import clean_credit_data  # Import cleaner lazily
    from src.etl.data_loader import generate_and_save_data  # Import data generator

    generate_and_save_data()  # Generate raw data if missing
    df, _ = clean_credit_data()  # Clean and save credit data
    return df  # Return freshly cleaned DataFrame
  return pd.read_csv(cfg.credit_processed_path)  # Load existing processed CSV


def split_train_val_test(
  df: pd.DataFrame,
  label_col: str,
  random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
  """
  Split data into 70% train, 15% validation, and 15% test sets (stratified).

  Args:
    df: Input DataFrame with features and label.
    label_col: Name of the target column.
    random_state: Random seed for reproducibility.

  Returns:
    Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).
  """
  feature_cols: list[str] = [c for c in df.columns if c != label_col]  # All non-label columns
  X: pd.DataFrame = df[feature_cols]  # Feature matrix
  y: pd.Series = df[label_col]  # Target vector

  X_temp, X_test, y_temp, y_test = train_test_split(  # First split: 85% temp, 15% test
    X, y, test_size=0.15, random_state=random_state, stratify=y,
  )  # End first split
  val_ratio: float = 0.15 / 0.85  # Validation fraction of the temp set (= 15% of total)
  X_train, X_val, y_train, y_val = train_test_split(  # Second split: 70% train, 15% val
    X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp,
  )  # End second split

  return X_train, X_val, X_test, y_train, y_val, y_test  # Return all six splits


def build_credit_pipeline(scale_pos_weight: float = 1.0) -> Pipeline:
  """
  Build sklearn Pipeline combining feature preprocessing and LightGBM classifier.

  Args:
    scale_pos_weight: Weight for the positive class to handle imbalance.

  Returns:
    Unfitted Pipeline with preprocessor and classifier steps.
  """
  classifier: LGBMClassifier = LGBMClassifier(  # Configure LightGBM binary classifier
    objective="binary",  # Binary classification objective
    metric="auc",  # Optimize AUC during training
    n_estimators=200,  # Maximum number of boosting rounds
    learning_rate=0.05,  # Shrinkage rate per tree
    max_depth=6,  # Maximum tree depth
    num_leaves=31,  # Maximum number of leaves per tree
    min_child_samples=50,  # Minimum samples required in a leaf
    scale_pos_weight=scale_pos_weight,  # Upweight positive (default) class
    random_state=42,  # Random seed for reproducibility
    verbose=-1,  # Suppress default LightGBM logging (tqdm used instead)
    force_col_wise=True,  # Force column-wise histogram building for stability
  )  # End LGBMClassifier config

  pipeline: Pipeline = Pipeline([  # Assemble end-to-end pipeline
    ("preprocessor", FeaturePreprocessorWrapper("credit")),  # Feature engineering wrapper step
    ("classifier", classifier),  # LightGBM classification step
  ])  # End pipeline definition

  return pipeline  # Return unfitted pipeline


def train_credit_model(cfg: Config | None = None) -> tuple[Pipeline, dict[str, Any]]:
  """
  Train LightGBM credit scoring model with early stopping on validation set.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (fitted Pipeline, test-set metrics dictionary).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cfg.ensure_directories()  # Create required directories
  plots_dir: Path = cfg.model.plots_dir / "credit"  # Output directory for credit plots

  steps: list[str] = ["Loading data", "Splitting data", "Building pipeline", "Training model", "Evaluating"]  # Step labels
  pbar = tqdm(total=len(steps), desc="Credit Scoring")  # Initialize progress bar

  pbar.set_description(steps[0])  # Update progress description
  df: pd.DataFrame = load_credit_data(cfg)  # Load cleaned credit data
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[1])  # Update progress description
  X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(  # Stratified split
    df, LABEL_COL, random_state=cfg.data.random_seed,
  )  # End data split
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[2])  # Update progress description
  pos_count: int = int((y_train == 1).sum())  # Count positive (default) samples in train set
  neg_count: int = int((y_train == 0).sum())  # Count negative (non-default) samples in train set
  pipeline: Pipeline = build_credit_pipeline(scale_pos_weight=neg_count / max(pos_count, 1))  # Build pipeline
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[3])  # Update progress description
  preprocessor: FeaturePreprocessorWrapper = pipeline.named_steps["preprocessor"]  # Access preprocessor
  classifier_step: LGBMClassifier = pipeline.named_steps["classifier"]  # Access classifier

  preprocessor.fit(X_train, y_train)  # Fit preprocessor on training data
  X_train_transformed: np.ndarray = preprocessor.transform(X_train)  # Transform training features
  X_val_transformed: np.ndarray = preprocessor.transform(X_val)  # Transform validation features

  classifier_step.fit(  # Fit classifier with early stopping on validation set
    X_train_transformed, y_train,  # Transformed training data
    eval_set=[(X_val_transformed, y_val)],  # Validation set for early stopping
    eval_metric="auc",  # Explicit evaluation metric for early stopping
    callbacks=[early_stopping(stopping_rounds=20, verbose=False)],  # Stop after 20 stagnant rounds
  )  # End classifier fit
  best_iter: int = getattr(classifier_step, "best_iteration_", classifier_step.n_estimators)  # Best iteration
  print(f"LightGBM best iteration: {best_iter}")  # Print early-stopping result

  # Tune decision threshold on validation set for imbalanced binary classification
  val_proba: np.ndarray = classifier_step.predict_proba(X_val_transformed)[:, 1]  # Validation probabilities
  precisions, recalls, thresholds = precision_recall_curve(y_val, val_proba)  # PR curve arrays
  f1_scores: np.ndarray = 2 * precisions * recalls / (precisions + recalls + 1e-8)  # F1 at each threshold
  best_threshold: float = float(thresholds[np.argmax(f1_scores)])  # Threshold maximizing validation F1
  print(f"Optimal decision threshold (val F1): {best_threshold:.4f}")  # Print tuned threshold
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[4])  # Update progress description
  y_prob: np.ndarray = pipeline.predict_proba(X_test)[:, 1]  # Predict positive-class probability
  y_pred: np.ndarray = (y_prob >= best_threshold).astype(int)  # Apply tuned threshold for predictions
  metrics: dict[str, Any] = compute_binary_metrics(y_test.values, y_pred, y_prob)  # Compute metrics
  pbar.update(1)  # Advance progress bar
  pbar.close()  # Close progress bar

  print_binary_metrics(metrics, title="Credit Scoring — Test Set")  # Print metrics to stdout

  # Plot ROC curve
  plot_roc_curve(  # Save ROC curve plot
    y_test.values, y_prob,  # True labels and predicted probabilities
    title="Credit Scoring — ROC Curve",  # Plot title
    save_path=plots_dir / "roc_curve.png",  # Output file path
  )  # End ROC plot

  # Plot confusion matrix heatmap
  plot_confusion_matrix(  # Save confusion matrix plot
    metrics["confusion_matrix"],  # Confusion matrix array
    labels=["No Default", "Default"],  # Class label names
    title="Credit Scoring — Confusion Matrix",  # Plot title
    save_path=plots_dir / "confusion_matrix.png",  # Output file path
  )  # End confusion matrix plot

  # Plot top-10 feature importances
  classifier: LGBMClassifier = pipeline.named_steps["classifier"]  # Access fitted classifier
  importances: np.ndarray = classifier.feature_importances_  # Get LightGBM feature importances
  feature_names: list[str] = get_pipeline_feature_names(preprocessor.pipeline_)  # Map to feature names
  if len(feature_names) != len(importances):  # Fallback when name count mismatches
    feature_names = [f"feature_{i}" for i in range(len(importances))]  # Generic feature names

  top_k: int = 10  # Number of top features to display
  top_idx: np.ndarray = np.argsort(importances)[::-1][:top_k]  # Indices of top-10 features
  print(f"\n=== Top {top_k} Feature Importances ===")  # Print section header
  for rank, idx in enumerate(top_idx, start=1):  # Iterate top features
    print(f"  {rank:2d}. {feature_names[idx]:40s}  {importances[idx]:.4f}")  # Print rank and score

  plot_feature_importance(  # Save feature importance bar chart
    importances, feature_names,  # Importance values and names
    title=f"Credit Scoring — Top {top_k} Feature Importances",  # Plot title
    save_path=plots_dir / "feature_importance.png",  # Output file path
    top_k=top_k,  # Number of features to plot
  )  # End importance plot

  shap_section: str = _run_shap_analysis(classifier, preprocessor.transform(X_test), feature_names, plots_dir)  # Generate SHAP artifacts

  report_path: Path = cfg.model.model_dir / "reports" / "credit_shap_report.md"  # Markdown report path
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text("# Credit Model SHAP Report\n\n" + shap_section, encoding="utf-8")

  pipeline.threshold_ = best_threshold  # Store tuned threshold on pipeline for inference

  joblib.dump(pipeline, cfg.credit_model_path)  # Save fitted pipeline to disk
  print(f"\nModel saved to: {cfg.credit_model_path}")  # Print save path
  print(f"Plots saved to: {plots_dir}")  # Print plots directory

  return pipeline, metrics  # Return fitted pipeline and test metrics


def _run_shap_analysis(
  classifier: LGBMClassifier,
  X_transformed: np.ndarray,
  feature_names: list[str],
  plots_dir: Path,
) -> str:
  """Run SHAP summary and single-sample explanation for LightGBM."""
  sample_size: int = min(1000, len(X_transformed))
  X_sample: np.ndarray = X_transformed[:sample_size]
  explainer = shap.TreeExplainer(classifier)
  shap_values = explainer.shap_values(X_sample)
  if isinstance(shap_values, list):
    sv = np.asarray(shap_values[1])
  else:
    sv = np.asarray(shap_values)

  if sv.ndim == 3:  # Handle models returning per-class SHAP tensors
    sv = sv[:, :, 1]

  plots_dir.mkdir(parents=True, exist_ok=True)
  summary_path: Path = plots_dir / "shap_summary.png"
  shap.summary_plot(sv, X_sample, feature_names=feature_names, show=False)
  plt.tight_layout()
  plt.savefig(summary_path, dpi=150)
  plt.close()

  single_idx: int = 0
  single_path: Path = plots_dir / "shap_single_sample.png"
  shap.plots._waterfall.waterfall_legacy(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value, sv[single_idx], feature_names=feature_names, max_display=12, show=False)
  plt.tight_layout()
  plt.savefig(single_path, dpi=150)
  plt.close()

  top_idx = np.argsort(np.abs(sv[single_idx]))[::-1][:5]
  top_feats = [f"- `{feature_names[i]}`: SHAP={sv[single_idx][i]:.4f}" for i in top_idx]
  return "\n".join([
    "SHAP summary and single-sample explanation generated.",
    f"- Summary plot: `{summary_path}`",
    f"- Single sample plot: `{single_path}`",
    "- Top contributing features for sample #0:",
    *top_feats,
  ])


if __name__ == "__main__":
  """Train credit scoring model and print evaluation results."""
  train_credit_model()  # Run full training pipeline
