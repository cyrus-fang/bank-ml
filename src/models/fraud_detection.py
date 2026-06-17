"""Random Forest fraud detection model with SMOTE and sklearn Pipeline."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths
from typing import Any  # Generic dict value type

import joblib  # Serialize trained pipeline to disk
import numpy as np  # Numerical arrays
import pandas as pd  # Tabular data loading
import shap  # SHAP explainability for tree models
import matplotlib.pyplot as plt  # Plot SHAP figures
from imblearn.over_sampling import SMOTE  # Synthetic minority oversampling
from imblearn.pipeline import Pipeline as ImbPipeline  # Pipeline that supports SMOTE
from sklearn.ensemble import RandomForestClassifier  # Random Forest classifier
from sklearn.model_selection import train_test_split  # Train/val/test splitting
from tqdm import tqdm  # Progress bar for training workflow

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.etl.feature_engine import FeaturePreprocessorWrapper  # Imblearn-compatible preprocessor wrapper
from src.models.credit_scoring import split_train_val_test  # Reuse stratified split helper
from src.models.eval_utils import (  # Shared evaluation utilities
  compute_binary_metrics,
  plot_confusion_matrix,
  plot_precision_recall_curve,
  plot_roc_curve,
  print_binary_metrics,
)
from src.utils.config import Config, config  # Project configuration


LABEL_COL: str = "is_fraudulent"  # Binary target column name for fraud detection


def load_transaction_data(cfg: Config) -> pd.DataFrame:
  """
  Load cleaned transaction data from the processed directory.

  Args:
    cfg: Project configuration with data paths.

  Returns:
    Cleaned transaction DataFrame.
  """
  if not cfg.transaction_processed_path.exists():  # Check if processed data exists
    from src.etl.cleaner import clean_transaction_data  # Import cleaner lazily
    from src.etl.data_loader import generate_and_save_data  # Import data generator

    generate_and_save_data()  # Generate raw data if missing
    df, _ = clean_transaction_data()  # Clean and save transaction data
    return df  # Return freshly cleaned DataFrame
  return pd.read_csv(cfg.transaction_processed_path)  # Load existing processed CSV


def build_fraud_pipeline(random_state: int = 42) -> ImbPipeline:
  """
  Build imbalanced-learn Pipeline with preprocessing, SMOTE, and Random Forest.

  Args:
    random_state: Random seed for SMOTE and classifier.

  Returns:
    Unfitted ImbPipeline with preprocessor, SMOTE, and classifier steps.
  """
  classifier: RandomForestClassifier = RandomForestClassifier(  # Configure Random Forest
    n_estimators=200,  # Number of trees in the forest
    max_depth=10,  # Maximum depth of each tree
    class_weight="balanced",  # Auto-balance class weights for imbalanced data
    random_state=random_state,  # Random seed for reproducibility
    n_jobs=-1,  # Use all available CPU cores
  )  # End RandomForestClassifier config

  pipeline: ImbPipeline = ImbPipeline([  # Assemble end-to-end imbalanced pipeline
    ("preprocessor", FeaturePreprocessorWrapper("transaction")),  # Feature engineering wrapper
    ("smote", SMOTE(random_state=random_state)),  # SMOTE oversampling on training data only
    ("classifier", classifier),  # Random Forest classification step
  ])  # End pipeline definition

  return pipeline  # Return unfitted pipeline


def train_fraud_model(cfg: Config | None = None) -> tuple[ImbPipeline, dict[str, Any]]:
  """
  Train Random Forest fraud detection model with SMOTE on imbalanced transaction data.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (fitted ImbPipeline, test-set metrics dictionary).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cfg.ensure_directories()  # Create required directories
  plots_dir: Path = cfg.model.plots_dir / "fraud"  # Output directory for fraud plots

  steps: list[str] = ["Loading data", "Splitting data", "Building pipeline", "Training model", "Evaluating"]  # Step labels
  pbar = tqdm(total=len(steps), desc="Fraud Detection")  # Initialize progress bar

  pbar.set_description(steps[0])  # Update progress description
  df: pd.DataFrame = load_transaction_data(cfg)  # Load cleaned transaction data
  fraud_rate: float = df[LABEL_COL].mean()  # Compute class imbalance ratio
  print(f"Fraud rate in dataset: {fraud_rate:.2%} (highly imbalanced)")  # Print imbalance info
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[1])  # Update progress description
  X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(  # Stratified split
    df, LABEL_COL, random_state=cfg.data.random_seed,
  )  # End data split
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[2])  # Update progress description
  pipeline: ImbPipeline = build_fraud_pipeline(random_state=cfg.data.random_seed)  # Build pipeline
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[3])  # Update progress description
  with tqdm(total=200, desc="RF trees", leave=False) as tree_bar:  # Tree-level progress indicator
    pipeline.fit(X_train, y_train)  # Fit pipeline (SMOTE applied inside on train only)
    tree_bar.update(200)  # Mark tree training complete
  pbar.update(1)  # Advance progress bar

  pbar.set_description(steps[4])  # Update progress description
  y_pred: np.ndarray = pipeline.predict(X_test)  # Predict test labels
  y_prob: np.ndarray = pipeline.predict_proba(X_test)[:, 1]  # Predict fraud probability
  metrics: dict[str, Any] = compute_binary_metrics(y_test.values, y_pred, y_prob)  # Compute metrics
  pbar.update(1)  # Advance progress bar
  pbar.close()  # Close progress bar

  print_binary_metrics(metrics, title="Fraud Detection — Test Set")  # Print metrics to stdout

  # Plot ROC curve (included for completeness)
  plot_roc_curve(  # Save ROC curve plot
    y_test.values, y_prob,  # True labels and predicted probabilities
    title="Fraud Detection — ROC Curve",  # Plot title
    save_path=plots_dir / "roc_curve.png",  # Output file path
  )  # End ROC plot

  # Plot Precision-Recall curve (more meaningful for imbalanced data)
  plot_precision_recall_curve(  # Save PR curve plot
    y_test.values, y_prob,  # True labels and predicted probabilities
    title="Fraud Detection — Precision-Recall Curve",  # Plot title
    save_path=plots_dir / "precision_recall_curve.png",  # Output file path
  )  # End PR plot

  # Plot confusion matrix heatmap
  plot_confusion_matrix(  # Save confusion matrix plot
    metrics["confusion_matrix"],  # Confusion matrix array
    labels=["Legitimate", "Fraud"],  # Class label names
    title="Fraud Detection — Confusion Matrix",  # Plot title
    save_path=plots_dir / "confusion_matrix.png",  # Output file path
  )  # End confusion matrix plot

  shap_section: str = _run_shap_analysis(pipeline, X_test, plots_dir)  # Generate SHAP artifacts

  report_path: Path = cfg.model.model_dir / "reports" / "fraud_shap_report.md"  # Markdown report path
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text("# Fraud Model SHAP Report\n\n" + shap_section, encoding="utf-8")

  joblib.dump(pipeline, cfg.fraud_model_path)  # Save fitted pipeline to disk
  print(f"\nModel saved to: {cfg.fraud_model_path}")  # Print save path
  print(f"Plots saved to: {plots_dir}")  # Print plots directory

  return pipeline, metrics  # Return fitted pipeline and test metrics


def _run_shap_analysis(
  pipeline: ImbPipeline,
  X_test: pd.DataFrame,
  plots_dir: Path,
) -> str:
  """Run SHAP summary and single-sample explanation for RandomForest classifier."""
  preprocessor = pipeline.named_steps["preprocessor"]
  classifier: RandomForestClassifier = pipeline.named_steps["classifier"]
  X_transformed: np.ndarray = preprocessor.transform(X_test)

  feature_names: list[str]
  inner = preprocessor.pipeline_
  ct = inner.named_steps["column_transformer"]
  feature_names = []
  for step_name, transformer, columns in ct.transformers_:
    if step_name == "numeric":
      feature_names.extend(columns)
    elif step_name == "categorical":
      ohe = transformer.named_steps["onehot"]
      feature_names.extend(ohe.get_feature_names_out(columns).tolist())

  sample_size = min(1000, len(X_transformed))
  X_sample = X_transformed[:sample_size]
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
  """Train fraud detection model and print evaluation results."""
  train_fraud_model()  # Run full training pipeline
