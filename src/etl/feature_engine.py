"""Feature engineering module with sklearn Pipeline and derived features."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths
from typing import Literal  # Literal type for dataset selector

import joblib  # Serialize sklearn pipelines to disk
import numpy as np  # Numerical operations for derived features
import pandas as pd  # Tabular data manipulation
from sklearn.base import BaseEstimator, TransformerMixin  # Base classes for custom transformers
from sklearn.compose import ColumnTransformer  # Combine transformers per column group
from sklearn.pipeline import Pipeline  # Chain preprocessing steps
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Scaling and encoding

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.utils.config import Config, config  # Import configuration dataclass


DatasetType = Literal["credit", "transaction"]  # Supported dataset types for pipeline building


class CreditDerivedFeatures(BaseEstimator, TransformerMixin):
  """Create derived features for credit risk data."""

  def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CreditDerivedFeatures:
    """
    Fit transformer (no-op; derived features are rule-based).

    Args:
      X: Input feature DataFrame.
      y: Optional target series (unused).

    Returns:
      Fitted transformer instance.
    """
    return self  # Return self for sklearn API compliance

  def transform(self, X: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived credit features to the input DataFrame.

    Args:
      X: Input feature DataFrame with raw credit columns.

    Returns:
      DataFrame with additional derived feature columns.
    """
    result: pd.DataFrame = X.copy()  # Work on a copy to avoid mutation

    # Debt-to-income ratio bucketing
    dti: pd.Series = result["debt_to_income_ratio"]  # Extract DTI column
    result["dti_bucket"] = pd.cut(  # Bin DTI into ordered categories
      dti,
      bins=[-np.inf, 0.25, 0.40, 0.55, np.inf],  # Bucket boundaries
      labels=["low", "medium", "high", "very_high"],  # Bucket labels
    ).astype(str)  # Cast to string for encoding

    # Credit history length segmentation
    credit_months: pd.Series = result["credit_history_months"]  # Extract credit history column
    result["credit_history_segment"] = pd.cut(  # Bin credit history into segments
      credit_months,
      bins=[-np.inf, 24, 60, 120, np.inf],  # Segment boundaries in months
      labels=["short", "moderate", "long", "very_long"],  # Segment labels
    ).astype(str)  # Cast to string for encoding

    # Loan amount to income ratio
    income_safe: pd.Series = result["income"].replace(0, np.nan)  # Avoid division by zero
    result["loan_to_income_ratio"] = (result["loan_amount"] / income_safe).fillna(0.0)  # Compute ratio

    return result  # Return DataFrame with derived features


class TransactionDerivedFeatures(BaseEstimator, TransformerMixin):
  """Create derived features for fraud detection transaction data."""

  def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TransactionDerivedFeatures:
    """
    Fit transformer (no-op; derived features are rule-based).

    Args:
      X: Input feature DataFrame.
      y: Optional target series (unused).

    Returns:
      Fitted transformer instance.
    """
    return self  # Return self for sklearn API compliance

  def transform(self, X: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived transaction time features to the input DataFrame.

    Args:
      X: Input feature DataFrame with raw transaction columns.

    Returns:
      DataFrame with additional derived feature columns.
    """
    result: pd.DataFrame = X.copy()  # Work on a copy to avoid mutation

    # Late night flag: hours 22-23 or 0-5
    hour: pd.Series = result["time_of_day"]  # Extract hour column
    result["is_late_night"] = ((hour >= 22) | (hour <= 5)).astype(int)  # Binary late-night flag

    # Weekend flag: Saturday=5, Sunday=6
    dow: pd.Series = result["day_of_week"]  # Extract day-of-week column
    result["is_weekend"] = (dow >= 5).astype(int)  # Binary weekend flag

    return result  # Return DataFrame with derived features


def _get_credit_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
  """
  Identify numeric and categorical column groups for credit data.

  Args:
    df: Credit DataFrame after derived feature creation.

  Returns:
    Tuple of (numeric_columns, categorical_columns).
  """
  exclude: set[str] = {"customer_id", "has_defaulted"}  # Columns to exclude from features
  feature_cols: list[str] = [c for c in df.columns if c not in exclude]  # Remaining feature columns

  numeric_cols: list[str] = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()  # Numeric feats
  categorical_cols: list[str] = [c for c in feature_cols if c not in numeric_cols]  # Categorical feats

  return numeric_cols, categorical_cols  # Return column group lists


def _get_transaction_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
  """
  Identify numeric and categorical column groups for transaction data.

  Args:
    df: Transaction DataFrame after derived feature creation.

  Returns:
    Tuple of (numeric_columns, categorical_columns).
  """
  exclude: set[str] = {"transaction_id", "customer_id", "is_fraudulent"}  # Excluded columns
  feature_cols: list[str] = [c for c in df.columns if c not in exclude]  # Remaining feature columns

  numeric_cols: list[str] = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()  # Numeric feats
  categorical_cols: list[str] = [c for c in feature_cols if c not in numeric_cols]  # Categorical feats

  return numeric_cols, categorical_cols  # Return column group lists


def build_feature_pipeline(
  dataset_type: DatasetType = "credit",
) -> Pipeline:
  """
  Build a sklearn Pipeline for feature engineering.

  The pipeline applies derived feature creation, then a ColumnTransformer
  with StandardScaler for numeric features and OneHotEncoder for categorical.

  Args:
    dataset_type: Either 'credit' or 'transaction'.

  Returns:
    Unfitted sklearn Pipeline ready for fit_transform.
  """
  if dataset_type == "credit":  # Credit risk pipeline
    derived_step: CreditDerivedFeatures = CreditDerivedFeatures()  # Credit derived features
    sample_df: pd.DataFrame = _make_sample_credit_df()  # Sample schema for column detection
    derived_sample: pd.DataFrame = derived_step.transform(sample_df)  # Apply derived features
    numeric_cols, categorical_cols = _get_credit_column_groups(derived_sample)  # Detect column groups
  else:  # Transaction fraud pipeline
    derived_step = TransactionDerivedFeatures()  # Transaction derived features
    sample_df = _make_sample_transaction_df()  # Sample schema for column detection
    derived_sample = derived_step.transform(sample_df)  # Apply derived features
    numeric_cols, categorical_cols = _get_transaction_column_groups(derived_sample)  # Detect column groups

  transformers: list[tuple[str, Pipeline, list[str]]] = []  # ColumnTransformer step list

  if numeric_cols:  # Add numeric scaling step when numeric columns exist
    numeric_pipeline: Pipeline = Pipeline([  # Sub-pipeline for numeric features
      ("scaler", StandardScaler()),  # Z-score standardization
    ])  # End numeric sub-pipeline
    transformers.append(("numeric", numeric_pipeline, numeric_cols))  # Register numeric transformer

  if categorical_cols:  # Add categorical encoding step when categorical columns exist
    categorical_pipeline: Pipeline = Pipeline([  # Sub-pipeline for categorical features
      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),  # One-hot encoding
    ])  # End categorical sub-pipeline
    transformers.append(("categorical", categorical_pipeline, categorical_cols))  # Register cat transformer

  column_transformer: ColumnTransformer = ColumnTransformer(  # Combine per-group transformers
    transformers=transformers,  # List of (name, transformer, columns) tuples
    remainder="drop",  # Drop any unlisted columns
  )  # End ColumnTransformer

  full_pipeline: Pipeline = Pipeline([  # Assemble full feature engineering pipeline
    ("derived_features", derived_step),  # Step 1: create derived features
    ("column_transformer", column_transformer),  # Step 2: scale and encode
  ])  # End full pipeline

  return full_pipeline  # Return unfitted pipeline


class FeaturePreprocessorWrapper(BaseEstimator, TransformerMixin):
  """Wrap feature-engineering Pipeline as a single sklearn transformer (imblearn-compatible)."""

  def __init__(self, dataset_type: DatasetType = "credit") -> None:
    """
    Initialize wrapper with target dataset type.

    Args:
      dataset_type: Either 'credit' or 'transaction'.
    """
    self.dataset_type: DatasetType = dataset_type  # Store dataset type for lazy pipeline build

  def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FeaturePreprocessorWrapper:
    """
    Build and fit the inner feature-engineering pipeline.

    Args:
      X: Input feature DataFrame.
      y: Optional target series (unused).

    Returns:
      Fitted wrapper instance.
    """
    self.pipeline_: Pipeline = build_feature_pipeline(self.dataset_type)  # Build inner pipeline
    self.pipeline_.fit(X, y)  # Fit on training data
    return self  # Return self for sklearn API compliance

  def transform(self, X: pd.DataFrame) -> np.ndarray:
    """
    Apply fitted feature engineering to input data.

    Args:
      X: Input feature DataFrame.

    Returns:
      Transformed feature matrix as numpy array.
    """
    return self.pipeline_.transform(X)  # Delegate to inner pipeline


def _make_sample_credit_df() -> pd.DataFrame:
  """Create a one-row sample credit DataFrame for schema detection."""
  return pd.DataFrame({  # Minimal schema matching data_loader output
    "customer_id": ["CUST_000001"],  # Customer ID placeholder
    "age": [35],  # Age placeholder
    "income": [75000.0],  # Income placeholder
    "employment_years": [10],  # Employment years placeholder
    "credit_history_months": [84],  # Credit history placeholder
    "num_existing_loans": [2],  # Existing loans placeholder
    "loan_amount": [25000.0],  # Loan amount placeholder
    "loan_purpose": ["home"],  # Loan purpose placeholder
    "education_level": ["bachelor"],  # Education placeholder
    "marital_status": ["married"],  # Marital status placeholder
    "housing_type": ["own"],  # Housing type placeholder
    "debt_to_income_ratio": [0.35],  # DTI placeholder
    "num_late_payments": [1],  # Late payments placeholder
    "num_credit_inquiries": [2],  # Inquiries placeholder
    "has_defaulted": [0],  # Label placeholder
  })  # End sample DataFrame


def _make_sample_transaction_df() -> pd.DataFrame:
  """Create a one-row sample transaction DataFrame for schema detection."""
  return pd.DataFrame({  # Minimal schema matching data_loader output
    "transaction_id": ["TXN_00000001"],  # Transaction ID placeholder
    "customer_id": ["CUST_000001"],  # Customer ID placeholder
    "amount": [150.0],  # Amount placeholder
    "transaction_type": ["purchase"],  # Type placeholder
    "merchant_category": ["grocery"],  # Merchant placeholder
    "time_of_day": [14],  # Hour placeholder
    "day_of_week": [3],  # Day placeholder
    "distance_from_home_km": [5.0],  # Distance placeholder
    "is_foreign_transaction": [0],  # Foreign flag placeholder
    "is_fraudulent": [0],  # Label placeholder
  })  # End sample DataFrame


def fit_and_save_pipeline(
  df: pd.DataFrame,
  dataset_type: DatasetType = "credit",
  cfg: Config | None = None,
) -> Pipeline:
  """
  Fit feature pipeline on data and save to disk.

  Args:
    df: Input DataFrame (features only or with label column).
    dataset_type: Either 'credit' or 'transaction'.
    cfg: Project configuration; uses default if None.

  Returns:
    Fitted sklearn Pipeline.
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  label_col: str = "has_defaulted" if dataset_type == "credit" else "is_fraudulent"  # Target column name
  feature_df: pd.DataFrame = df.drop(columns=[label_col], errors="ignore")  # Drop label if present

  pipeline: Pipeline = build_feature_pipeline(dataset_type)  # Build unfitted pipeline
  pipeline.fit(feature_df)  # Fit on feature columns

  cfg.model.model_dir.mkdir(parents=True, exist_ok=True)  # Ensure model directory exists
  save_name: str = (
    cfg.model.feature_pipeline_name
    if dataset_type == "credit"
    else f"feature_pipeline_{dataset_type}.joblib"
  )  # Pipeline filename per dataset type
  save_path: Path = cfg.model.model_dir / save_name  # Full save path
  joblib.dump(pipeline, save_path)  # Serialize pipeline to disk

  return pipeline  # Return fitted pipeline


if __name__ == "__main__":
  """Build, fit, and save feature pipelines for both datasets."""
  from src.etl.cleaner import clean_credit_data, clean_transaction_data  # Import cleaner
  from src.etl.data_loader import generate_and_save_data  # Import data generator

  generate_and_save_data()  # Ensure raw data exists
  credit_df, _ = clean_credit_data()  # Clean credit data
  txn_df, _ = clean_transaction_data()  # Clean transaction data

  credit_pipeline: Pipeline = fit_and_save_pipeline(credit_df, dataset_type="credit")  # Fit credit pipeline
  credit_features: np.ndarray = credit_pipeline.transform(
    credit_df.drop(columns=["has_defaulted"], errors="ignore"),
  )  # Transform credit features
  print(f"Credit pipeline fitted. Output shape: {credit_features.shape}")  # Print credit output shape
  print(f"Saved to: {config.feature_pipeline_path}")  # Print save path

  txn_pipeline: Pipeline = fit_and_save_pipeline(txn_df, dataset_type="transaction")  # Fit txn pipeline
  txn_features: np.ndarray = txn_pipeline.transform(
    txn_df.drop(columns=["is_fraudulent"], errors="ignore"),
  )  # Transform transaction features
  print(f"Transaction pipeline fitted. Output shape: {txn_features.shape}")  # Print txn output shape
