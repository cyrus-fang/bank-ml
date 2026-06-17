"""Data cleaning module with missing value, outlier, and duplicate handling."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from dataclasses import dataclass, field  # Structured cleaning statistics
from pathlib import Path  # Handle file system paths
from typing import Any  # Generic type for stat values

import numpy as np  # Numerical operations for outlier detection
import pandas as pd  # Tabular data manipulation

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.utils.config import Config, config  # Import configuration dataclass


@dataclass
class CleaningStats:
  """Record statistics for each cleaning step."""

  initial_rows: int = 0  # Row count before cleaning
  final_rows: int = 0  # Row count after cleaning
  duplicates_removed: int = 0  # Number of duplicate rows removed
  missing_filled: dict[str, int] = field(default_factory=dict)  # Per-column missing values filled
  outliers_capped: dict[str, int] = field(default_factory=dict)  # Per-column outliers capped
  dtype_conversions: dict[str, str] = field(default_factory=dict)  # Per-column dtype changes

  def summary(self) -> dict[str, Any]:
    """Return a human-readable summary dictionary."""
    return {  # Build summary dict from all stat fields
      "initial_rows": self.initial_rows,  # Rows at start
      "final_rows": self.final_rows,  # Rows at end
      "duplicates_removed": self.duplicates_removed,  # Duplicates dropped
      "missing_filled": self.missing_filled,  # Missing value fill counts
      "outliers_capped": self.outliers_capped,  # Outlier cap counts
      "dtype_conversions": self.dtype_conversions,  # Dtype change log
    }  # End summary dict


def _inject_synthetic_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
  """
  Inject artificial missing values and duplicates for demonstration purposes.

  Args:
    df: Clean DataFrame to corrupt slightly.
    rng: NumPy random generator.

  Returns:
    DataFrame with injected data quality issues.
  """
  corrupted: pd.DataFrame = df.copy()  # Work on a copy to avoid mutating input
  numeric_cols: list[str] = corrupted.select_dtypes(include=[np.number]).columns.tolist()  # Numeric columns
  categorical_cols: list[str] = corrupted.select_dtypes(include=["object", "category"]).columns.tolist()  # Cat cols

  for col in numeric_cols[:3]:  # Inject missing into first three numeric columns
    mask: np.ndarray = rng.random(len(corrupted)) < 0.02  # ~2% missing rate
    corrupted.loc[mask, col] = np.nan  # Set selected cells to NaN

  for col in categorical_cols[:2]:  # Inject missing into first two categorical columns
    mask = rng.random(len(corrupted)) < 0.015  # ~1.5% missing rate
    corrupted.loc[mask, col] = np.nan  # Set selected cells to NaN

  dup_rows: pd.DataFrame = corrupted.sample(n=min(50, len(corrupted) // 100), random_state=42)  # Sample duplicates
  corrupted = pd.concat([corrupted, dup_rows], ignore_index=True)  # Append duplicate rows

  return corrupted  # Return corrupted DataFrame


def _fill_missing_values(df: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
  """
  Fill missing values: median for numeric, mode for categorical columns.

  Args:
    df: DataFrame with potential missing values.
    stats: CleaningStats to record fill counts.

  Returns:
    DataFrame with missing values imputed.
  """
  filled: pd.DataFrame = df.copy()  # Work on a copy

  for col in filled.columns:  # Iterate over all columns
    missing_count: int = int(filled[col].isna().sum())  # Count missing in column
    if missing_count == 0:  # Skip columns with no missing values
      continue  # Move to next column

    if pd.api.types.is_numeric_dtype(filled[col]):  # Numeric column imputation
      median_val: float = float(filled[col].median())  # Compute column median
      filled[col] = filled[col].fillna(median_val)  # Fill with median
    else:  # Categorical column imputation
      mode_vals = filled[col].mode()  # Compute column mode
      mode_val: Any = mode_vals.iloc[0] if len(mode_vals) > 0 else "unknown"  # Pick first mode or fallback
      filled[col] = filled[col].fillna(mode_val)  # Fill with mode

    stats.missing_filled[col] = missing_count  # Record how many values were filled

  return filled  # Return imputed DataFrame


def _cap_outliers_iqr(df: pd.DataFrame, stats: CleaningStats, iqr_multiplier: float = 3.0) -> pd.DataFrame:
  """
  Cap outliers beyond IQR * multiplier using the IQR method.

  Args:
    df: DataFrame with potential outliers.
    stats: CleaningStats to record cap counts.
    iqr_multiplier: Multiplier for IQR fence (default 3.0).

  Returns:
    DataFrame with outliers capped to fence values.
  """
  capped: pd.DataFrame = df.copy()  # Work on a copy
  numeric_cols: list[str] = capped.select_dtypes(include=[np.number]).columns.tolist()  # Numeric columns only

  for col in numeric_cols:  # Process each numeric column
    if col.endswith("_id") or col.startswith("has_") or col.startswith("is_"):  # Skip ID and label columns
      continue  # Move to next column

    q1: float = float(capped[col].quantile(0.25))  # First quartile
    q3: float = float(capped[col].quantile(0.75))  # Third quartile
    iqr: float = q3 - q1  # Interquartile range
    lower_fence: float = q1 - iqr_multiplier * iqr  # Lower outlier fence
    upper_fence: float = q3 + iqr_multiplier * iqr  # Upper outlier fence

    outlier_mask: pd.Series = (capped[col] < lower_fence) | (capped[col] > upper_fence)  # Outlier boolean mask
    outlier_count: int = int(outlier_mask.sum())  # Count outliers

    if outlier_count > 0:  # Only cap when outliers exist
      capped.loc[capped[col] < lower_fence, col] = lower_fence  # Cap low outliers
      capped.loc[capped[col] > upper_fence, col] = upper_fence  # Cap high outliers
      stats.outliers_capped[col] = outlier_count  # Record outlier count

  return capped  # Return capped DataFrame


def _convert_dtypes(df: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
  """
  Convert columns to appropriate dtypes for downstream processing.

  Args:
    df: DataFrame with potentially loose dtypes.
    stats: CleaningStats to record conversions.

  Returns:
    DataFrame with optimized dtypes.
  """
  converted: pd.DataFrame = df.copy()  # Work on a copy

  for col in converted.columns:  # Iterate all columns
    original_dtype: str = str(converted[col].dtype)  # Record original dtype string

    if col.endswith("_id") or col in ("transaction_id", "customer_id"):  # ID columns stay as string
      converted[col] = converted[col].astype(str)  # Cast to string
    elif col.startswith("has_") or col.startswith("is_"):  # Binary label/flag columns
      converted[col] = converted[col].astype(int)  # Cast to integer
    elif pd.api.types.is_numeric_dtype(converted[col]):  # Other numeric columns
      if converted[col].dropna().apply(lambda x: float(x).is_integer()).all():  # All values are whole numbers
        converted[col] = converted[col].astype(int)  # Cast to int
      else:  # Contains fractional values
        converted[col] = converted[col].astype(float)  # Cast to float
    else:  # Remaining columns are categorical strings
      converted[col] = converted[col].astype("category")  # Cast to pandas category

    new_dtype: str = str(converted[col].dtype)  # Record new dtype string
    if original_dtype != new_dtype:  # Log only actual changes
      stats.dtype_conversions[col] = f"{original_dtype} -> {new_dtype}"  # Record conversion

  return converted  # Return dtype-optimized DataFrame


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
  """
  Run the full cleaning pipeline on a DataFrame.

  Args:
    df: Raw input DataFrame.

  Returns:
    Tuple of (cleaned DataFrame, CleaningStats).
  """
  stats: CleaningStats = CleaningStats()  # Initialize stats tracker
  stats.initial_rows = len(df)  # Record starting row count

  # Step 1: remove duplicate rows
  deduped: pd.DataFrame = df.drop_duplicates()  # Drop exact duplicate rows
  stats.duplicates_removed = stats.initial_rows - len(deduped)  # Count removed duplicates

  # Step 2: fill missing values
  imputed: pd.DataFrame = _fill_missing_values(deduped, stats)  # Impute missing values

  # Step 3: cap outliers using IQR method
  capped: pd.DataFrame = _cap_outliers_iqr(imputed, stats)  # Cap extreme outliers

  # Step 4: convert data types
  cleaned: pd.DataFrame = _convert_dtypes(capped, stats)  # Optimize column dtypes

  stats.final_rows = len(cleaned)  # Record final row count
  return cleaned, stats  # Return cleaned data and statistics


def clean_credit_data(cfg: Config | None = None) -> tuple[pd.DataFrame, CleaningStats]:
  """
  Load, optionally corrupt, clean, and save credit customer data.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (cleaned DataFrame, CleaningStats).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  raw_df: pd.DataFrame = pd.read_csv(cfg.credit_raw_path)  # Load raw credit CSV
  rng: np.random.Generator = np.random.default_rng(cfg.data.random_seed)  # Seeded RNG
  corrupted_df: pd.DataFrame = _inject_synthetic_issues(raw_df, rng)  # Inject demo data issues

  cleaned_df, stats = clean_dataframe(corrupted_df)  # Run cleaning pipeline

  output_path: Path = cfg.data.processed_dir / cfg.data.credit_filename  # Processed output path
  cfg.data.processed_dir.mkdir(parents=True, exist_ok=True)  # Ensure processed dir exists
  cleaned_df.to_csv(output_path, index=False)  # Save cleaned CSV

  return cleaned_df, stats  # Return cleaned data and stats


def clean_transaction_data(cfg: Config | None = None) -> tuple[pd.DataFrame, CleaningStats]:
  """
  Load, optionally corrupt, clean, and save transaction data.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (cleaned DataFrame, CleaningStats).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  raw_df: pd.DataFrame = pd.read_csv(cfg.transaction_raw_path)  # Load raw transaction CSV
  rng: np.random.Generator = np.random.default_rng(cfg.data.random_seed + 1)  # Offset seed for variety
  corrupted_df: pd.DataFrame = _inject_synthetic_issues(raw_df, rng)  # Inject demo data issues

  cleaned_df, stats = clean_dataframe(corrupted_df)  # Run cleaning pipeline

  output_path: Path = cfg.data.processed_dir / cfg.data.transaction_filename  # Processed output path
  cfg.data.processed_dir.mkdir(parents=True, exist_ok=True)  # Ensure processed dir exists
  cleaned_df.to_csv(output_path, index=False)  # Save cleaned CSV

  return cleaned_df, stats  # Return cleaned data and stats


if __name__ == "__main__":
  """Run cleaning pipeline on credit and transaction data."""
  from src.etl.data_loader import generate_and_save_data  # Import data generator

  generate_and_save_data()  # Ensure raw data exists before cleaning

  credit_clean, credit_stats = clean_credit_data()  # Clean credit data
  print("=== Credit Cleaning Stats ===")  # Section header
  print(credit_stats.summary())  # Print credit cleaning summary
  print(f"Cleaned credit shape: {credit_clean.shape}")  # Print final shape

  txn_clean, txn_stats = clean_transaction_data()  # Clean transaction data
  print("\n=== Transaction Cleaning Stats ===")  # Section header
  print(txn_stats.summary())  # Print transaction cleaning summary
  print(f"Cleaned transaction shape: {txn_clean.shape}")  # Print final shape
