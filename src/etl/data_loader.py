"""Synthetic bank data generation for credit risk and fraud detection."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths

import numpy as np  # Numerical computing for synthetic data generation
import pandas as pd  # Tabular data manipulation and CSV export

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.utils.config import Config, config  # Import configuration dataclass


# Categorical value pools for credit customer attributes
LOAN_PURPOSES: list[str] = ["home", "car", "education", "business", "personal", "medical"]  # Loan purpose categories
EDUCATION_LEVELS: list[str] = ["high_school", "bachelor", "master", "phd", "other"]  # Education level categories
MARITAL_STATUSES: list[str] = ["single", "married", "divorced", "widowed"]  # Marital status categories
HOUSING_TYPES: list[str] = ["own", "rent", "mortgage", "family"]  # Housing type categories

# Categorical value pools for transaction attributes
TRANSACTION_TYPES: list[str] = ["purchase", "withdrawal", "transfer", "payment", "refund"]  # Transaction type categories
MERCHANT_CATEGORIES: list[str] = [
  "grocery", "restaurant", "electronics", "travel", "fuel",
  "healthcare", "entertainment", "clothing", "utilities", "online",
]  # Merchant category list


def _generate_credit_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
  """
  Generate synthetic credit customer data with realistic default correlations.

  Args:
    n: Number of customer records to generate.
    rng: NumPy random generator for reproducibility.

  Returns:
    DataFrame with credit customer features and has_defaulted label.
  """
  default_rate: float = 0.12  # Target proportion of defaulted customers
  is_default: np.ndarray = rng.random(n) < default_rate  # Boolean mask for defaulted customers

  # Income: defaulted customers earn significantly less on average
  income_default: np.ndarray = rng.normal(loc=35_000, scale=12_000, size=n)  # Income draw for defaulters
  income_normal: np.ndarray = rng.normal(loc=85_000, scale=30_000, size=n)  # Income draw for non-defaulters
  income: np.ndarray = np.where(is_default, income_default, income_normal)  # Select income by default status
  income = np.clip(income, 15_000, 250_000)  # Clip income to realistic bounds

  # Age: slightly younger for defaulters
  age_default: np.ndarray = rng.normal(loc=32, scale=8, size=n)  # Age distribution for defaulters
  age_normal: np.ndarray = rng.normal(loc=42, scale=12, size=n)  # Age distribution for non-defaulters
  age: np.ndarray = np.where(is_default, age_default, age_normal)  # Select age by default status
  age = np.clip(age, 21, 75).astype(int)  # Clip and cast age to integer

  # Employment years correlated with age
  employment_years: np.ndarray = np.clip(age - 22 + rng.normal(0, 3, n), 0, 50).astype(int)  # Derive employment years

  # Credit history: defaulters have shorter histories
  credit_default: np.ndarray = rng.exponential(scale=24, size=n)  # Short credit history for defaulters
  credit_normal: np.ndarray = rng.exponential(scale=96, size=n)  # Long credit history for non-defaulters
  credit_history_months: np.ndarray = np.where(is_default, credit_default, credit_normal)  # Select by status
  credit_history_months = np.clip(credit_history_months, 6, 360).astype(int)  # Clip to valid range

  # Existing loans: defaulters tend to have more
  num_existing_loans: np.ndarray = np.where(
    is_default,
    rng.poisson(lam=3.5, size=n),  # Higher loan count for defaulters
    rng.poisson(lam=1.2, size=n),  # Lower loan count for non-defaulters
  )  # Poisson-distributed loan counts
  num_existing_loans = np.clip(num_existing_loans, 0, 8)  # Cap number of existing loans

  # Loan amount scales with income but defaulters request relatively more
  loan_ratio_default: np.ndarray = rng.uniform(0.4, 1.2, size=n)  # High loan-to-income for defaulters
  loan_ratio_normal: np.ndarray = rng.uniform(0.1, 0.5, size=n)  # Moderate loan-to-income for non-defaulters
  loan_ratio: np.ndarray = np.where(is_default, loan_ratio_default, loan_ratio_normal)  # Select ratio
  loan_amount: np.ndarray = income * loan_ratio  # Compute loan amount from income and ratio
  loan_amount = np.clip(loan_amount, 5_000, 500_000)  # Clip loan amount to realistic range

  # Debt-to-income: defaulters have elevated DTI
  dti_default: np.ndarray = rng.beta(a=5, b=2, size=n) * 0.65 + 0.25  # High DTI for defaulters
  dti_normal: np.ndarray = rng.beta(a=2, b=5, size=n) * 0.35 + 0.05  # Low DTI for non-defaulters
  debt_to_income_ratio: np.ndarray = np.where(is_default, dti_default, dti_normal)  # Select DTI by status
  debt_to_income_ratio = np.clip(debt_to_income_ratio, 0.05, 0.95)  # Clip DTI to valid range

  # Late payments: strongly associated with default
  num_late_payments: np.ndarray = np.where(
    is_default,
    rng.poisson(lam=6, size=n),  # Many late payments for defaulters
    rng.poisson(lam=0.5, size=n),  # Few late payments for non-defaulters
  )  # Poisson-distributed late payment counts
  num_late_payments = np.clip(num_late_payments, 0, 24)  # Cap late payment count

  # Credit inquiries: more for defaulters
  num_credit_inquiries: np.ndarray = np.where(
    is_default,
    rng.poisson(lam=4, size=n),  # Frequent inquiries for defaulters
    rng.poisson(lam=1, size=n),  # Occasional inquiries for non-defaulters
  )  # Poisson-distributed inquiry counts
  num_credit_inquiries = np.clip(num_credit_inquiries, 0, 15)  # Cap inquiry count

  # Categorical attributes sampled uniformly
  loan_purpose: np.ndarray = rng.choice(LOAN_PURPOSES, size=n)  # Random loan purpose per customer
  education_level: np.ndarray = rng.choice(EDUCATION_LEVELS, size=n)  # Random education level
  marital_status: np.ndarray = rng.choice(MARITAL_STATUSES, size=n)  # Random marital status
  housing_type: np.ndarray = rng.choice(HOUSING_TYPES, size=n)  # Random housing type

  # Build customer IDs
  customer_ids: np.ndarray = np.array([f"CUST_{i:06d}" for i in range(1, n + 1)])  # Sequential customer IDs

  df: pd.DataFrame = pd.DataFrame({  # Assemble all columns into a DataFrame
    "customer_id": customer_ids,  # Unique customer identifier
    "age": age,  # Customer age in years
    "income": np.round(income, 2),  # Annual income rounded to cents
    "employment_years": employment_years,  # Years of employment
    "credit_history_months": credit_history_months,  # Length of credit history
    "num_existing_loans": num_existing_loans,  # Count of existing loans
    "loan_amount": np.round(loan_amount, 2),  # Requested loan amount
    "loan_purpose": loan_purpose,  # Purpose of the loan
    "education_level": education_level,  # Highest education level
    "marital_status": marital_status,  # Marital status
    "housing_type": housing_type,  # Housing situation
    "debt_to_income_ratio": np.round(debt_to_income_ratio, 4),  # Debt-to-income ratio
    "num_late_payments": num_late_payments,  # Historical late payment count
    "num_credit_inquiries": num_credit_inquiries,  # Recent credit inquiry count
    "has_defaulted": is_default.astype(int),  # Binary default label
  })  # End DataFrame construction

  return df  # Return generated credit customer DataFrame


def _generate_transactions(
  n: int,
  customer_ids: list[str],
  rng: np.random.Generator,
) -> pd.DataFrame:
  """
  Generate synthetic transaction data with fraud-correlated features.

  Args:
    n: Number of transaction records to generate.
    customer_ids: Pool of valid customer IDs to assign transactions.
    rng: NumPy random generator for reproducibility.

  Returns:
    DataFrame with transaction features and is_fraudulent label.
  """
  fraud_rate: float = 0.03  # Target proportion of fraudulent transactions
  is_fraud: np.ndarray = rng.random(n) < fraud_rate  # Boolean mask for fraudulent transactions

  # Assign transactions to random customers
  assigned_customers: np.ndarray = rng.choice(customer_ids, size=n)  # Sample customer per transaction

  # Amount: fraud transactions are typically much larger
  amount_fraud: np.ndarray = rng.lognormal(mean=8.5, sigma=1.2, size=n)  # High amounts for fraud
  amount_normal: np.ndarray = rng.lognormal(mean=4.0, sigma=0.8, size=n)  # Typical amounts for legit
  amount: np.ndarray = np.where(is_fraud, amount_fraud, amount_normal)  # Select amount by fraud status
  amount = np.clip(amount, 1.0, 50_000.0)  # Clip transaction amount

  # Transaction type and merchant category
  transaction_type: np.ndarray = rng.choice(TRANSACTION_TYPES, size=n)  # Random transaction type
  merchant_category: np.ndarray = rng.choice(MERCHANT_CATEGORIES, size=n)  # Random merchant category

  # Time of day: fraud skews toward late night (22:00-05:00)
  time_fraud: np.ndarray = rng.choice(
    list(range(22, 24)) + list(range(0, 6)), size=n,
  )  # Late-night hours for fraud
  time_normal: np.ndarray = rng.integers(6, 22, size=n)  # Daytime hours for legit
  time_of_day: np.ndarray = np.where(is_fraud, time_fraud, time_normal)  # Select hour by fraud status

  # Day of week: uniform 0=Monday .. 6=Sunday
  day_of_week: np.ndarray = rng.integers(0, 7, size=n)  # Random weekday index

  # Distance from home: fraud often occurs far away
  distance_fraud: np.ndarray = rng.exponential(scale=500, size=n)  # Large distance for fraud
  distance_normal: np.ndarray = rng.exponential(scale=15, size=n)  # Short distance for legit
  distance_from_home_km: np.ndarray = np.where(is_fraud, distance_fraud, distance_normal)  # Select distance
  distance_from_home_km = np.clip(distance_from_home_km, 0.1, 5000.0)  # Clip distance

  # Foreign transaction flag: much more common in fraud
  foreign_prob_fraud: float = 0.75  # High foreign probability for fraud
  foreign_prob_normal: float = 0.05  # Low foreign probability for legit
  foreign_prob: np.ndarray = np.where(is_fraud, foreign_prob_fraud, foreign_prob_normal)  # Per-row probability
  is_foreign_transaction: np.ndarray = rng.random(n) < foreign_prob  # Bernoulli foreign flag

  # Build transaction IDs
  transaction_ids: np.ndarray = np.array([f"TXN_{i:08d}" for i in range(1, n + 1)])  # Sequential txn IDs

  df: pd.DataFrame = pd.DataFrame({  # Assemble transaction columns
    "transaction_id": transaction_ids,  # Unique transaction identifier
    "customer_id": assigned_customers,  # Linked customer identifier
    "amount": np.round(amount, 2),  # Transaction amount
    "transaction_type": transaction_type,  # Type of transaction
    "merchant_category": merchant_category,  # Merchant business category
    "time_of_day": time_of_day.astype(int),  # Hour of day (0-23)
    "day_of_week": day_of_week.astype(int),  # Day index (0=Mon)
    "distance_from_home_km": np.round(distance_from_home_km, 2),  # Distance from home
    "is_foreign_transaction": is_foreign_transaction.astype(int),  # Foreign txn flag
    "is_fraudulent": is_fraud.astype(int),  # Binary fraud label
  })  # End DataFrame construction

  return df  # Return generated transaction DataFrame


def generate_and_save_data(cfg: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
  """
  Generate synthetic credit and transaction data and save to CSV files.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Tuple of (credit_df, transaction_df).
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cfg.ensure_directories()  # Create output directories
  rng: np.random.Generator = np.random.default_rng(cfg.data.random_seed)  # Seeded RNG

  credit_df: pd.DataFrame = _generate_credit_customers(cfg.data.credit_rows, rng)  # Generate credit data
  transaction_df: pd.DataFrame = _generate_transactions(
    cfg.data.transaction_rows,
    credit_df["customer_id"].tolist(),
    rng,
  )  # Generate transaction data linked to customers

  credit_df.to_csv(cfg.credit_raw_path, index=False)  # Save credit CSV
  transaction_df.to_csv(cfg.transaction_raw_path, index=False)  # Save transaction CSV

  return credit_df, transaction_df  # Return both DataFrames


if __name__ == "__main__":
  """Generate data and print summary statistics."""
  credit, transactions = generate_and_save_data()  # Run data generation pipeline
  print(f"Credit customers: {credit.shape}")  # Print credit dataset shape
  print(f"Default rate: {credit['has_defaulted'].mean():.2%}")  # Print observed default rate
  print(f"Transactions: {transactions.shape}")  # Print transaction dataset shape
  print(f"Fraud rate: {transactions['is_fraudulent'].mean():.2%}")  # Print observed fraud rate
  print(f"Saved to: {config.credit_raw_path}")  # Print credit file path
  print(f"Saved to: {config.transaction_raw_path}")  # Print transaction file path
