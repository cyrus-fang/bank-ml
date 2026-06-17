"""Project configuration using dataclasses."""

from dataclasses import dataclass, field  # Import dataclass utilities for structured config
from pathlib import Path  # Import Path for cross-platform file system paths


@dataclass
class DataConfig:
  """Configuration for raw and processed data paths."""

  raw_dir: Path = field(default_factory=lambda: Path("data/raw"))  # Directory for raw CSV files
  processed_dir: Path = field(default_factory=lambda: Path("data/processed"))  # Directory for cleaned data
  credit_filename: str = "credit_customers.csv"  # Filename for credit risk dataset
  transaction_filename: str = "transactions.csv"  # Filename for fraud detection dataset
  credit_rows: int = 10_000  # Number of synthetic credit customer records
  transaction_rows: int = 50_000  # Number of synthetic transaction records
  random_seed: int = 42  # Random seed for reproducible data generation


@dataclass
class ModelConfig:
  """Configuration for model artifacts and pipelines."""

  model_dir: Path = field(default_factory=lambda: Path("models"))  # Directory for saved models
  feature_pipeline_name: str = "feature_pipeline.joblib"  # Filename for sklearn feature pipeline
  credit_model_name: str = "lgb_credit_scoring.pkl"  # Filename for LightGBM credit model
  fraud_model_name: str = "rf_fraud_detection.pkl"  # Filename for Random Forest fraud model
  bert_model_dir: str = "bert_complaint_classifier"  # Directory for fine-tuned BERT model
  plots_dir: Path = field(default_factory=lambda: Path("models/plots"))  # Directory for eval plots
  onnx_dir: Path = field(default_factory=lambda: Path("models/onnx"))  # Directory for ONNX model exports
  version: str = "1.0.0"  # Model/API version string


@dataclass
class APIConfig:
  """Configuration for Flask API serving."""

  host: str = "0.0.0.0"  # API bind host address
  port: int = 5000  # API listen port
  debug: bool = False  # Enable Flask debug mode


@dataclass
class Config:
  """Top-level project configuration aggregating all sub-configs."""

  project_name: str = "bank-ml-project"  # Project identifier
  python_version: str = "3.12"  # Target Python version
  data: DataConfig = field(default_factory=DataConfig)  # Data-related settings
  model: ModelConfig = field(default_factory=ModelConfig)  # Model-related settings
  api: APIConfig = field(default_factory=APIConfig)  # API-related settings

  @property
  def credit_raw_path(self) -> Path:
    """Return full path to raw credit customer CSV."""
    return self.data.raw_dir / self.data.credit_filename  # Combine raw dir and credit filename

  @property
  def transaction_raw_path(self) -> Path:
    """Return full path to raw transaction CSV."""
    return self.data.raw_dir / self.data.transaction_filename  # Combine raw dir and transaction filename

  @property
  def feature_pipeline_path(self) -> Path:
    """Return full path to saved feature engineering pipeline."""
    return self.model.model_dir / self.model.feature_pipeline_name  # Combine model dir and pipeline name

  @property
  def credit_processed_path(self) -> Path:
    """Return full path to cleaned credit customer CSV."""
    return self.data.processed_dir / self.data.credit_filename  # Processed credit data path

  @property
  def transaction_processed_path(self) -> Path:
    """Return full path to cleaned transaction CSV."""
    return self.data.processed_dir / self.data.transaction_filename  # Processed transaction data path

  @property
  def credit_model_path(self) -> Path:
    """Return full path to saved LightGBM credit scoring model."""
    return self.model.model_dir / self.model.credit_model_name  # LightGBM model path

  @property
  def fraud_model_path(self) -> Path:
    """Return full path to saved Random Forest fraud detection model."""
    return self.model.model_dir / self.model.fraud_model_name  # Random Forest model path

  @property
  def bert_model_path(self) -> Path:
    """Return full path to saved BERT complaint classifier directory."""
    return self.model.model_dir / self.model.bert_model_dir  # BERT model directory path

  @property
  def onnx_dir(self) -> Path:
    """Return full path to ONNX model export directory."""
    return self.model.onnx_dir  # ONNX export directory path

  def ensure_directories(self) -> None:
    """Create all required project directories if they do not exist."""
    self.data.raw_dir.mkdir(parents=True, exist_ok=True)  # Create raw data directory
    self.data.processed_dir.mkdir(parents=True, exist_ok=True)  # Create processed data directory
    self.model.model_dir.mkdir(parents=True, exist_ok=True)  # Create model artifacts directory


# Default singleton config instance for convenient imports
config = Config()  # Instantiate default configuration


if __name__ == "__main__":
  """Smoke test: print config paths and create directories."""
  cfg = Config()  # Create config instance for testing
  cfg.ensure_directories()  # Ensure all directories exist
  print(f"Project: {cfg.project_name}")  # Print project name
  print(f"Python: {cfg.python_version}")  # Print target Python version
  print(f"Credit data: {cfg.credit_raw_path}")  # Print credit data path
  print(f"Transactions: {cfg.transaction_raw_path}")  # Print transaction data path
  print(f"Feature pipeline: {cfg.feature_pipeline_path}")  # Print pipeline save path
  print(f"API: {cfg.api.host}:{cfg.api.port}")  # Print API endpoint info
