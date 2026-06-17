"""Export trained models to ONNX format with output validation."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import json  # Serialize metadata sidecars
import shutil  # Copy tokenizer files to ONNX bundle
import sys  # Access sys.path for module imports in __main__
from pathlib import Path  # Handle file system paths
from typing import Any  # Generic dict value type

import joblib  # Load sklearn/imblearn pipelines
import numpy as np  # Numerical validation arrays
import onnx  # Load and check ONNX model graphs
import onnxruntime as ort  # Run ONNX inference for validation
import pandas as pd  # Build sample DataFrames for export
from onnxmltools import convert_lightgbm  # Convert LightGBM models to ONNX
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxmlFloatTensorType  # onnxmltools input type
from skl2onnx import convert_sklearn  # Convert sklearn models to ONNX
from skl2onnx.common.data_types import FloatTensorType  # skl2onnx input type
from sklearn.pipeline import Pipeline  # Type hint for loaded pipelines

# Add project root to path when running as script
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Resolve project root two levels up
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.models.text_classifier import COMPLAINT_LABELS, ID2LABEL, LABEL2ID  # BERT label maps
from src.utils.config import Config, config  # Project configuration


def _sample_credit_row() -> pd.DataFrame:
  """Return a one-row sample credit customer DataFrame for export validation."""
  return pd.DataFrame({  # Minimal valid credit feature row
    "customer_id": ["CUST_000001"],  # Customer identifier
    "age": [35],  # Age in years
    "income": [75000.0],  # Annual income
    "employment_years": [10],  # Employment tenure
    "credit_history_months": [84],  # Credit history length
    "num_existing_loans": [2],  # Existing loan count
    "loan_amount": [25000.0],  # Requested loan amount
    "loan_purpose": ["home"],  # Loan purpose category
    "education_level": ["bachelor"],  # Education level
    "marital_status": ["married"],  # Marital status
    "housing_type": ["own"],  # Housing type
    "debt_to_income_ratio": [0.35],  # Debt-to-income ratio
    "num_late_payments": [1],  # Late payment count
    "num_credit_inquiries": [2],  # Credit inquiry count
  })  # End sample DataFrame


def _sample_transaction_row() -> pd.DataFrame:
  """Return a one-row sample transaction DataFrame for export validation."""
  return pd.DataFrame({  # Minimal valid transaction feature row
    "transaction_id": ["TXN_00000001"],  # Transaction identifier
    "customer_id": ["CUST_000001"],  # Customer identifier
    "amount": [150.0],  # Transaction amount
    "transaction_type": ["purchase"],  # Transaction type
    "merchant_category": ["grocery"],  # Merchant category
    "time_of_day": [14],  # Hour of day
    "day_of_week": [3],  # Day of week index
    "distance_from_home_km": [5.0],  # Distance from home
    "is_foreign_transaction": [0],  # Foreign transaction flag
  })  # End sample DataFrame


def _parse_onnx_probabilities(outputs: list[Any], positive_class: int = 1) -> np.ndarray:
  """
  Parse ONNX classifier outputs into positive-class probabilities.

  Handles both tensor probability matrices and ZipMap sequence outputs.

  Args:
    outputs: List of ONNX Runtime output arrays.
    positive_class: Index of the positive class label.

  Returns:
    Array of positive-class probabilities per sample.
  """
  proba_output: Any = outputs[-1]  # Probability output is typically the last tensor
  if isinstance(proba_output, list) and proba_output and isinstance(proba_output[0], dict):  # ZipMap format
    return np.array([float(row[positive_class]) for row in proba_output], dtype=np.float32)  # Extract class prob
  proba_array: np.ndarray = np.asarray(proba_output, dtype=np.float32)  # Cast to float array
  if proba_array.ndim == 2:  # Two-column probability matrix
    return proba_array[:, positive_class]  # Return positive-class column
  return proba_array.flatten()  # Return flattened vector as fallback


def _validate_onnx_classifier(
  classifier: Any,  # Fitted sklearn-compatible classifier
  X: np.ndarray,  # Transformed feature matrix
  onnx_path: Path,  # Path to exported ONNX file
  positive_class: int = 1,  # Positive class index
  atol: float = 1e-4,  # Absolute tolerance for allclose
) -> bool:
  """
  Validate ONNX classifier positive-class probabilities match sklearn.

  Args:
    classifier: Fitted classifier with predict_proba method.
    X: Transformed float feature matrix.
    onnx_path: Path to ONNX model file.
    positive_class: Index of positive class in probability vector.
    atol: Absolute tolerance for np.allclose.

  Returns:
    True if positive-class probabilities are numerically close.
  """
  sklearn_pos: np.ndarray = classifier.predict_proba(X.astype(np.float32))[:, positive_class]  # Sklearn proba
  session: ort.InferenceSession = ort.InferenceSession(  # Create ONNX Runtime session
    str(onnx_path), providers=["CPUExecutionProvider"],
  )  # End session creation
  input_name: str = session.get_inputs()[0].name  # Resolve ONNX input node name
  onnx_outputs: list[Any] = session.run(None, {input_name: X.astype(np.float32)})  # Run ONNX inference
  onnx_pos: np.ndarray = _parse_onnx_probabilities(onnx_outputs, positive_class)  # Parse ONNX proba
  is_close: bool = bool(np.allclose(sklearn_pos, onnx_pos, atol=atol))  # Compare positive-class proba
  max_diff: float = float(np.max(np.abs(sklearn_pos - onnx_pos)))  # Maximum absolute difference
  print(f"  Validation {'PASSED' if is_close else 'FAILED'}: max diff = {max_diff:.2e}")  # Log result
  return is_close  # Return validation status


def export_credit_onnx(cfg: Config) -> Path:
  """
  Export LightGBM credit scoring classifier to ONNX via onnxmltools.

  Args:
    cfg: Project configuration.

  Returns:
    Path to exported ONNX model file.
  """
  print("Exporting LightGBM credit model to ONNX...")  # Log export start
  pipeline: Pipeline = joblib.load(cfg.credit_model_path)  # Load full credit pipeline
  preprocessor = pipeline.named_steps["preprocessor"]  # Extract preprocessor step
  classifier = pipeline.named_steps["classifier"]  # Extract LightGBM classifier

  sample_df: pd.DataFrame = _sample_credit_row()  # Build sample input row
  X_sample: np.ndarray = preprocessor.transform(sample_df).astype(np.float32)  # Transform to float matrix
  n_features: int = X_sample.shape[1]  # Count transformed features

  initial_types = [("input", OnnxmlFloatTensorType([None, n_features]))]  # Declare dynamic batch input
  onnx_model = convert_lightgbm(  # Convert LightGBM classifier via onnxmltools
    classifier, initial_types=initial_types, target_opset=15,
  )  # End ONNX conversion

  onnx_path: Path = cfg.onnx_dir / "credit_model.onnx"  # Output ONNX path
  cfg.onnx_dir.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
  with open(onnx_path, "wb") as f:  # Open file for binary write
    f.write(onnx_model.SerializeToString())  # Write ONNX bytes

  joblib.dump(preprocessor, cfg.onnx_dir / "credit_preprocessor.joblib")  # Save preprocessor sidecar

  metadata: dict[str, Any] = {  # Build metadata sidecar
    "model_type": "lightgbm",  # Model family
    "n_features": n_features,  # Transformed feature count
    "threshold": float(getattr(pipeline, "threshold_", 0.5)),  # Decision threshold
    "positive_class": 1,  # Positive class index for probability parsing
    "input_columns": list(sample_df.columns),  # Raw input column names
    "version": cfg.model.version,  # Model version
  }  # End metadata dict
  with open(cfg.onnx_dir / "credit_metadata.json", "w", encoding="utf-8") as f:  # Write metadata JSON
    json.dump(metadata, f, indent=2, ensure_ascii=False)  # Serialize metadata

  onnx.checker.check_model(onnx.load(str(onnx_path)))  # Validate ONNX graph structure
  _validate_onnx_classifier(classifier, X_sample, onnx_path, positive_class=1)  # Compare ONNX vs sklearn
  print(f"  Saved to {onnx_path}")  # Log save path
  return onnx_path  # Return ONNX path


def export_fraud_onnx(cfg: Config) -> Path:
  """
  Export Random Forest fraud classifier to ONNX (inference excludes SMOTE).

  Args:
    cfg: Project configuration.

  Returns:
    Path to exported ONNX model file.
  """
  print("Exporting Random Forest fraud model to ONNX...")  # Log export start
  pipeline = joblib.load(cfg.fraud_model_path)  # Load imblearn pipeline with SMOTE
  preprocessor = pipeline.named_steps["preprocessor"]  # Extract preprocessor step
  classifier = pipeline.named_steps["classifier"]  # Extract Random Forest classifier

  sample_df: pd.DataFrame = _sample_transaction_row()  # Build sample input row
  X_sample: np.ndarray = preprocessor.transform(sample_df).astype(np.float32)  # Transform to float matrix
  n_features: int = X_sample.shape[1]  # Count transformed features

  initial_types = [("input", FloatTensorType([None, n_features]))]  # Declare dynamic batch input
  onnx_model = convert_sklearn(  # Convert Random Forest via skl2onnx (ZipMap output)
    classifier, initial_types=initial_types, target_opset=15,
  )  # End ONNX conversion

  onnx_path: Path = cfg.onnx_dir / "fraud_model.onnx"  # Output ONNX path
  with open(onnx_path, "wb") as f:  # Open file for binary write
    f.write(onnx_model.SerializeToString())  # Write ONNX bytes

  joblib.dump(preprocessor, cfg.onnx_dir / "fraud_preprocessor.joblib")  # Save preprocessor sidecar

  metadata: dict[str, Any] = {  # Build metadata sidecar
    "model_type": "random_forest",  # Model family
    "n_features": n_features,  # Transformed feature count
    "threshold": 0.5,  # Default fraud decision threshold
    "positive_class": 1,  # Positive class index for probability parsing
    "input_columns": list(sample_df.columns),  # Raw input column names
    "version": cfg.model.version,  # Model version
  }  # End metadata dict
  with open(cfg.onnx_dir / "fraud_metadata.json", "w", encoding="utf-8") as f:  # Write metadata JSON
    json.dump(metadata, f, indent=2, ensure_ascii=False)  # Serialize metadata

  onnx.checker.check_model(onnx.load(str(onnx_path)))  # Validate ONNX graph structure
  _validate_onnx_classifier(classifier, X_sample, onnx_path, positive_class=1)  # Compare ONNX vs sklearn
  print(f"  Saved to {onnx_path}")  # Log save path
  return onnx_path  # Return ONNX path


def export_bert_onnx(cfg: Config, max_length: int = 128) -> Path:
  """
  Export fine-tuned BERT complaint classifier to ONNX with dynamic batch axis.

  Args:
    cfg: Project configuration.
    max_length: Maximum token sequence length.

  Returns:
    Path to exported ONNX model file.
  """
  import torch  # Lazy import to avoid heavy startup when exporting tabular models only
  from transformers import AutoModelForSequenceClassification, AutoTokenizer  # BERT load

  print("Exporting BERT complaint classifier to ONNX...")  # Log export start
  model_dir: Path = cfg.bert_model_path  # Source BERT model directory
  bert_onnx_dir: Path = cfg.onnx_dir / "bert"  # Target ONNX bundle directory
  bert_onnx_dir.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists

  tokenizer = AutoTokenizer.from_pretrained(str(model_dir))  # Load fine-tuned tokenizer
  model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))  # Load fine-tuned BERT
  model.eval()  # Set model to evaluation mode

  sample_text: str = "我的银行账户无法登录，请尽快处理。"  # Sample Chinese complaint text
  encoded = tokenizer(  # Tokenize sample text
    sample_text, return_tensors="pt", padding="max_length", truncation=True, max_length=max_length,
  )  # End tokenization
  input_ids: torch.Tensor = encoded["input_ids"]  # Input token IDs tensor
  attention_mask: torch.Tensor = encoded["attention_mask"]  # Attention mask tensor

  onnx_path: Path = bert_onnx_dir / "model.onnx"  # Output ONNX path
  torch.onnx.export(  # Export PyTorch model to ONNX
    model,  # Model to export
    (input_ids, attention_mask),  # Example inputs tuple
    str(onnx_path),  # Output file path
    input_names=["input_ids", "attention_mask"],  # ONNX input node names
    output_names=["logits"],  # ONNX output node name
    dynamic_axes={  # Dynamic batch and sequence dimensions
      "input_ids": {0: "batch_size", 1: "sequence"},  # Dynamic axes for token IDs
      "attention_mask": {0: "batch_size", 1: "sequence"},  # Dynamic axes for attention mask
      "logits": {0: "batch_size"},  # Dynamic batch axis for logits
    },  # End dynamic axes
    opset_version=14,  # ONNX opset version
    do_constant_folding=True,  # Enable constant folding optimization
  )  # End ONNX export

  for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"):  # Tokenizer files
    src: Path = model_dir / fname  # Source file path
    if src.exists():  # Copy only if file exists
      shutil.copy2(src, bert_onnx_dir / fname)  # Copy tokenizer artifact

  metadata: dict[str, Any] = {  # Build metadata sidecar
    "model_type": "bert",  # Model family
    "model_name": "bert-base-chinese",  # Base model identifier
    "max_length": max_length,  # Maximum sequence length
    "labels": COMPLAINT_LABELS,  # Class label list
    "label2id": LABEL2ID,  # Label-to-id mapping
    "id2label": {str(k): v for k, v in ID2LABEL.items()},  # Id-to-label mapping (JSON-safe keys)
    "version": cfg.model.version,  # Model version
  }  # End metadata dict
  with open(bert_onnx_dir / "metadata.json", "w", encoding="utf-8") as f:  # Write metadata JSON
    json.dump(metadata, f, indent=2, ensure_ascii=False)  # Serialize metadata

  with torch.no_grad():  # Disable gradient computation
    torch_logits: np.ndarray = model(input_ids, attention_mask=attention_mask).logits.numpy()  # PyTorch logits

  session: ort.InferenceSession = ort.InferenceSession(  # Create ONNX Runtime session
    str(onnx_path), providers=["CPUExecutionProvider"],
  )  # End session creation
  onnx_logits: np.ndarray = session.run(  # Run ONNX inference
    None,
    {
      "input_ids": input_ids.numpy().astype(np.int64),  # Feed token IDs
      "attention_mask": attention_mask.numpy().astype(np.int64),  # Feed attention mask
    },
  )[0]  # Extract logits output
  is_close: bool = bool(np.allclose(torch_logits, onnx_logits, atol=1e-4))  # Compare outputs
  print(f"  Validation {'PASSED' if is_close else 'FAILED'}: max diff = {np.max(np.abs(torch_logits - onnx_logits)):.2e}")  # Log result

  onnx.checker.check_model(onnx.load(str(onnx_path)))  # Validate ONNX graph structure
  print(f"  Saved to {onnx_path}")  # Log save path
  return onnx_path  # Return ONNX path


def export_all_models(cfg: Config | None = None) -> dict[str, Path]:
  """
  Export all trained models to ONNX format with validation.

  Args:
    cfg: Project configuration; uses default if None.

  Returns:
    Dictionary mapping model names to ONNX file paths.
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cfg.onnx_dir.mkdir(parents=True, exist_ok=True)  # Ensure ONNX output directory exists
  paths: dict[str, Path] = {  # Collect exported model paths
    "credit": export_credit_onnx(cfg),  # Export LightGBM credit model
    "fraud": export_fraud_onnx(cfg),  # Export Random Forest fraud model
    "bert": export_bert_onnx(cfg),  # Export BERT complaint classifier
  }  # End paths dict
  print("\nAll models exported successfully.")  # Log completion
  return paths  # Return path dictionary


if __name__ == "__main__":
  """Export all models to ONNX and validate outputs."""
  export_all_models()  # Run full export pipeline
