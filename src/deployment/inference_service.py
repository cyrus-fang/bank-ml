"""ONNX-based inference service with cached model loading and request logging."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import json  # Load model metadata sidecars
import logging  # Request and prediction logging
import time  # Measure request latency
import uuid  # Generate unique request IDs
from dataclasses import dataclass, field  # Cached model container
from functools import lru_cache  # Process-level model cache
from pathlib import Path  # Resolve model file paths
from typing import Any  # Generic response dict type

import joblib  # Load preprocessor sidecars
import numpy as np  # Numerical inference arrays
import onnxruntime as ort  # ONNX Runtime inference engine
import pandas as pd  # Build feature DataFrames from JSON
from flask import Blueprint, jsonify, request  # Flask HTTP primitives
from tokenizers import Tokenizer  # Lightweight BERT tokenization

from src.utils.config import Config, config  # Project configuration


logger: logging.Logger = logging.getLogger("bank_ml.inference")  # Module-level logger

bp: Blueprint = Blueprint("inference", __name__)  # Flask blueprint for inference routes


@dataclass
class ModelBundle:
  """Container for a cached ONNX model session and its metadata."""

  name: str  # Model identifier (credit / fraud / bert)
  version: str  # Model version string
  session: ort.InferenceSession | None = None  # ONNX Runtime session (None for lazy load)
  preprocessor: Any = None  # sklearn preprocessor for tabular models
  metadata: dict[str, Any] = field(default_factory=dict)  # Model metadata sidecar
  tokenizer: Tokenizer | None = None  # BERT tokenizer instance


class ModelCache:
  """Singleton cache that loads ONNX models once at startup."""

  _instance: ModelCache | None = None  # Singleton instance reference
  _bundles: dict[str, ModelBundle]  # Cached model bundles keyed by name

  def __new__(cls) -> ModelCache:
    """Ensure only one ModelCache instance exists per process."""
    if cls._instance is None:  # Create instance on first access
      cls._instance = super().__new__(cls)  # Allocate singleton
      cls._instance._bundles = {}  # Initialize bundle registry
    return cls._instance  # Return singleton instance

  def load_all(self, cfg: Config | None = None) -> None:
    """
    Load all ONNX models and preprocessors into memory.

    Args:
      cfg: Project configuration; uses default if None.
    """
    if cfg is None:  # Use default config when none provided
      cfg = config  # Fall back to module-level singleton

    self._load_credit(cfg)  # Load credit scoring bundle
    self._load_fraud(cfg)  # Load fraud detection bundle
    self._load_bert(cfg)  # Load BERT complaint classifier bundle
    logger.info("All models loaded into cache: %s", list(self._bundles.keys()))  # Log loaded models

  def _load_credit(self, cfg: Config) -> None:
    """Load credit scoring ONNX model and preprocessor."""
    meta_path: Path = cfg.onnx_dir / "credit_metadata.json"  # Metadata sidecar path
    with open(meta_path, encoding="utf-8") as f:  # Open metadata JSON
      metadata: dict[str, Any] = json.load(f)  # Parse metadata
    bundle = ModelBundle(  # Create credit model bundle
      name="credit",  # Model name
      version=metadata.get("version", "unknown"),  # Version from metadata
      session=ort.InferenceSession(str(cfg.onnx_dir / "credit_model.onnx"), providers=["CPUExecutionProvider"]),  # ONNX session
      preprocessor=joblib.load(cfg.onnx_dir / "credit_preprocessor.joblib"),  # Preprocessor sidecar
      metadata=metadata,  # Attach metadata
    )  # End bundle creation
    self._bundles["credit"] = bundle  # Register in cache

  def _load_fraud(self, cfg: Config) -> None:
    """Load fraud detection ONNX model and preprocessor."""
    meta_path: Path = cfg.onnx_dir / "fraud_metadata.json"  # Metadata sidecar path
    with open(meta_path, encoding="utf-8") as f:  # Open metadata JSON
      metadata: dict[str, Any] = json.load(f)  # Parse metadata
    bundle = ModelBundle(  # Create fraud model bundle
      name="fraud",  # Model name
      version=metadata.get("version", "unknown"),  # Version from metadata
      session=ort.InferenceSession(str(cfg.onnx_dir / "fraud_model.onnx"), providers=["CPUExecutionProvider"]),  # ONNX session
      preprocessor=joblib.load(cfg.onnx_dir / "fraud_preprocessor.joblib"),  # Preprocessor sidecar
      metadata=metadata,  # Attach metadata
    )  # End bundle creation
    self._bundles["fraud"] = bundle  # Register in cache

  def _load_bert(self, cfg: Config) -> None:
    """Load BERT ONNX model, tokenizer, and label metadata."""
    bert_dir: Path = cfg.onnx_dir / "bert"  # BERT ONNX bundle directory
    meta_path: Path = bert_dir / "metadata.json"  # Metadata sidecar path
    with open(meta_path, encoding="utf-8") as f:  # Open metadata JSON
      metadata: dict[str, Any] = json.load(f)  # Parse metadata
    bundle = ModelBundle(  # Create BERT model bundle
      name="bert",  # Model name
      version=metadata.get("version", "unknown"),  # Version from metadata
      session=ort.InferenceSession(str(bert_dir / "model.onnx"), providers=["CPUExecutionProvider"]),  # ONNX session
      metadata=metadata,  # Attach metadata
      tokenizer=Tokenizer.from_file(str(bert_dir / "tokenizer.json")),  # Load tokenizer
    )  # End bundle creation
    self._bundles["bert"] = bundle  # Register in cache

  def get(self, name: str) -> ModelBundle:
    """
    Retrieve a cached model bundle by name.

    Args:
      name: Model identifier (credit / fraud / bert).

    Returns:
      Cached ModelBundle instance.

    Raises:
      KeyError: If the model has not been loaded.
    """
    if name not in self._bundles:  # Guard against missing model
      raise KeyError(f"Model '{name}' not loaded. Call load_all() first.")  # Raise clear error
    return self._bundles[name]  # Return cached bundle

  def list_models(self) -> list[dict[str, str]]:
    """
    Return metadata for all loaded models.

    Returns:
      List of dicts with model name, version, and type.
    """
    return [  # Build model info list
      {
        "name": b.name,  # Model identifier
        "version": b.version,  # Model version
        "type": b.metadata.get("model_type", "unknown"),  # Model family
      }
      for b in self._bundles.values()  # Iterate cached bundles
    ]  # End list comprehension


@lru_cache(maxsize=1)
def get_model_cache() -> ModelCache:
  """
  Return the process-level singleton ModelCache (loads models on first call).

  Returns:
    Initialized ModelCache with all models loaded.
  """
  cache = ModelCache()  # Get singleton cache instance
  cache.load_all()  # Load all ONNX models into memory
  return cache  # Return initialized cache


def warmup_models(cfg: Config | None = None) -> None:
  """
  Run dummy inference on all models to warm up ONNX Runtime sessions.

  Args:
    cfg: Project configuration; uses default if None.
  """
  if cfg is None:  # Use default config when none provided
    cfg = config  # Fall back to module-level singleton

  cache = get_model_cache()  # Ensure models are loaded

  # Warm up credit model
  credit_bundle = cache.get("credit")  # Get credit bundle
  credit_sample = pd.DataFrame({col: [0] for col in credit_bundle.metadata["input_columns"]})  # Dummy row
  credit_sample.loc[0] = {  # Fill realistic sample values
    "customer_id": "WARMUP", "age": 35, "income": 75000.0, "employment_years": 10,
    "credit_history_months": 84, "num_existing_loans": 2, "loan_amount": 25000.0,
    "loan_purpose": "home", "education_level": "bachelor", "marital_status": "married",
    "housing_type": "own", "debt_to_income_ratio": 0.35, "num_late_payments": 1,
    "num_credit_inquiries": 2,
  }  # End sample values
  _predict_credit(credit_sample.iloc[[0]].to_dict(orient="records")[0], str(uuid.uuid4()), credit_bundle)  # Warmup run

  # Warm up fraud model
  fraud_bundle = cache.get("fraud")  # Get fraud bundle
  fraud_sample = {  # Dummy transaction record
    "transaction_id": "WARMUP", "customer_id": "CUST_000001", "amount": 150.0,
    "transaction_type": "purchase", "merchant_category": "grocery",
    "time_of_day": 14, "day_of_week": 3, "distance_from_home_km": 5.0,
    "is_foreign_transaction": 0,
  }  # End fraud sample
  _predict_fraud(fraud_sample, str(uuid.uuid4()), fraud_bundle)  # Warmup run

  # Warm up BERT model
  bert_bundle = cache.get("bert")  # Get BERT bundle
  _predict_complaint("账户登录测试", str(uuid.uuid4()), bert_bundle)  # Warmup run

  logger.info("Model warmup completed for all endpoints")  # Log warmup completion


def _risk_level(probability: float) -> str:
  """
  Map default probability to a human-readable risk level.

  Args:
    probability: Predicted default probability.

  Returns:
    Risk level string (low / medium / high).
  """
  if probability < 0.3:  # Low risk threshold
    return "low"  # Low risk label
  if probability < 0.6:  # Medium risk threshold
    return "medium"  # Medium risk label
  return "high"  # High risk label


def _onnx_predict_proba(session: ort.InferenceSession, X: np.ndarray, positive_class: int = 1) -> np.ndarray:
  """
  Run ONNX tabular classifier and return positive-class probabilities.

  Args:
    session: ONNX Runtime inference session.
    X: Float feature matrix of shape (n_samples, n_features).
    positive_class: Index of the positive class label.

  Returns:
    Array of positive-class probabilities.
  """
  input_name: str = session.get_inputs()[0].name  # Resolve ONNX input node name
  outputs: list[Any] = session.run(None, {input_name: X.astype(np.float32)})  # Run inference
  proba_output: Any = outputs[-1]  # Probability output is typically the last tensor
  if isinstance(proba_output, list) and proba_output and isinstance(proba_output[0], dict):  # ZipMap format
    return np.array([float(row[positive_class]) for row in proba_output], dtype=np.float32)  # Extract class prob
  proba_array: np.ndarray = np.asarray(proba_output, dtype=np.float32)  # Cast to float array
  if proba_array.ndim == 2:  # Two-column probability matrix
    return proba_array[:, positive_class]  # Return positive-class column
  return proba_array.flatten()  # Return flattened vector as fallback


def _predict_credit(data: dict[str, Any], request_id: str, bundle: ModelBundle) -> dict[str, Any]:
  """
  Run credit scoring inference on a single customer record.

  Args:
    data: Customer feature dictionary from JSON body.
    request_id: Unique request identifier for tracing.
    bundle: Cached credit model bundle.

  Returns:
    Prediction response dictionary.
  """
  df: pd.DataFrame = pd.DataFrame([data])  # Build single-row DataFrame
  X: np.ndarray = bundle.preprocessor.transform(df)  # Apply feature preprocessing
  proba: float = float(_onnx_predict_proba(bundle.session, X, int(bundle.metadata.get("positive_class", 1)))[0])  # ONNX default probability
  threshold: float = float(bundle.metadata.get("threshold", 0.5))  # Decision threshold
  return {  # Build response payload
    "request_id": request_id,  # Trace identifier
    "default_probability": round(proba, 4),  # Predicted default probability
    "risk_level": _risk_level(proba),  # Human-readable risk level
    "will_default": proba >= threshold,  # Binary default prediction
    "threshold": threshold,  # Threshold used for decision
  }  # End response dict


def _predict_fraud(data: dict[str, Any], request_id: str, bundle: ModelBundle) -> dict[str, Any]:
  """
  Run fraud detection inference on a single transaction record.

  Args:
    data: Transaction feature dictionary from JSON body.
    request_id: Unique request identifier for tracing.
    bundle: Cached fraud model bundle.

  Returns:
    Prediction response dictionary.
  """
  df: pd.DataFrame = pd.DataFrame([data])  # Build single-row DataFrame
  X: np.ndarray = bundle.preprocessor.transform(df)  # Apply feature preprocessing
  proba: float = float(_onnx_predict_proba(bundle.session, X, int(bundle.metadata.get("positive_class", 1)))[0])  # ONNX fraud probability
  threshold: float = float(bundle.metadata.get("threshold", 0.5))  # Decision threshold
  return {  # Build response payload
    "request_id": request_id,  # Trace identifier
    "fraud_probability": round(proba, 4),  # Predicted fraud probability
    "is_fraudulent": proba >= threshold,  # Binary fraud prediction
    "threshold": threshold,  # Threshold used for decision
  }  # End response dict


def _predict_complaint(text: str, request_id: str, bundle: ModelBundle) -> dict[str, Any]:
  """
  Run BERT complaint classification on a single text input.

  Args:
    text: Complaint text string.
    request_id: Unique request identifier for tracing.
    bundle: Cached BERT model bundle.

  Returns:
    Prediction response dictionary.
  """
  max_length: int = int(bundle.metadata.get("max_length", 128))  # Max token sequence length
  encoded = bundle.tokenizer.encode(text)  # Tokenize complaint text
  input_ids: np.ndarray = np.array([encoded.ids[:max_length]], dtype=np.int64)  # Truncate token IDs
  attention_mask: np.ndarray = np.ones_like(input_ids, dtype=np.int64)  # Build attention mask

  # Pad to max_length if truncated sequence is shorter
  if input_ids.shape[1] < max_length:  # Pad when sequence is shorter than max_length
    pad_len: int = max_length - input_ids.shape[1]  # Number of padding tokens needed
    input_ids = np.pad(input_ids, ((0, 0), (0, pad_len)), constant_values=0)  # Pad input IDs
    attention_mask = np.pad(attention_mask, ((0, 0), (0, pad_len)), constant_values=0)  # Pad mask

  logits: np.ndarray = bundle.session.run(  # Run BERT ONNX inference
    None,
    {"input_ids": input_ids, "attention_mask": attention_mask},
  )[0]  # Extract logits output

  # Softmax over logits to get class probabilities
  exp_logits: np.ndarray = np.exp(logits - np.max(logits, axis=-1, keepdims=True))  # Numerically stable exp
  probabilities: np.ndarray = exp_logits / exp_logits.sum(axis=-1, keepdims=True)  # Normalize to probabilities
  pred_idx: int = int(np.argmax(probabilities, axis=-1)[0])  # Predicted class index
  confidence: float = float(probabilities[0, pred_idx])  # Confidence of top class

  id2label: dict[str, str] = bundle.metadata.get("id2label", {})  # Id-to-label mapping
  label: str = id2label.get(str(pred_idx), f"CLASS_{pred_idx}")  # Resolve label string

  return {  # Build response payload
    "request_id": request_id,  # Trace identifier
    "category": label,  # Predicted complaint category
    "confidence": round(confidence, 4),  # Prediction confidence
    "probabilities": {  # Per-class probability breakdown
      id2label.get(str(i), f"CLASS_{i}"): round(float(probabilities[0, i]), 4)
      for i in range(probabilities.shape[1])  # Iterate all classes
    },  # End probabilities dict
  }  # End response dict


def _log_request(endpoint: str, request_id: str, latency_ms: float, result: dict[str, Any]) -> None:
  """
  Log request metadata, latency, and prediction summary.

  Args:
    endpoint: API endpoint path.
    request_id: Unique request identifier.
    latency_ms: Request processing time in milliseconds.
    result: Prediction result dictionary.
  """
  summary: dict[str, Any] = {k: v for k, v in result.items() if k != "probabilities"}  # Compact log fields
  logger.info(  # Write structured request log
    "endpoint=%s request_id=%s latency_ms=%.2f result=%s",
    endpoint, request_id, latency_ms, summary,
  )  # End log call


@bp.route("/health", methods=["GET"])
def health() -> tuple[Any, int]:
  """Health check endpoint returning service status."""
  return jsonify({"status": "healthy", "service": "bank-ml-inference"}), 200  # Return healthy status


@bp.route("/models", methods=["GET"])
def models_info() -> tuple[Any, int]:
  """Return list of loaded models and their versions."""
  cache = get_model_cache()  # Access model cache
  return jsonify({"models": cache.list_models(), "count": len(cache._bundles)}), 200  # Return model list


@bp.route("/predict/credit", methods=["POST"])
def predict_credit() -> tuple[Any, int]:
  """Predict credit default risk from customer JSON payload."""
  start: float = time.perf_counter()  # Record start time
  request_id: str = str(uuid.uuid4())  # Generate trace ID
  data: dict[str, Any] = request.get_json(force=True, silent=True) or {}  # Parse JSON body

  if not data:  # Reject empty request body
    return jsonify({"error": "Request body required", "request_id": request_id}), 400  # Bad request

  try:  # Run inference inside try block
    cache = get_model_cache()  # Access model cache
    result = _predict_credit(data, request_id, cache.get("credit"))  # Run credit prediction
    latency_ms: float = (time.perf_counter() - start) * 1000  # Compute latency in ms
    _log_request("/predict/credit", request_id, latency_ms, result)  # Log request
    result["latency_ms"] = round(latency_ms, 2)  # Attach latency to response
    return jsonify(result), 200  # Return prediction
  except Exception as exc:  # Catch inference errors
    logger.exception("Credit prediction failed request_id=%s", request_id)  # Log exception
    return jsonify({"error": str(exc), "request_id": request_id}), 500  # Internal server error


@bp.route("/predict/fraud", methods=["POST"])
def predict_fraud() -> tuple[Any, int]:
  """Predict transaction fraud from transaction JSON payload."""
  start: float = time.perf_counter()  # Record start time
  request_id: str = str(uuid.uuid4())  # Generate trace ID
  data: dict[str, Any] = request.get_json(force=True, silent=True) or {}  # Parse JSON body

  if not data:  # Reject empty request body
    return jsonify({"error": "Request body required", "request_id": request_id}), 400  # Bad request

  try:  # Run inference inside try block
    cache = get_model_cache()  # Access model cache
    result = _predict_fraud(data, request_id, cache.get("fraud"))  # Run fraud prediction
    latency_ms: float = (time.perf_counter() - start) * 1000  # Compute latency in ms
    _log_request("/predict/fraud", request_id, latency_ms, result)  # Log request
    result["latency_ms"] = round(latency_ms, 2)  # Attach latency to response
    return jsonify(result), 200  # Return prediction
  except Exception as exc:  # Catch inference errors
    logger.exception("Fraud prediction failed request_id=%s", request_id)  # Log exception
    return jsonify({"error": str(exc), "request_id": request_id}), 500  # Internal server error


@bp.route("/predict/complaint", methods=["POST"])
def predict_complaint() -> tuple[Any, int]:
  """Classify bank complaint text from JSON payload with 'text' field."""
  start: float = time.perf_counter()  # Record start time
  request_id: str = str(uuid.uuid4())  # Generate trace ID
  data: dict[str, Any] = request.get_json(force=True, silent=True) or {}  # Parse JSON body
  text: str = data.get("text", "")  # Extract complaint text

  if not text:  # Reject missing text field
    return jsonify({"error": "Field 'text' is required", "request_id": request_id}), 400  # Bad request

  try:  # Run inference inside try block
    cache = get_model_cache()  # Access model cache
    result = _predict_complaint(text, request_id, cache.get("bert"))  # Run complaint classification
    latency_ms: float = (time.perf_counter() - start) * 1000  # Compute latency in ms
    _log_request("/predict/complaint", request_id, latency_ms, result)  # Log request
    result["latency_ms"] = round(latency_ms, 2)  # Attach latency to response
    return jsonify(result), 200  # Return prediction
  except Exception as exc:  # Catch inference errors
    logger.exception("Complaint prediction failed request_id=%s", request_id)  # Log exception
    return jsonify({"error": str(exc), "request_id": request_id}), 500  # Internal server error
