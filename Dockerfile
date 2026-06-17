# Stage 1: export ONNX models (build-time only, not included in final image)
FROM python:3.12-slim AS exporter

WORKDIR /build

# Install export dependencies
RUN pip install --no-cache-dir \
    onnx onnxruntime onnxscript numpy pandas scikit-learn joblib \
    lightgbm skl2onnx onnxmltools \
    torch transformers tokenizers tqdm imbalanced-learn \
    && pip cache purge

# Copy source and trained models
COPY src/ src/
COPY models/lgb_credit_scoring.pkl models/rf_fraud_detection.pkl models/
COPY models/bert_complaint_classifier/ models/bert_complaint_classifier/

# Export all models to ONNX
RUN python -m src.deployment.export_onnx


# Stage 2: minimal runtime image
FROM python:3.12-slim AS runtime

WORKDIR /app

# Install only API runtime dependencies (no torch/transformers)
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip cache purge \
    && rm -rf /root/.cache

# Copy application code (minimal src tree for preprocessor unpickling)
COPY api/ api/
COPY src/__init__.py src/
COPY src/utils/ src/utils/
COPY src/etl/__init__.py src/etl/
COPY src/etl/feature_engine.py src/etl/
COPY src/deployment/ src/deployment/
COPY src/models/__init__.py src/models/
COPY src/models/text_classifier.py src/models/

# Copy ONNX models and preprocessors from exporter stage
COPY --from=exporter /build/models/onnx/ models/onnx/

# Non-root user for security
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "--timeout", "120", "api.app:app"]
