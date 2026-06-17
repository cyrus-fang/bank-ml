"""Flask application entry point for bank ML inference API."""

from __future__ import annotations  # Enable postponed evaluation of type hints

import logging  # Application logging configuration
import sys  # Modify Python path for src imports
from pathlib import Path  # Resolve project root path

from flask import Flask, jsonify  # Flask application and JSON error responses

# Ensure project root is on sys.path for src.* imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # Parent of api/ is project root
if str(PROJECT_ROOT) not in sys.path:  # Check if root is already on path
  sys.path.insert(0, str(PROJECT_ROOT))  # Insert project root for local imports

from src.deployment.inference_service import bp, warmup_models  # Inference blueprint and warmup


def create_app() -> Flask:
  """
  Create and configure the Flask application.

  Returns:
    Configured Flask app instance with blueprints, CORS, and error handlers.
  """
  app = Flask(__name__)  # Instantiate Flask application

  # Configure logging
  logging.basicConfig(  # Set up root logger
    level=logging.INFO,  # Log INFO and above
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # Log format string
  )  # End logging config

  # Register inference blueprint (routes at root level)
  app.register_blueprint(bp)  # Mount inference routes

  # CORS headers for cross-origin API access
  @app.after_request
  def add_cors_headers(response):  # noqa: ANN001, ANN201
    """Add CORS headers to every response."""
    response.headers["Access-Control-Allow-Origin"] = "*"  # Allow all origins
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"  # Allowed HTTP methods
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"  # Allowed headers
    return response  # Return modified response

  @app.route("/", methods=["GET"])
  def index():  # noqa: ANN201
    """Root endpoint with API documentation links."""
    return jsonify({  # Return API overview
      "service": "bank-ml-inference",  # Service name
      "endpoints": {  # Available endpoints
        "health": "GET /health",  # Health check
        "models": "GET /models",  # Model metadata
        "credit": "POST /predict/credit",  # Credit scoring
        "fraud": "POST /predict/fraud",  # Fraud detection
        "complaint": "POST /predict/complaint",  # Complaint classification
      },  # End endpoints dict
    }), 200  # OK status

  # Global error handlers
  @app.errorhandler(404)
  def not_found(error):  # noqa: ANN001, ANN201
    """Handle 404 Not Found errors."""
    return jsonify({"error": "Endpoint not found", "detail": str(error)}), 404  # Not found response

  @app.errorhandler(405)
  def method_not_allowed(error):  # noqa: ANN001, ANN201
    """Handle 405 Method Not Allowed errors."""
    return jsonify({"error": "Method not allowed", "detail": str(error)}), 405  # Method not allowed response

  @app.errorhandler(500)
  def internal_error(error):  # noqa: ANN001, ANN201
    """Handle 500 Internal Server Error."""
    return jsonify({"error": "Internal server error", "detail": str(error)}), 500  # Server error response

  # Warm up models on first app creation (loads ONNX into memory)
  with app.app_context():  # Run within application context
    warmup_models()  # Pre-load and warm up all ONNX models

  return app  # Return configured Flask app


app = create_app()  # Module-level app instance for gunicorn


if __name__ == "__main__":
  """Run development server (use gunicorn in production)."""
  app.run(host="0.0.0.0", port=5000, debug=True)  # Start dev server
