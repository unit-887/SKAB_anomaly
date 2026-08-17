# Multi-stage Dockerfile for SKAB Anomaly Detection Service
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Builder stage
# =============================================================================
FROM base as builder

COPY requirements.txt .

RUN pip install --user --no-cache-dir -r requirements.txt

# =============================================================================
# Runtime stage
# =============================================================================
FROM base as runtime

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

# Copy installed packages from builder
COPY --from=builder /root/.local /home/appuser/.local

# Make sure scripts in .local are usable
ENV PATH=/home/appuser/.local/bin:$PATH

# Copy application code
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser scripts/ ./scripts/

# Create directories for data and outputs
RUN mkdir -p /app/data/raw /app/data/processed /app/outputs /app/logs \
    && chown -R appuser:appuser /app

USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=5)" || exit 1

# Default command
CMD ["python", "-m", "src.serving.app", "--checkpoint", "/app/outputs/final_model.pt", "--config", "/app/configs/training.yaml", "--host", "0.0.0.0", "--port", "8000"]
