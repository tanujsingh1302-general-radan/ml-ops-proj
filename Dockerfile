# ── Stage: Runtime ──────────────────────────────────────────────
FROM python:3.11-slim

LABEL maintainer="Sid"
LABEL description="Game Win Predictor - ML model as REST API"
LABEL version="1.0"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY train_model.py .
COPY app.py .

# Train the model at build time (generates model/ and data/ directories)
RUN python train_model.py

# Expose port
EXPOSE 5000

# Environment variables
ENV PORT=5000
ENV MODEL_PATH=model/game_predictor.pkl
ENV SCALER_PATH=model/scaler.pkl

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

# Run the Flask app
CMD ["python", "app.py"]
