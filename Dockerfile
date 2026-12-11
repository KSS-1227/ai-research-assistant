FROM python:3.11-slim

# Install system dependencies needed by some packages
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install dependencies first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Render supplies PORT at runtime (defaults to 8000 for local Docker runs).
EXPOSE 10000

# Health check
HEALTHCHECK CMD sh -c 'curl --fail http://localhost:${PORT:-8000}/health || exit 1'

# Run FastAPI directly — no entrypoint script needed
CMD ["sh", "-c", "exec python -m uvicorn fastapi_app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
