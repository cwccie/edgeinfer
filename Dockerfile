FROM python:3.11-slim AS base

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml LICENSE README.md ./
COPY src/ src/

# Install the package
RUN pip install --no-cache-dir .

# Create model store directory
RUN mkdir -p /models

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8080/health'); assert r.status_code == 200"

ENTRYPOINT ["edgeinfer"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
