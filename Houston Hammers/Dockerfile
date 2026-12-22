FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# Production extras: PostgreSQL driver and S3 client
RUN pip install --no-cache-dir -r requirements.txt "psycopg[binary]>=3.1" "boto3>=1.34" "google-api-python-client>=2.100" "google-auth>=2.23"
COPY . .
RUN useradd -m hh && mkdir -p /app/data && chown -R hh /app/data
USER hh
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1
# Credentials are injected as environment variables (preferred) or a mounted credentials.env
CMD ["python", "-m", "hh", "serve", "--host", "0.0.0.0", "--port", "8000"]
