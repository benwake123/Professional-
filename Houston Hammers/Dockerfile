FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Credentials are injected as environment variables or a mounted credentials.env
CMD ["python", "-m", "hh", "serve", "--host", "0.0.0.0", "--port", "8000"]
