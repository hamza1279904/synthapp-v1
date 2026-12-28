FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY synthlayer ./synthlayer
COPY tests ./tests

RUN pip install --no-cache-dir ".[ui,dev]"

EXPOSE 8501
CMD ["synthlayer", "ui", "--no-browser", "--port", "8501"]
