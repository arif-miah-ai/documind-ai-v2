FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY documind documind
COPY artifacts artifacts
RUN mkdir -p runtime && useradd --system --uid 10001 appuser && chown -R appuser /app
USER appuser
CMD ["sh","-c","exec uvicorn documind.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
