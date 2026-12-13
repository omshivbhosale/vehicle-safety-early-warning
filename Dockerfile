# One image for the API and the dashboard. Data, trained models and the API key are
# NOT baked in: mount data/ and pass GROQ_API_KEY at run time (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY pipelines ./pipelines
COPY models ./models
COPY agent ./agent
COPY api ./api
COPY dashboard ./dashboard

# Run as a non-root user. The copied code keeps the file permissions it had on the
# host (sometimes owner-only), so make it readable for that user.
RUN chmod -R a+rX /app && useradd --create-home appuser
USER appuser

EXPOSE 8000 8501
# Default: the API. docker-compose.yml also starts the dashboard from this image.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
