# Container used for the live demo on Hugging Face Spaces (works on Render too)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    DJANGO_DEBUG=0 \
    PORT=7860

# Spaces run as a non-root user with uid 1000
RUN useradd -m -u 1000 app
WORKDIR /home/app/src

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app . .
RUN python manage.py collectstatic --noinput

USER app
EXPOSE 7860

# One worker keeps memory low since each worker loads all three models
CMD gunicorn cancer_detection.wsgi:application --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120
