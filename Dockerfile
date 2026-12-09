FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_FILE=/app/var/bookings.sqlite3 \
    OLLAMA_URL=http://host.docker.internal:11434

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY data/business.json ./data/business.json

RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/var && chown appuser /app/var
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
