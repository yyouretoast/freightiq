FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_home \
    FASTEMBED_CACHE_PATH=/tmp/fastembed_cache \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Populate the demonstration registry (idempotent: skipped if carriers.db already present)
RUN python scripts/seed_db.py

RUN mkdir -p /tmp/hf_home /tmp/fastembed_cache && useradd -m appuser && chown -R appuser:appuser /app /tmp/hf_home /tmp/fastembed_cache
USER appuser

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
