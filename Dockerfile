FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
RUN python -m pip install --no-cache-dir --no-deps . && python -m pip check

COPY artifacts/ artifacts/
CMD ["python", "-m", "session_risk.replay"]
