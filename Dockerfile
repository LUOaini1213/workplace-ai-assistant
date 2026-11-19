# Workplace AI assistant API. The image holds code and the SYNTHETIC demo data only; it runs offline with the
# rule-based stub by default. To use a local model, point it at an Ollama server; to use the mailing-list
# corpus, build the index on the host (python -m wpa.cli fetch && python -m wpa.cli build) and mount it with
# the embedding model's files (the index was built with bge-small-en-v1.5):
#   docker run -p 8000:8000 -e WPA_LLM_BACKEND=ollama -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
#     -e WPA_CORPUS=apache -v "$PWD/data/index:/app/data/index:ro" \
#     -v "$HOME/.cache/huggingface:/home/app/.cache/huggingface:ro" workplace-ai-assistant
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    WPA_ROOT=/app WPA_CORPUS=demo WPA_LLM_BACKEND=stub WPA_STATE=/app/state
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data/demo ./data/demo
COPY monitor ./monitor
COPY results/summary.json ./results/summary.json
RUN useradd --create-home --uid 10001 app && mkdir -p state data/index && chown app:app state data/index
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "wpa.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
