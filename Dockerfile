FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    VF_WEIGHTS_DIR=/app/models/weights VF_PROVIDER=CPUExecutionProvider \
    VF_CACHE_SESSIONS=1 VF_ORT_THREADS=2 VF_MAX_CONCURRENT=2
WORKDIR /app
COPY requirements.lock.txt .
RUN python -m pip install --no-cache-dir -r requirements.lock.txt && python -m pip check
COPY src/ src/
COPY models/LICENSE-Apache-2.0.txt models/
ARG VF_BUILD_MODELS=all
RUN if [ "$VF_BUILD_MODELS" = all ]; then python -m visionforge.cli models fetch --all; \
    else python -m visionforge.cli models fetch "$VF_BUILD_MODELS"; fi && \
    chmod -R a+rX /app/models && groupadd --gid 10001 visionforge && \
    useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin visionforge
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3).close()" || exit 1
CMD ["python","-m","uvicorn","visionforge.api:app","--host","0.0.0.0","--port","8000","--workers","1","--timeout-keep-alive","5","--limit-concurrency","32"]
