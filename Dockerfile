# syntax=docker/dockerfile:1
#
# Fixes over the original image:
#   * Python 3.10 to match what the Jenkins agent builds with. The original
#     image was 3.8.2 while the pipeline's conda env was 3.10 - so the tested
#     interpreter was not the shipped one.
#   * src/ is actually copied in. The original copied only app.py, engine.py,
#     style.css and the logo, so `from src import ...` failed at runtime and
#     the app depended on a bind mount to work at all.
#   * The spaCy model is baked into the image rather than downloaded on first
#     request.
#   * A HEALTHCHECK, so an image that starts but cannot serve is detectable.

##############
# BUILD STAGE #
##############
FROM python:3.10-slim-bookworm AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV"

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install '.[ml,app]' && \
    python -m spacy download en_core_web_sm

################
# RUNTIME STAGE #
################
FROM python:3.10-slim-bookworm AS runtime

ARG USER_ID=1000
ARG GROUP_ID=1000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    SEARCH_DATA_DIR=/app/data \
    SEARCH_ARTIFACTS_DIR=/app/artifacts

RUN groupadd --gid "$GROUP_ID" app && \
    useradd --uid "$USER_ID" --gid app --create-home --shell /bin/bash app && \
    mkdir -p /app/data /app/artifacts && \
    chown -R app:app /app

COPY --from=build --chown=app:app /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app data ./data

USER app
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "/opt/venv/lib/python3.10/site-packages/sbert_search/app/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
