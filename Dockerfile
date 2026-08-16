# syntax=docker/dockerfile:1
#
# One image, three roles. The build job, the API and the UI all run the same
# artifact with a different command, so what CI tested is what serves - there
# is no second Dockerfile to drift out of step.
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
#   * The health check calls the API's own /health, not a Streamlit internal
#     endpoint, so it reports on the thing that actually serves queries.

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
    pip install '.[ml,api,app]' && \
    python -m spacy download en_core_web_sm

################
# RUNTIME STAGE #
################
FROM python:3.10-slim-bookworm AS runtime

ARG USER_ID=1000
ARG GROUP_ID=1000

# SEARCH_DATA_DIR / SEARCH_ARTIFACTS_DIR are set explicitly because the package
# is installed into site-packages rather than run from a checkout. The defaults
# now fall back to the working directory, so /app is correct either way; these
# stay for clarity about where the volumes mount.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    SEARCH_DATA_DIR=/app/data \
    SEARCH_ARTIFACTS_DIR=/app/artifacts \
    SEARCH_API_HOST=0.0.0.0 \
    SEARCH_API_PORT=8000

RUN groupadd --gid "$GROUP_ID" app && \
    useradd --uid "$USER_ID" --gid app --create-home --shell /bin/bash app && \
    mkdir -p /app/data /app/artifacts && \
    chown -R app:app /app

COPY --from=build --chown=app:app /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app data ./data

USER app
EXPOSE 8000 8501

# Readiness, not liveness: an instance whose index is missing or inconsistent
# reports unhealthy instead of accepting traffic it cannot answer.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/ready').status == 200 else 1)" || exit 1

CMD ["sbert-search", "serve"]
