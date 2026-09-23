FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/docker-inference.txt /app/requirements/docker-inference.txt

RUN python -m pip install "torch==2.10.0" \
        --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install \
        -c /app/requirements/docker-inference.txt \
        -r /app/requirements/docker-inference.txt

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY prototype /app/prototype

# Editable installation preserves the source-relative frontend asset location.
RUN python -m pip install \
        -c /app/requirements/docker-inference.txt -e ".[web]" \
    && python -m pansegai.training.register_trainer \
    && python -m pip check \
    && python -m pip freeze > /app/installed-packages.txt

ARG VCS_REF=unknown
ENV PANSEGAI_CODE_REVISION=${VCS_REF}
LABEL org.opencontainers.image.revision="${VCS_REF}"

RUN useradd --uid 1000 --create-home pansegai \
    && mkdir -p /outputs /tmp/matplotlib \
    && chown -R pansegai:pansegai /outputs /tmp/matplotlib
USER pansegai

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

ENTRYPOINT ["pansegai"]
CMD ["serve", "--deployment", "/models/inference_model.json", "--output-root", "/outputs", "--host", "0.0.0.0", "--port", "8000"]
