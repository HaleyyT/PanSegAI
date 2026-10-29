# Uses only built-in Dockerfile syntax; no extra mutable frontend image download.
# Source-only smoke image; no clinical/model assets are copied into any layer.
FROM python:3.11-slim@sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60 AS software-smoke
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app
COPY pyproject.toml setup.py MANIFEST.in README.md ./
COPY src ./src
COPY prototype ./prototype
COPY requirements ./requirements
RUN python -m pip install --no-cache-dir ".[web]" && python -m pip check
RUN useradd --uid 10001 --create-home pansegai
USER 10001
ENTRYPOINT ["python", "-m", "pansegai.cli.main"]
CMD ["--help"]

# Optional full CPU runtime: public dependencies only, private assets bind-mounted
# read-only at execution. This target needs separate validation on the client OS.
FROM software-smoke AS runtime
USER root
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/client-cpu.txt && python -m pip check
USER 10001
