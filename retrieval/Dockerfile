# Two images from one Dockerfile and one lock: `worker` runs the chunking and embedding steps
# on the base dependencies alone (pymongo; both steps speak HTTP through the standard library);
# `query-api` (the default, last stage) adds the role's extra (FastAPI, uvicorn, the MCP SDK)
# and so can run every role, `pull-models` included, which also resolves the generator through
# the query-api bootstrap. Both install the same project wheel: a role process imports only its
# own subpackage and extra (see pyproject.toml), so the code a role never runs costs nothing but
# bytes. Dependencies come from pdm.lock through `pdm export`, so the images and a local
# `pdm install` agree; the runtime stages have neither pdm nor __pypackages__.
FROM python:3.14-slim AS builder
RUN pip install --no-cache-dir pdm==2.26.8
WORKDIR /build
COPY pyproject.toml pdm.lock README.md ./
RUN pdm export --prod -G embedding -o worker.txt \
 && pdm export --prod -G embedding -G query-api -o query-api.txt
COPY src ./src
RUN pip wheel --no-deps --no-cache-dir --wheel-dir /wheels .

# What every role shares: the non-root user, unbuffered logs, the command line.
FROM python:3.14-slim AS base
RUN useradd --create-home --uid 1000 app
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "scene_rag.retrieval"]

FROM base AS worker
# Dependencies before the project wheel: a code change does not re-download them.
COPY --from=builder /build/worker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/*.whl && rm /tmp/*.whl /tmp/requirements.txt
USER app
WORKDIR /home/app

FROM base AS query-api
# Dependencies before the project wheel: a code change does not re-download them.
COPY --from=builder /build/query-api.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/*.whl && rm /tmp/*.whl /tmp/requirements.txt
USER app
WORKDIR /home/app
